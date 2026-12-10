import contextlib
import io
import logging
import multiprocessing
import os
import signal
import threading
import time
from contextlib import contextmanager
from multiprocessing.context import Process as MPProcess
from multiprocessing.managers import Namespace
from multiprocessing.synchronize import Event as MPEvent
from types import SimpleNamespace
from typing import Any, Callable, Dict, Generator, List, Optional, Type, TypeAlias, cast

import torch
from stable_baselines3.common.base_class import BasePolicy

from async_gym_agents import constants
from async_gym_agents.data_classes import (
    EpisodePolicyVersions,
    EpisodeSendResult,
    SharedPolicyDescriptor,
    WorkerFailure,
)
from async_gym_agents.enums import EpisodeDropReason
from async_gym_agents.envs.multi_env import IndexableMultiEnv
from async_gym_agents.episode_assembler import AsyncEpisodeAssembler
from async_gym_agents.episode_codec import encode_episode_batch, pack_episode
from async_gym_agents.episode_transport import (
    EpisodeFeeder,
    EpisodeSender,
    EpisodeTransport,
    WorkerTransportClosedError,
)
from async_gym_agents.policy_transport import SharedPolicyReader, SharedPolicyStore
from async_gym_agents.profiler import (
    ProfileStats,
    RuntimeProfiler,
    build_profiler_report,
    merge_profile_stats,
)
from async_gym_agents.types import EnvFactory, Transition
from async_gym_agents.utils import make_venv

GenericState: TypeAlias = Namespace | SimpleNamespace
GenericStateLock: TypeAlias = Any
GenericEvent: TypeAlias = MPEvent | threading.Event
GenericWorker: TypeAlias = MPProcess | threading.Thread
WorkerFailureCallback: TypeAlias = Callable[[int, BaseException], None]


class AsyncWorkerFailureError(RuntimeError):
    """Aggregate attributable worker failures for the trainer."""

    def __init__(self, failures: List[WorkerFailure]) -> None:
        self.failures = tuple(failures)
        details = ", ".join(
            constants.WORKER_FAILURE_MESSAGE.format(
                worker_index=failure.worker_index,
                reason=failure.reason,
            )
            for failure in failures
        )
        super().__init__(
            constants.ASYNC_WORKER_FAILURE_MESSAGE.format(failures=details)
        )


@contextmanager
def patched_env(**updates):
    old = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def validate_policy_refresh_interval_steps(policy_refresh_interval_steps: int) -> None:
    if (
        policy_refresh_interval_steps < 1
        and policy_refresh_interval_steps != constants.POLICY_REFRESH_AT_EPISODE_END
    ):
        raise ValueError(
            "policy_refresh_interval_steps must be at least 1, or "
            f"{constants.POLICY_REFRESH_AT_EPISODE_END} to refresh only at episode ends"
        )


class AsyncAgentInjector:
    def __init__(
        self,
        *args,
        max_episodes_in_buffer: int = 8,
        use_mp: bool = False,
        worker_start_interval_seconds: float = 0.0,
        drop_truncated_episodes: bool = False,
        drop_discarded_episodes: bool = False,
        drop_one_step_episodes: bool = False,
        queue_put_timeout: Optional[float] = None,
        worker_join_timeout: float = 120.0,
        profiler_sync_interval: float = 1.0,
        mp_threads: int = 1,
        mp_method: Optional[str] = "spawn",
        policy_refresh_interval_steps: int = 1,
        **kwargs,
    ):
        """
        :param max_episodes_in_buffer: Max episodes in the buffer before blocking
        :param use_mp: Use processes instead of threads
        :param worker_start_interval_seconds: Delay between parent-side worker starts
        :param drop_truncated_episodes: Do not train on episodes whose last step is truncated
            (`TimeLimit.truncated`). Not an SB3 behavior.
        :param drop_discarded_episodes: Do not train on episodes whose last step has the
            `discard` info flag set. Not an SB3 behavior.
        :param drop_one_step_episodes: Do not train on episodes of a single step.
            Not an SB3 behavior.
        :param queue_put_timeout: Optional timeout before dropping a blocked episode. None applies backpressure until shutdown.
        :param worker_join_timeout: Shutdown time before killing the process
        :param mp_threads: Cores used for various torch multiprocessing, which for workers should be lowered
        :param profiler_sync_interval: Worker profiler flush interval in seconds
        :param policy_refresh_interval_steps: Workers load a newly published policy every
            this many of their steps, also in the middle of episodes. 1 loads it before
            every step. -1 (``constants.POLICY_REFRESH_AT_EPISODE_END``) loads it only after
            an episode ends, so with one sub-environment per worker every episode is played
            by a single policy version.
        :param mp_method: Method to create processes. None for OS default. See https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods
        """
        validate_policy_refresh_interval_steps(policy_refresh_interval_steps)
        self.max_episodes_in_buffer = max_episodes_in_buffer
        self.use_mp = use_mp
        self.worker_start_interval_seconds = worker_start_interval_seconds

        self.mp_ctx = multiprocessing.get_context(mp_method)

        # Public, named like the constructor arguments: SB3's `load(**kwargs)` overrides
        # attributes by kwarg name, so a loaded model follows the options it is loaded with.
        self.drop_truncated_episodes = drop_truncated_episodes
        self.drop_discarded_episodes = drop_discarded_episodes
        self.drop_one_step_episodes = drop_one_step_episodes
        self.policy_refresh_interval_steps = policy_refresh_interval_steps
        self._queue_put_timeout = queue_put_timeout
        self._worker_join_timeout = worker_join_timeout
        self._profiler_sync_interval = profiler_sync_interval
        self.mp_threads = mp_threads

        self._episode_transport: EpisodeTransport | None = None
        self._policy_store: Optional[SharedPolicyStore] = None
        self._episode_assembler: Optional[AsyncEpisodeAssembler[Any]] = None

        self._manager: Optional[multiprocessing.Manager] = None
        self._state: GenericState | None = None
        self._state_lock: GenericStateLock | None = None
        self._version = 0

        self._stop: GenericEvent | None = None
        self._shutdown_started = threading.Event()
        self._thread_failure_lock = threading.Lock()
        self._thread_failures: Dict[int, WorkerFailure] = {}

        self._initialized = False
        self._initialized_workers = False
        self._workers: List[GenericWorker] = []

        self._policy_lag_total = 0.0
        self._policy_lag_count = 0
        self._policy_lag_max = 0
        self._versioned_episodes = 0
        self._mixed_policy_episodes = 0
        self._final_transport_report = {}
        self._final_assembly_report = {}
        self._final_policy_report = {}

        self._profiler_main = RuntimeProfiler()
        self._logger = logging.getLogger("async_gym_agents")

    @staticmethod
    def _run_worker(
        worker_class: Type["InjectorWorkerBase"],
        worker_index: int,
        env_func: EnvFactory,
        episode_sender: EpisodeSender,
        policy_descriptor: SharedPolicyDescriptor,
        state: GenericState,
        state_lock: GenericStateLock,
        stop: GenericEvent,
        worker_kwargs: Dict[str, Any],
        policy_class: BasePolicy,
        policy_data: Dict[str, Any],
        failure_callback: Optional[WorkerFailureCallback] = None,
        use_mp: bool = False,
        mp_threads: int = 1,
    ):
        if use_mp:
            try:
                torch.set_num_threads(mp_threads)
                torch.set_num_interop_threads(mp_threads)
            except RuntimeError:
                logging.getLogger("async_gym_agents").warning(
                    "Failed to set torch threads, make sure to never call torch.set_num_threads() unconditional!"
                )

        policy_reader = None
        try:
            policy_reader = SharedPolicyReader(policy_descriptor)
            worker = worker_class(
                worker_index=worker_index,
                env_func=env_func,
                episode_sender=episode_sender,
                policy_reader=policy_reader,
                state=state,
                state_lock=state_lock,
                stop=stop,
                policy_class=policy_class,
                policy_data=policy_data,
                **worker_kwargs,
            )

            if use_mp:
                logging.getLogger("async_gym_agents").info(
                    f"Worker has {torch.get_num_threads()} threads and {torch.get_num_interop_threads()} interop threads"
                )

            worker.run()
        except BaseException as error:
            logging.getLogger("async_gym_agents").exception(
                "Async worker %s failed",
                worker_index,
            )
            if failure_callback is not None:
                failure_callback(worker_index, error)
            if use_mp:
                raise
        finally:
            if policy_reader is not None:
                policy_reader.close()
            episode_sender.close()

    def get_worker_class(self) -> Type["InjectorWorkerBase"]:
        raise NotImplementedError()

    def get_worker_kwargs(self) -> Dict[str, Any]:
        return dict(
            drop_truncated_episodes=self.drop_truncated_episodes,
            drop_discarded_episodes=self.drop_discarded_episodes,
            drop_one_step_episodes=self.drop_one_step_episodes,
            policy_refresh_interval_steps=self.policy_refresh_interval_steps,
            queue_put_timeout=self._queue_put_timeout,
            profiler_sync_interval=self._profiler_sync_interval,
        )

    def get_indexable_env(self) -> IndexableMultiEnv:
        """
        Asserts whether a correct environment is supplied
        """
        assert isinstance(self.env, IndexableMultiEnv), (
            "You must pass a IndexableMultiEnv"
        )
        return self.env

    def pre_collect_preparation(self, policy: BasePolicy):
        self._init_collect_state()

        with self._profiler_main.track("policy_serialization"):
            weights_buf = io.BytesIO()
            torch.save(policy.state_dict(), weights_buf)
            weights_bytes = weights_buf.getvalue()

        next_version = self._version + 1
        with self._profiler_main.track("policy_publication"):
            if self._policy_store is None:
                self._policy_store = SharedPolicyStore.create(
                    initial_version=next_version,
                    initial_payload=weights_bytes,
                    mp_ctx=self.mp_ctx,
                )
                policy_stats = self._policy_store.get_stats()
                self._logger.info(
                    "Shared policy initialized: payload_bytes=%s, "
                    "slot_capacity_bytes=%s",
                    policy_stats.payload_bytes,
                    policy_stats.slot_capacity_bytes,
                )
            else:
                self._policy_store.publish(next_version, weights_bytes)
        self._version = next_version

        self._logger.debug(f"update policy to the version: {self._version}")

        with self._profiler_main.track("worker_bootstrap"):
            self._init_collect_processes(policy)

    def _init_collect_state(self):
        if self._initialized:
            return

        # SB3 load restores `use_mp` after __init__, so rebuild runtime sync
        # primitives from the current mode before creating worker state.
        self._state_lock = self.mp_ctx.Lock() if self.use_mp else threading.Lock()

        worker_count = len(self.get_indexable_env().env_fns)
        self._episode_transport = EpisodeTransport(
            worker_count=worker_count,
            max_pending_episodes=self.max_episodes_in_buffer,
            use_mp=self.use_mp,
            mp_ctx=self.mp_ctx,
        )
        self._manager = self.mp_ctx.Manager() if self.use_mp else None
        self._state = self._manager.Namespace() if self.use_mp else SimpleNamespace()

        self._state.total_episodes = 0
        for reason in EpisodeDropReason:
            setattr(self._state, reason.state_key, 0)
        self._state.queue_put_attempts = 0
        self._state.full_queue_put_attempts = 0
        self._state.total_queue_put_wait_ns = 0
        self._state.worker_profiler_stats = self._manager.dict() if self.use_mp else {}
        self._state.worker_profiler_last_sync = None

        self._stop = self.mp_ctx.Event() if self.use_mp else threading.Event()
        self._shutdown_started.clear()
        with self._thread_failure_lock:
            self._thread_failures.clear()

        self._initialized = True

    def _init_collect_processes(self, policy: BasePolicy):
        if self._initialized_workers:
            return

        self._workers = []

        policy_class = type(policy)
        policy_data = policy._get_constructor_parameters()

        worker_env = dict(
            OMP_NUM_THREADS=self.mp_threads,
            MKL_NUM_THREADS=self.mp_threads,
            OPENBLAS_NUM_THREADS=self.mp_threads,
            NUMEXPR_NUM_THREADS=self.mp_threads,
            TORCH_NUM_THREADS=self.mp_threads,
            TORCH_NUM_INTEROP_THREADS=self.mp_threads,
            CUDA_VISIBLE_DEVICES="",
        )

        worker_env_fns = self.get_indexable_env().env_fns
        worker_count = len(worker_env_fns)
        if self._policy_store is None:
            raise RuntimeError("Workers require an initial shared policy snapshot")
        policy_descriptor = self._policy_store.get_descriptor()
        for worker_index, env_func in enumerate(worker_env_fns):
            with patched_env(**worker_env) if self.use_mp else contextlib.nullcontext():
                worker = (self.mp_ctx.Process if self.use_mp else threading.Thread)(
                    name=f"async-agent-worker-{worker_index}",
                    target=AsyncAgentInjector._run_worker,
                    kwargs=dict(
                        worker_class=self.get_worker_class(),
                        worker_index=worker_index,
                        env_func=env_func,
                        episode_sender=self._episode_transport.get_sender(worker_index),
                        policy_descriptor=policy_descriptor,
                        state=self._state,
                        state_lock=self._state_lock,
                        stop=self._stop,
                        worker_kwargs=self.get_worker_kwargs(),
                        policy_class=policy_class,
                        policy_data=policy_data,
                        failure_callback=(
                            None if self.use_mp else self._record_thread_failure
                        ),
                        use_mp=self.use_mp,
                        mp_threads=self.mp_threads,
                    ),
                )
                worker.start()

            self._workers.append(worker)

            if (
                self.worker_start_interval_seconds > 0
                and worker_index < worker_count - 1
            ):
                time.sleep(self.worker_start_interval_seconds)

        self._episode_transport.close_parent_senders()

        self._initialized_workers = True

    def _record_thread_failure(
        self,
        worker_index: int,
        error: BaseException,
    ) -> None:
        if self._shutdown_started.is_set():
            return
        failure = WorkerFailure(
            worker_index=worker_index,
            reason=f"{type(error).__name__}: {error}",
            cause=error,
        )
        with self._thread_failure_lock:
            self._thread_failures.setdefault(worker_index, failure)

    def raise_for_failed_workers(
        self,
        closed_worker_index: Optional[int] = None,
    ) -> None:
        """Raise an attributable trainer-side error for unexpected worker exits."""
        if self._shutdown_started.is_set():
            return

        with self._thread_failure_lock:
            failures_by_worker = dict(self._thread_failures)

        if closed_worker_index is not None and self.use_mp:
            self._wait_for_process_exit(closed_worker_index)

        for worker_index, worker in enumerate(self._workers):
            exit_code = getattr(worker, "exitcode", None)
            if exit_code is None or exit_code == 0:
                continue
            failures_by_worker.setdefault(
                worker_index,
                WorkerFailure(
                    worker_index=worker_index,
                    reason=self._format_worker_exit_reason(exit_code),
                ),
            )

        if closed_worker_index is not None and not failures_by_worker:
            failures_by_worker[closed_worker_index] = WorkerFailure(
                worker_index=closed_worker_index,
                reason=constants.WORKER_TRANSPORT_CLOSED_REASON,
            )

        failures = [failures_by_worker[index] for index in sorted(failures_by_worker)]
        if failures:
            failure_error = AsyncWorkerFailureError(failures)
            original_cause = next(
                (failure.cause for failure in failures if failure.cause is not None),
                None,
            )
            if original_cause is not None:
                raise failure_error from original_cause
            raise failure_error

    def _wait_for_process_exit(self, worker_index: int) -> None:
        worker = self._workers[worker_index]
        deadline = time.monotonic() + constants.PROCESS_EXIT_ATTRIBUTION_TIMEOUT_SECONDS
        while getattr(worker, "exitcode", None) is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            worker.join(
                timeout=min(
                    constants.WORKER_HEALTH_CHECK_INTERVAL_SECONDS,
                    remaining,
                )
            )

    def _acquire_prepared_assembly(self) -> Any:
        """Wait for background assembly while checking real worker health."""
        if self._episode_assembler is None:
            raise RuntimeError("Episode assembler has not been initialized")

        while True:
            try:
                return self._episode_assembler.acquire(
                    constants.WORKER_HEALTH_CHECK_INTERVAL_SECONDS
                )
            except TimeoutError:
                self.raise_for_failed_workers()
            except RuntimeError as error:
                cause = error.__cause__
                if isinstance(cause, WorkerTransportClosedError):
                    self.raise_for_failed_workers(cause.worker_index)
                else:
                    self.raise_for_failed_workers()
                raise

    @staticmethod
    def _format_worker_exit_reason(exit_code: int) -> str:
        if exit_code > 0:
            return f"exit code {exit_code}"

        signal_number = -exit_code
        try:
            return signal.Signals(signal_number).name
        except ValueError:
            return f"signal {signal_number}"

    def _excluded_save_params(self) -> List[str]:
        return super()._excluded_save_params() + [
            "_envs",
            "_episode_transport",
            "_policy_store",
            "_episode_assembler",
            "_manager",
            "_state",
            "_state_lock",
            "_version",
            "_stop",
            "_shutdown_started",
            "_thread_failure_lock",
            "_thread_failures",
            "_initialized",
            "_initialized_workers",
            "_workers",
            "_profiler_main",
            "_logger",
            "_policy_lag_total",
            "_policy_lag_count",
            "_policy_lag_max",
            "_versioned_episodes",
            "_mixed_policy_episodes",
            "_final_transport_report",
            "_final_assembly_report",
            "_final_policy_report",
        ]

    def _record_policy_lag(
        self,
        policy_versions: Optional[EpisodePolicyVersions],
        transition_count: int,
    ) -> None:
        """Account the lag of every transition of an episode the trainer consumes.

        Lag is linear in the version, so the episode's average version gives the exact
        sum of its transitions' lags; its first (oldest) version gives the largest lag.
        """
        if policy_versions is None or transition_count == 0:
            return

        average_lag = max(0.0, self._version - policy_versions.policy_version_average)
        self._policy_lag_total += average_lag * transition_count
        self._policy_lag_count += transition_count
        self._policy_lag_max = max(
            self._policy_lag_max,
            self._version - policy_versions.policy_version_first,
        )
        self._versioned_episodes += 1
        if policy_versions.policy_version_first != policy_versions.policy_version_end:
            self._mixed_policy_episodes += 1

    def shutdown(self):
        self._shutdown_started.set()
        if self._episode_assembler is not None:
            self._final_assembly_report = self._build_assembly_report()
            self._episode_assembler.shutdown()
            self._episode_assembler = None

        if self._stop is None:
            return

        self._logger.info("Send stop event to all processes")
        self._stop.set()
        if self._episode_transport is not None:
            self._episode_transport.interrupt()
        self._stop = None

        for worker in self._workers:
            if not worker.is_alive():
                continue

            worker.join(timeout=self._worker_join_timeout)

            if not worker.is_alive():
                continue

            if self.use_mp:
                try:
                    worker.kill()
                    worker.join(timeout=self._worker_join_timeout)
                except PermissionError:
                    self._logger.warning("cannot kill process due to permission error")

        if self._episode_transport is not None:
            self._final_transport_report = self._build_transport_report()
            self._episode_transport.shutdown()
            self._episode_transport = None
        if self._policy_store is not None:
            self._final_policy_report = self._build_policy_report()
            self._policy_store.close()
            self._policy_store.unlink()
            self._policy_store = None

        if self._manager is not None:
            worker_profiler_stats = cast(
                ProfileStats, dict(self._state.worker_profiler_stats)
            )
            self._state = SimpleNamespace(
                total_episodes=self._state.total_episodes,
                **{
                    reason.state_key: getattr(self._state, reason.state_key)
                    for reason in EpisodeDropReason
                },
                queue_put_attempts=self._state.queue_put_attempts,
                full_queue_put_attempts=self._state.full_queue_put_attempts,
                total_queue_put_wait_ns=self._state.total_queue_put_wait_ns,
                worker_profiler_stats=worker_profiler_stats,
                worker_profiler_last_sync=self._state.worker_profiler_last_sync,
            )
            self._manager.shutdown()
            self._manager = None

        self._initialized = False
        self._initialized_workers = False

        self._logger.info("Stopped manager")

    def train(self, *args, **kwargs):
        with self._profiler_main.track("training"):
            return super().train(*args, **kwargs)

    def get_profiler_report(self) -> Dict[str, Any]:
        return build_profiler_report(
            self._profiler_main.snapshot(),
            self._get_worker_profiler_stats(),
            worker_last_sync_time=(
                None
                if self._state is None
                else getattr(self._state, "worker_profiler_last_sync", None)
            ),
            buffer_full_push_fraction=self.buffer_full_push_fraction,
            buffer_avg_push_wait_time=self.buffer_avg_push_wait_time,
            dropped_episodes_fractions=self.dropped_episodes_fractions,
            avg_policy_lag=self.avg_policy_lag,
            max_policy_lag=self.max_policy_lag,
            mixed_policy_episodes_fraction=self.mixed_policy_episodes_fraction,
            transport_stats=self._build_transport_report(),
            assembly_stats=self._build_assembly_report(),
            policy_stats=self._build_policy_report(),
        )

    def _build_transport_report(self) -> Dict[str, Any]:
        if self._episode_transport is None:
            return dict(self._final_transport_report)

        stats = self._episode_transport.get_stats()
        capacity = self._episode_transport.max_pending_episodes
        return {
            "pending_episodes": stats.pending_episodes,
            "max_pending_episodes": stats.max_pending_episodes,
            "capacity_episodes": capacity,
            "utilization": stats.pending_episodes / capacity,
            "pending_bytes": stats.pending_bytes,
            "max_pending_bytes": stats.max_pending_bytes,
            "sent_episodes": stats.sent_episodes,
            "sent_bytes": stats.sent_bytes,
            "received_episodes": stats.received_episodes,
            "received_bytes": stats.received_bytes,
        }

    def _build_assembly_report(self) -> Dict[str, float | int]:
        if self._episode_assembler is None:
            return dict(self._final_assembly_report)

        stats = self._episode_assembler.get_stats()
        return {
            "target_transitions": stats.target_transition_count,
            "filling_transitions": stats.filling_transition_count,
            "completed_assemblies": stats.completed_assemblies,
            "last_transitions": stats.last_transition_count,
            "max_transitions": stats.max_transition_count,
            "last_payload_bytes": stats.last_payload_bytes,
            "max_payload_bytes": stats.max_payload_bytes,
        }

    def _build_policy_report(self) -> Dict[str, int]:
        if self._policy_store is None:
            return dict(self._final_policy_report)

        stats = self._policy_store.get_stats()
        return {
            "published_version": stats.published_version,
            "payload_bytes": stats.payload_bytes,
            "slot_capacity_bytes": stats.slot_capacity_bytes,
            "publication_count": stats.publication_count,
            "publication_failures": stats.publication_failures,
        }

    def _get_worker_profiler_stats(self) -> ProfileStats:
        if self._state is None or not hasattr(self._state, "worker_profiler_stats"):
            return {}

        return cast(ProfileStats, dict(self._state.worker_profiler_stats))

    @property
    def dropped_episodes_fractions(self) -> Dict[EpisodeDropReason, float]:
        """The fraction of played episodes which were not trained on, by drop reason."""
        if self._state is None or self._state.total_episodes == 0:
            return {reason: 0.0 for reason in EpisodeDropReason}
        return {
            reason: getattr(self._state, reason.state_key) / self._state.total_episodes
            for reason in EpisodeDropReason
        }

    @property
    def dropped_episodes_fraction(self) -> float:
        """The fraction of played episodes which were not trained on, for any reason."""
        return sum(self.dropped_episodes_fractions.values())

    @property
    def buffer_full_push_fraction(self) -> float:
        """
        The fraction of episode push attempts that encountered a full buffer.
        """
        return (
            0
            if self._state is None or self._state.queue_put_attempts == 0
            else self._state.full_queue_put_attempts / self._state.queue_put_attempts
        )

    @property
    def buffer_avg_push_wait_time(self) -> float:
        """
        The average time spent waiting to enqueue an episode, in seconds.
        """
        return (
            0
            if self._state is None or self._state.queue_put_attempts == 0
            else self._state.total_queue_put_wait_ns
            / self._state.queue_put_attempts
            / constants.NANOSECONDS_PER_SECOND
        )

    @property
    def avg_policy_lag(self) -> float:
        """Return the transition-weighted average policy update lag."""
        return (
            0
            if self._policy_lag_count == 0
            else self._policy_lag_total / self._policy_lag_count
        )

    @property
    def max_policy_lag(self) -> int:
        """Return the largest observed policy update lag."""
        return self._policy_lag_max

    @property
    def mixed_policy_episodes_fraction(self) -> float:
        """Return the fraction of trained episodes which span more than one policy version."""
        return (
            0.0
            if self._versioned_episodes == 0
            else self._mixed_policy_episodes / self._versioned_episodes
        )


class InjectorWorkerBase:
    def __init__(
        self,
        worker_index: int,
        env_func: EnvFactory,
        episode_sender: EpisodeSender,
        policy_reader: SharedPolicyReader,
        state: GenericState,
        state_lock: GenericStateLock,
        stop: GenericEvent,
        drop_truncated_episodes: bool,
        drop_discarded_episodes: bool,
        drop_one_step_episodes: bool,
        policy_refresh_interval_steps: int,
        queue_put_timeout: Optional[float],
        profiler_sync_interval: float,
        policy_class: BasePolicy,
        policy_data: Dict[str, Any],
        **kwargs,
    ):
        self.env = make_venv(env_func())
        self.worker_index = worker_index

        self.policy: BasePolicy | None = None
        self.policy_class = policy_class
        self.policy_data = policy_data

        self._policy_version = None
        # Also checked here: `load(**kwargs)` overrides the option without the constructor
        validate_policy_refresh_interval_steps(policy_refresh_interval_steps)
        self.policy_refresh_interval_steps = policy_refresh_interval_steps
        # run() loads the newest policy before the first step
        self._steps_since_policy_refresh = 0
        # Running totals over this worker's steps, to average the policy version over an episode:
        # an episode's sum is the difference between the totals at its end and at its start.
        self._policy_version_steps = 0
        self._policy_version_step_sum = 0
        # Per sub-environment: totals at the episode's start, and its first policy version
        self._episode_policy_version_starts: Dict[
            int, tuple[int, int, Optional[int]]
        ] = {}

        self._episode_sender = episode_sender
        self._policy_reader = policy_reader
        self._state = state
        self._state_lock = state_lock
        self._stop = stop

        self._logger = logging.getLogger("Worker")

        self._drop_truncated_episodes = drop_truncated_episodes
        self._drop_discarded_episodes = drop_discarded_episodes
        self._drop_one_step_episodes = drop_one_step_episodes
        self._queue_put_timeout = queue_put_timeout
        self._profiler = RuntimeProfiler()
        self._profiler_sync_interval = profiler_sync_interval
        self._last_profiler_sync = time.time()
        self._episode_feeder = EpisodeFeeder(
            sender=self._episode_sender,
            stop=self._stop,
            on_send_complete=self._record_episode_send_result,
        )

    def copy_policy_from_store(self) -> None:
        """Load the newest published policy, if it differs from the worker's.

        Without a new version it costs one lock-free read.
        """
        if self.policy is None:
            self.policy = self.policy_class(**self.policy_data)
        elif not self._policy_reader.has_new_version(self._policy_version):
            return

        retries_before_copy = self._policy_reader.retry_count
        with self._profiler.track("policy_snapshot_copy"):
            snapshot = self._policy_reader.read_if_new(self._policy_version)
        retry_count = self._policy_reader.retry_count - retries_before_copy
        if retry_count > 0:
            self._profiler.record(
                "policy_snapshot_retry",
                0,
                count=retry_count,
            )

        if snapshot is None:
            return

        with self._profiler.track("policy_loading"):
            weights = torch.load(
                io.BytesIO(snapshot.payload),
                map_location="cpu",
                weights_only=True,
            )
            self.policy.load_state_dict(weights)
            self.policy.to("cpu")
            self.policy.set_training_mode(False)
            self._policy_version = snapshot.version
            self._logger.debug(
                f"policy loaded from shared store: version={self._policy_version}"
            )

    def _start_episode_policy_versions(self, env_index: int) -> None:
        """Mark the start of a sub-environment's episode; call before its first step is counted."""
        self._episode_policy_version_starts[env_index] = (
            self._policy_version_steps,
            self._policy_version_step_sum,
            self._policy_version,
        )

    def _refresh_policy_when_due(self) -> None:
        """Load the newest policy every ``policy_refresh_interval_steps`` steps, also mid-episode."""
        if self._refreshes_at_episode_end():
            return
        if self._steps_since_policy_refresh < self.policy_refresh_interval_steps:
            return
        self.copy_policy_from_store()
        self._steps_since_policy_refresh = 0

    def _refresh_policy_after_episode(self) -> None:
        """Load the newest policy after an episode ends, in the episode-end refresh mode."""
        if self._refreshes_at_episode_end():
            self.copy_policy_from_store()

    def _refreshes_at_episode_end(self) -> bool:
        return (
            self.policy_refresh_interval_steps
            == constants.POLICY_REFRESH_AT_EPISODE_END
        )

    def _count_step(self) -> None:
        """Count one step of all sub-environments, played with the current policy version."""
        self._steps_since_policy_refresh += 1
        if self._policy_version is None:
            return
        self._policy_version_steps += 1
        self._policy_version_step_sum += self._policy_version

    def _finish_episode_policy_versions(
        self, env_index: int
    ) -> Optional[EpisodePolicyVersions]:
        """Return the policy versions which played a sub-environment's episode that just ended."""
        start_steps, start_sum, first_version = self._episode_policy_version_starts.pop(
            env_index
        )
        steps = self._policy_version_steps - start_steps
        if first_version is None or steps == 0:
            return None
        return EpisodePolicyVersions(
            policy_version_first=first_version,
            policy_version_average=(self._policy_version_step_sum - start_sum) / steps,
            policy_version_end=self._policy_version,
        )

    def _put_episode_with_timeout(
        self,
        episode,
        env_index: int,
        policy_versions: Optional[EpisodePolicyVersions],
    ):
        with self._profiler.track("episode_packing"):
            episode_batch = pack_episode(episode)
        with self._profiler.track("episode_serialization"):
            packet = encode_episode_batch(
                self.worker_index,
                policy_versions,
                episode_batch,
                env_index=env_index,
            )
        submission = self._episode_feeder.submit(
            packet,
            self._queue_put_timeout,
        )
        with self._state_lock:
            self._state.queue_put_attempts += 1
            self._state.total_queue_put_wait_ns += submission.waiting_ns
            if submission.waiting_ns > 0:
                self._state.full_queue_put_attempts += 1
        # Episodes still in flight at shutdown are not counted as dropped
        if not submission and not self._stop.is_set():
            self._count_dropped_episode(EpisodeDropReason.TRANSPORT)
        if submission.waiting_ns > 0:
            self._profiler.record(
                "waiting",
                submission.waiting_ns,
            )
        if not submission and not self._stop.is_set():
            self._logger.info("Dropped episode after transport timeout")

    def _record_episode_send_result(self, result: EpisodeSendResult) -> None:
        self._profiler.record("transport", result.transport_ns)
        if result or self._stop.is_set():
            return
        self._count_dropped_episode(EpisodeDropReason.TRANSPORT)

    def _count_dropped_episode(self, reason: EpisodeDropReason) -> None:
        key = reason.state_key
        with self._state_lock:
            setattr(self._state, key, getattr(self._state, key) + 1)

    def _get_drop_reason(
        self, episode: list[Transition]
    ) -> Optional[EpisodeDropReason]:
        """Return why the episode must not be trained on, or None to train on it."""
        terminal_info = episode[-1].infos[0]
        if self._drop_discarded_episodes and terminal_info.get(
            constants.DISCARD_INFO_KEY, False
        ):
            return EpisodeDropReason.DISCARDED
        if self._drop_truncated_episodes and terminal_info.get(
            "TimeLimit.truncated", False
        ):
            return EpisodeDropReason.TRUNCATED
        if self._drop_one_step_episodes and len(episode) == 1:
            return EpisodeDropReason.ONE_STEP
        return None

    def _flush_profiler(self, force: bool = False):
        now = time.time()
        if not force and now - self._last_profiler_sync < self._profiler_sync_interval:
            return

        delta = self._profiler.drain_pending()
        if not delta:
            self._last_profiler_sync = now
            return

        with self._state_lock:
            merge_profile_stats(self._state.worker_profiler_stats, delta)
            self._state.worker_profiler_last_sync = now

        self._last_profiler_sync = now

    def run(self):
        try:
            self.copy_policy_from_store()

            for env_index, episode in self.generate():
                # generate() is suspended at the episode's last step, so the totals end there
                policy_versions = self._finish_episode_policy_versions(env_index)
                with self._state_lock:
                    self._state.total_episodes += 1

                drop_reason = self._get_drop_reason(episode)
                if drop_reason is not None:
                    self._count_dropped_episode(drop_reason)
                    self._flush_profiler()
                    continue

                self._put_episode_with_timeout(episode, env_index, policy_versions)
                self._flush_profiler()

                if self._stop.is_set():
                    break
        finally:
            try:
                self._episode_feeder.shutdown()
            finally:
                self._flush_profiler(force=True)
                self.env.close()
                self._logger.info("Generator cycle is completed")

    def generate(self) -> Generator[tuple[int, list[Transition]], None, None]:
        """Yield complete episodes with the index of the sub-environment which played them.

        Implementations call ``_refresh_policy_when_due()`` before every step,
        ``_start_episode_policy_versions()`` before a sub-environment's first step of an
        episode, ``_count_step()`` once per step and ``_refresh_policy_after_episode()``
        after yielding an episode.
        """
        raise NotImplementedError()
