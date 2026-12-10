import io
import logging

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.policies import ActorCriticPolicy

from async_gym_agents import constants
from async_gym_agents.agents.async_agent import get_injected_agent
from async_gym_agents.agents.injector import AsyncAgentInjector, InjectorWorkerBase
from async_gym_agents.agents.off_policy_injector import (
    InjectorWorker as OffPolicyInjectorWorker,
)
from async_gym_agents.agents.on_policy_injector import (
    InjectorWorker as OnPolicyInjectorWorker,
)
from async_gym_agents.data_classes import EpisodePolicyVersions, PolicySnapshot
from async_gym_agents.envs.multi_env import IndexableMultiEnv
from async_gym_agents.episode_codec import encode_episode_batch, pack_episode
from async_gym_agents.episode_transport import (
    _decode_pipe_packet,
    _encode_episode_packet_header,
)
from async_gym_agents.profiler import RuntimeProfiler, render_profiler_report
from async_gym_agents.utils import make_venv

EPISODE_LENGTH = 4


def make_tracking_worker(policy_version):
    """A worker with only the policy version bookkeeping set."""
    worker = object.__new__(InjectorWorkerBase)
    worker._policy_version = policy_version
    worker._policy_version_steps = 0
    worker._policy_version_step_sum = 0
    worker._episode_policy_version_starts = {}
    worker._steps_since_policy_refresh = 0
    return worker


class TestWorkerPolicyVersions:
    """Workers report which policy versions played each sub-environment's episode."""

    def test_episode_spanning_a_refresh(self):
        worker = make_tracking_worker(1)
        worker._start_episode_policy_versions(0)
        worker._count_step()
        worker._count_step()
        worker._policy_version = 2
        worker._count_step()
        worker._count_step()

        assert worker._finish_episode_policy_versions(0) == EpisodePolicyVersions(
            policy_version_first=1,
            policy_version_average=1.5,
            policy_version_end=2,
        )

    def test_sub_environments_are_tracked_independently(self):
        """A pawn starting after the refresh is not charged with the older version."""
        worker = make_tracking_worker(1)
        worker._start_episode_policy_versions(0)
        worker._count_step()
        worker._policy_version = 3
        worker._start_episode_policy_versions(1)
        worker._count_step()
        worker._count_step()

        assert worker._finish_episode_policy_versions(1) == EpisodePolicyVersions(
            3, 3.0, 3
        )
        assert worker._finish_episode_policy_versions(0) == EpisodePolicyVersions(
            1, 7 / 3, 3
        )

    def test_no_versions_without_a_loaded_policy(self):
        worker = make_tracking_worker(None)
        worker._start_episode_policy_versions(0)
        worker._count_step()

        assert worker._finish_episode_policy_versions(0) is None


class TestPacketHeader:
    """The packet header carries the policy versions of its episode."""

    @pytest.mark.parametrize(
        "policy_versions", [EpisodePolicyVersions(1, 1.25, 3), None]
    )
    def test_round_trips_policy_versions(self, on_policy_episode, policy_versions):
        packet = encode_episode_batch(
            0, policy_versions, pack_episode(on_policy_episode), env_index=1
        )

        decoded = _decode_pipe_packet(
            0, _encode_episode_packet_header(packet), packet.payload
        )

        assert decoded.policy_versions == policy_versions
        assert decoded.env_index == 1


class TestLearnerPolicyLag:
    """The learner derives exact transition-weighted lags from the versions."""

    def test_mixed_episode_lags(
        self,
        initialized_off_policy_agent,
        off_policy_episode,
        enqueue_episode_packet,
    ):
        """Two transitions played by versions 1 and 2, trained on at version 4."""
        initialized_off_policy_agent._version = 4
        enqueue_episode_packet(
            initialized_off_policy_agent,
            encode_episode_batch(
                worker_index=0,
                policy_versions=EpisodePolicyVersions(1, 1.5, 2),
                batch=pack_episode(off_policy_episode),
                env_index=0,
            ),
        )

        initialized_off_policy_agent.fetch_transition()

        buffer = initialized_off_policy_agent.get_profiler_report()["buffer"]
        assert buffer[constants.BUFFER_AVG_POLICY_LAG_KEY] == 2.5
        assert buffer[constants.BUFFER_MAX_POLICY_LAG_KEY] == 3
        assert buffer[constants.BUFFER_MIXED_POLICY_EPISODES_FRACTION_KEY] == 1.0

    def test_reports_the_fraction_of_mixed_episodes(
        self,
        initialized_off_policy_agent,
        off_policy_episode,
        enqueue_episode_packet,
    ):
        initialized_off_policy_agent._version = 2
        for policy_versions in (
            EpisodePolicyVersions(1, 1.5, 2),
            EpisodePolicyVersions(2, 2.0, 2),
        ):
            enqueue_episode_packet(
                initialized_off_policy_agent,
                encode_episode_batch(
                    worker_index=0,
                    policy_versions=policy_versions,
                    batch=pack_episode(off_policy_episode),
                    env_index=0,
                ),
            )
        for _ in range(2 * len(off_policy_episode)):
            initialized_off_policy_agent.fetch_transition()

        report = initialized_off_policy_agent.get_profiler_report()
        assert (
            report["buffer"][constants.BUFFER_MIXED_POLICY_EPISODES_FRACTION_KEY] == 0.5
        )
        assert "mixed_policy_episodes=0.50" in render_profiler_report(report)


class FixedLengthEnv(gym.Env):
    """Episodes terminate after a fixed number of steps."""

    observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self):
        self._steps = 0

    def reset(self, seed=None, options=None):
        self._steps = 0
        return np.zeros(2, np.float32), {}

    def step(self, action):
        self._steps += 1
        return np.zeros(2, np.float32), 0.0, self._steps == EPISODE_LENGTH, False, {}


class PublishingPolicyReader:
    """A policy store which publishes version 2 at the given version check."""

    retry_count = 0

    def __init__(self, payload: bytes, publish_at_check: int):
        self._payload = payload
        self._publish_at_check = publish_at_check
        self.version = 1
        self.checks = 0

    def has_new_version(self, local_version):
        self.checks += 1
        if self.checks == self._publish_at_check:
            self.version = 2
        return self.version != local_version

    def read_if_new(self, local_version):
        if self.version == local_version:
            return None
        return PolicySnapshot(version=self.version, payload=self._payload)


def make_generating_worker(worker_class, policy_reader_factory, **attributes):
    """A worker which can run generate() on a fixed-length episode environment."""
    env = FixedLengthEnv()
    policy_data = dict(
        observation_space=env.observation_space,
        action_space=env.action_space,
        lr_schedule=lambda _: 0.0,
    )
    weights = io.BytesIO()
    torch.save(ActorCriticPolicy(**policy_data).state_dict(), weights)

    worker = object.__new__(worker_class)
    worker.env = make_venv(env)
    worker.action_space = env.action_space
    worker.policy = None
    worker.policy_class = ActorCriticPolicy
    worker.policy_data = policy_data
    worker._policy_version = None
    worker._policy_version_steps = 0
    worker._policy_version_step_sum = 0
    worker._episode_policy_version_starts = {}
    worker._steps_since_policy_refresh = 0
    worker._policy_reader = policy_reader_factory(weights.getvalue())
    worker._profiler = RuntimeProfiler()
    worker._profiler_sync_interval = float("inf")
    worker._last_profiler_sync = 0.0
    worker._logger = logging.getLogger("test")
    for name, value in attributes.items():
        setattr(worker, name, value)
    # Like run(), load the newest policy before the first step
    worker.copy_policy_from_store()
    return worker


def test_on_policy_worker_refreshes_before_every_step():
    """A version published during an episode is used from the next step on."""
    # Checks precede steps 2 to 4; version 2 is published at the one before the third step
    worker = make_generating_worker(
        OnPolicyInjectorWorker,
        lambda payload: PublishingPolicyReader(payload, 2),
        policy_refresh_interval_steps=1,
        gamma=0.99,
        _shared_gamma=None,
    )

    env_index, episode = next(worker.generate())

    assert len(episode) == EPISODE_LENGTH
    assert worker._policy_reader.checks == EPISODE_LENGTH - 1
    assert worker._finish_episode_policy_versions(env_index) == EpisodePolicyVersions(
        policy_version_first=1,
        policy_version_average=1.5,
        policy_version_end=2,
    )


def test_off_policy_worker_refreshes_at_its_interval():
    """Off-policy workers check every policy_refresh_interval_steps, also mid-episode."""
    # With an interval of 2 steps, the first check is the one before the third step
    worker = make_generating_worker(
        OffPolicyInjectorWorker,
        lambda payload: PublishingPolicyReader(payload, 1),
        policy_refresh_interval_steps=2,
        learning_starts=0,
        num_timesteps=0,
        use_sde=False,
        use_sde_at_warmup=False,
        action_noise=None,
    )

    env_index, episode = next(worker.generate())

    assert len(episode) == EPISODE_LENGTH
    assert worker._policy_reader.checks == 1
    assert worker._finish_episode_policy_versions(env_index) == EpisodePolicyVersions(
        policy_version_first=1,
        policy_version_average=1.5,
        policy_version_end=2,
    )



@pytest.mark.parametrize(
    ("worker_class", "attributes"),
    [
        (OnPolicyInjectorWorker, dict(gamma=0.99, _shared_gamma=None)),
        (
            OffPolicyInjectorWorker,
            dict(
                learning_starts=0,
                num_timesteps=0,
                use_sde=False,
                use_sde_at_warmup=False,
                action_noise=None,
            ),
        ),
    ],
)
def test_worker_refreshes_only_at_episode_end(worker_class, attributes):
    """With -1 every episode is played by one version, loaded after the previous episode."""
    # Version 2 is published at the first check, which follows the first episode
    worker = make_generating_worker(
        worker_class,
        lambda payload: PublishingPolicyReader(payload, 1),
        policy_refresh_interval_steps=constants.POLICY_REFRESH_AT_EPISODE_END,
        **attributes,
    )
    episodes = worker.generate()

    env_index, episode = next(episodes)
    assert len(episode) == EPISODE_LENGTH
    assert worker._policy_reader.checks == 0
    assert worker._finish_episode_policy_versions(env_index) == EpisodePolicyVersions(
        policy_version_first=1,
        policy_version_average=1.0,
        policy_version_end=1,
    )

    env_index, episode = next(episodes)
    assert len(episode) == EPISODE_LENGTH
    assert worker._policy_reader.checks == 1
    assert worker._finish_episode_policy_versions(env_index) == EpisodePolicyVersions(
        policy_version_first=2,
        policy_version_average=2.0,
        policy_version_end=2,
    )

class TestPolicyRefreshIntervalOption:
    """The refresh interval is an agent option, like the drop options."""

    @pytest.mark.parametrize(
        ("algorithm", "kwargs", "default"),
        [
            (PPO, dict(n_steps=8, batch_size=8), 1),
            (DQN, dict(buffer_size=16, learning_starts=0), 100),
        ],
    )
    def test_default_per_algorithm_kind(self, algorithm, kwargs, default):
        agent = get_injected_agent(algorithm)(
            "MlpPolicy", IndexableMultiEnv([FixedLengthEnv]), device="cpu", **kwargs
        )

        worker_kwargs = AsyncAgentInjector.get_worker_kwargs(agent)
        assert worker_kwargs["policy_refresh_interval_steps"] == default

    @staticmethod
    def make_dqn(**kwargs):
        return get_injected_agent(DQN)(
            "MlpPolicy",
            IndexableMultiEnv([FixedLengthEnv]),
            device="cpu",
            buffer_size=16,
            learning_starts=0,
            **kwargs,
        )

    @pytest.mark.parametrize("interval", [0, -2])
    def test_rejects_intervals_below_one_step(self, interval):
        with pytest.raises(ValueError, match="policy_refresh_interval_steps"):
            self.make_dqn(policy_refresh_interval_steps=interval)

    def test_accepts_episode_end_refresh(self):
        agent = self.make_dqn(
            policy_refresh_interval_steps=constants.POLICY_REFRESH_AT_EPISODE_END
        )

        assert (
            agent.get_worker_kwargs()["policy_refresh_interval_steps"]
            == constants.POLICY_REFRESH_AT_EPISODE_END
        )

    def test_load_option_overrides_saved_option(self, tmp_path):
        self.make_dqn(policy_refresh_interval_steps=5).save(tmp_path / "model.zip")

        loaded = get_injected_agent(DQN).load(
            tmp_path / "model.zip",
            env=IndexableMultiEnv([FixedLengthEnv]),
            device="cpu",
            policy_refresh_interval_steps=7,
        )

        assert loaded.get_worker_kwargs()["policy_refresh_interval_steps"] == 7
