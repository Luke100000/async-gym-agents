import threading
from contextlib import contextmanager
from time import perf_counter_ns, time
from typing import Any, Dict, Iterator, Mapping, MutableMapping, Optional, Tuple

from async_gym_agents import constants
from async_gym_agents.enums import EpisodeDropReason

ProfileStats = Dict[str, Dict[str, int]]


def _copy_stats(stats: Mapping[str, Mapping[str, int]]) -> ProfileStats:
    return {
        phase: {
            "total_ns": int(values.get("total_ns", 0)),
            "count": int(values.get("count", 0)),
        }
        for phase, values in stats.items()
    }


def merge_profile_stats(
    target: MutableMapping[str, Dict[str, int]],
    delta: Mapping[str, Mapping[str, int]],
) -> None:
    for phase, values in delta.items():
        current = target.get(phase, {"total_ns": 0, "count": 0})
        target[phase] = {
            "total_ns": int(current.get("total_ns", 0))
            + int(values.get("total_ns", 0)),
            "count": int(current.get("count", 0)) + int(values.get("count", 0)),
        }


class RuntimeProfiler:
    def __init__(self) -> None:
        self._stats: ProfileStats = {}
        self._pending: ProfileStats = {}
        self._lock = threading.Lock()

    @contextmanager
    def track(self, phase: str) -> Iterator[None]:
        start_ns = perf_counter_ns()
        try:
            yield
        finally:
            self.record(phase, perf_counter_ns() - start_ns)

    def record(self, phase: str, duration_ns: int, count: int = 1) -> None:
        update = {"total_ns": max(0, int(duration_ns)), "count": int(count)}
        with self._lock:
            merge_profile_stats(self._stats, {phase: update})
            merge_profile_stats(self._pending, {phase: update})

    def snapshot(self) -> ProfileStats:
        with self._lock:
            return _copy_stats(self._stats)

    def drain_pending(self) -> ProfileStats:
        with self._lock:
            pending = self._pending
            self._pending = {}
            return _copy_stats(pending)


def build_profiler_report(
    main_stats: Mapping[str, Mapping[str, int]],
    worker_stats: Mapping[str, Mapping[str, int]],
    *,
    worker_last_sync_time: Optional[float],
    buffer_full_push_fraction: float,
    buffer_avg_push_wait_time: float,
    dropped_episodes_fractions: Mapping[EpisodeDropReason, float],
    avg_policy_lag: float,
    max_policy_lag: int,
    mixed_policy_episodes_fraction: float,
    transport_stats: Optional[Mapping[str, Any]] = None,
    assembly_stats: Optional[Mapping[str, float | int]] = None,
    policy_stats: Optional[Mapping[str, int]] = None,
) -> Dict[str, object]:
    return {
        "main": _summarize_stats(main_stats),
        "worker": _summarize_stats(worker_stats),
        "buffer": {
            "full_push_fraction": buffer_full_push_fraction,
            constants.BUFFER_AVG_PUSH_WAIT_SECONDS_KEY: (buffer_avg_push_wait_time),
            constants.BUFFER_DROPPED_EPISODES_FRACTION_KEY: sum(
                dropped_episodes_fractions.values()
            ),
            **{
                reason.report_key: fraction
                for reason, fraction in dropped_episodes_fractions.items()
            },
            constants.BUFFER_AVG_POLICY_LAG_KEY: avg_policy_lag,
            constants.BUFFER_MAX_POLICY_LAG_KEY: max_policy_lag,
            constants.BUFFER_MIXED_POLICY_EPISODES_FRACTION_KEY: (
                mixed_policy_episodes_fraction
            ),
        },
        "worker_sync": {
            "last_sync_unix_time": worker_last_sync_time,
            "seconds_since_last_sync": None
            if worker_last_sync_time is None
            else max(0.0, time() - worker_last_sync_time),
        },
        "transport": dict(transport_stats or {}),
        "assembly": dict(assembly_stats or {}),
        "policy": dict(policy_stats or {}),
    }


def _render_drop_reasons(buffer: Mapping[str, Any]) -> str:
    return ", ".join(
        f"{reason.value}={buffer.get(reason.report_key, 0.0):.2f}"
        for reason in EpisodeDropReason
    )


def render_profiler_report(report: Mapping[str, Any]) -> str:
    lines = ["Profiler report"]
    lines.extend(_render_profile_section("Main", report.get("main", {})))
    lines.extend(_render_profile_section("Worker", report.get("worker", {})))

    buffer = report.get("buffer", {})
    avg_push_wait_seconds = buffer.get(
        constants.BUFFER_AVG_PUSH_WAIT_SECONDS_KEY,
        0.0,
    )
    lines.append(
        "Buffer: "
        f"full_push={buffer.get('full_push_fraction', 0.0):.2f}, "
        f"push_wait_ms={avg_push_wait_seconds * constants.MILLISECONDS_PER_SECOND:.2f}, "
        f"dropped={buffer.get(constants.BUFFER_DROPPED_EPISODES_FRACTION_KEY, 0.0):.2f} "
        f"({_render_drop_reasons(buffer)}), "
        f"policy_lag_avg={buffer.get(constants.BUFFER_AVG_POLICY_LAG_KEY, 0.0):.2f}, "
        f"policy_lag_max={int(buffer.get(constants.BUFFER_MAX_POLICY_LAG_KEY, 0))}, "
        f"mixed_policy_episodes="
        f"{buffer.get(constants.BUFFER_MIXED_POLICY_EPISODES_FRACTION_KEY, 0.0):.2f}"
    )

    worker_sync = report.get("worker_sync", {})
    seconds_since_last_sync = worker_sync.get("seconds_since_last_sync")
    sync_age = (
        "n/a"
        if seconds_since_last_sync is None
        else f"{seconds_since_last_sync:.2f}s ago"
    )
    lines.append(f"Worker sync: {sync_age}")

    transport = report.get("transport", {})
    if transport:
        lines.append(
            "Transport: "
            f"util={transport.get('utilization', 0.0):.2f}, "
            f"pending={int(transport.get('pending_episodes', 0))}, "
            f"peak={int(transport.get('max_pending_episodes', 0))}, "
            f"pending_bytes={int(transport.get('pending_bytes', 0))}, "
            f"peak_bytes={int(transport.get('max_pending_bytes', 0))}"
        )

    assembly = report.get("assembly", {})
    if assembly:
        lines.append(
            "Assembly: "
            f"filling={int(assembly.get('filling_transitions', 0))}, "
            f"last={int(assembly.get('last_transitions', 0))}, "
            f"target={int(assembly.get('target_transitions', 0))}, "
            f"peak_bytes={int(assembly.get('max_payload_bytes', 0))}"
        )

    return "\n".join(lines)


def iterate_profiler_metrics(
    report: Mapping[str, Any],
    prefix: str = "",
) -> Iterator[Tuple[str, float | int]]:
    """Flatten numeric report leaves into stable logger metric names."""
    for name, value in report.items():
        metric_name = f"{prefix}/{name}" if prefix else name
        if isinstance(value, Mapping):
            yield from iterate_profiler_metrics(value, metric_name)
        elif isinstance(value, (float, int)) and not isinstance(value, bool):
            yield metric_name, value


def summarize_duration(total_ns: int, count: int) -> Dict[str, float | int]:
    """Convert cumulative nanoseconds into standard profiler report fields."""
    return {
        "total_seconds": total_ns / constants.NANOSECONDS_PER_SECOND,
        "count": count,
        "avg_milliseconds": 0.0
        if count == 0
        else total_ns
        / count
        / (constants.NANOSECONDS_PER_SECOND / constants.MILLISECONDS_PER_SECOND),
    }


def _summarize_stats(
    stats: Mapping[str, Mapping[str, int]],
) -> Dict[str, Dict[str, float | int]]:
    summarized: Dict[str, Dict[str, float | int]] = {}
    total_ns = sum(int(values.get("total_ns", 0)) for values in stats.values())

    for phase, values in sorted(stats.items()):
        phase_total_ns = int(values.get("total_ns", 0))
        count = int(values.get("count", 0))
        duration = summarize_duration(phase_total_ns, count)
        duration["share"] = 0.0 if total_ns == 0 else phase_total_ns / total_ns
        summarized[phase] = duration

    return summarized


def _render_profile_section(title: str, stats: Mapping[str, Any]) -> list[str]:
    lines = [f"{title}:"]
    if not stats:
        lines.append("  (no samples)")
        return lines

    sorted_stats = sorted(
        stats.items(),
        key=lambda item: item[1].get("total_seconds", 0.0),
        reverse=True,
    )
    for phase, values in sorted_stats:
        lines.append(
            "  "
            f"{phase:<20} "
            f"{values.get('total_seconds', 0.0):>8.3f}s "
            f"{int(values.get('count', 0)):>6}x "
            f"{values.get('avg_milliseconds', 0.0):>8.3f}ms "
            f"{values.get('share', 0.0):>6.1%}"
        )
    return lines
