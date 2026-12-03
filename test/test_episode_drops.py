from functools import partial
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback

from async_gym_agents import constants
from async_gym_agents.agents.async_agent import get_injected_agent
from async_gym_agents.agents.injector import AsyncAgentInjector, InjectorWorkerBase
from async_gym_agents.enums import EpisodeDropReason
from async_gym_agents.envs.multi_env import IndexableMultiEnv
from async_gym_agents.episode_codec import get_episode_infos
from async_gym_agents.profiler import render_profiler_report

WORKERS = 2
EPISODE_LENGTH = 2
TOTAL_TIMESTEPS = 64
TRUNCATED = "TimeLimit.truncated"

ALGORITHMS = [
    (PPO, dict(batch_size=8, n_epochs=1, n_steps=8)),
    (SAC, dict(batch_size=2, buffer_size=128, learning_starts=1000, train_freq=1)),
]


class AlternatingEpisodeEnv(gym.Env):
    """Two-step episodes; every other episode ends discarded, truncated or after one step."""

    observation_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def __init__(self, ending: str):
        self.ending = ending
        self.episode = 0
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        self.steps = 0
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        special_episode = self.episode % 2 == 0
        length = 1 if special_episode and self.ending == "one_step" else EPISODE_LENGTH
        done = self.steps >= length
        special = done and special_episode
        info = (
            {constants.DISCARD_INFO_KEY: True}
            if special and self.ending == "discard"
            else {}
        )
        truncated = special and self.ending == "truncate"
        terminated = done and not truncated
        return np.zeros(1, dtype=np.float32), 1.0, terminated, truncated, info


class TerminalInfoRecorder(BaseCallback):
    """Episode-batchable callback which records the terminal info of every trained episode."""

    def __init__(self):
        super().__init__()
        self.terminal_infos = []
        self.episode_lengths = []

    def _on_step(self) -> bool:
        return True

    def advance_callback(self, transition_count: int, num_timesteps: int) -> None:
        self.n_calls += transition_count
        self.num_timesteps = num_timesteps

    def process_episode(self, context) -> bool:
        batch = context.batch
        self.terminal_infos.extend(get_episode_infos(batch, batch.transition_count - 1))
        self.episode_lengths.append(batch.transition_count)
        return True


def train_on_alternating_episodes(algorithm, kwargs, ending, **drop_options):
    agent = get_injected_agent(algorithm)(
        "MlpPolicy",
        IndexableMultiEnv(
            [partial(AlternatingEpisodeEnv, ending) for _ in range(WORKERS)]
        ),
        device="cpu",
        **drop_options,
        **kwargs,
    )
    recorder = TerminalInfoRecorder()
    try:
        agent.learn(total_timesteps=TOTAL_TIMESTEPS, callback=recorder)
        report = agent.get_profiler_report()
    finally:
        agent.shutdown()
    return recorder, report["buffer"]


def make_worker(enabled: bool = True):
    """A worker with only the drop options set, enough to classify episodes."""
    worker = object.__new__(InjectorWorkerBase)
    worker._drop_truncated_episodes = enabled
    worker._drop_discarded_episodes = enabled
    worker._drop_one_step_episodes = enabled
    return worker


def episode_ending_with(info):
    return [SimpleNamespace(infos=[{}]), SimpleNamespace(infos=[info])]


@pytest.mark.parametrize(("algorithm", "kwargs"), ALGORITHMS)
class TestEpisodeDropsDuringTraining:
    """Opt-in drops keep episodes away from training; the defaults train on everything, like SB3."""

    def test_trains_on_discarded_episodes_by_default(self, algorithm, kwargs):
        recorder, buffer = train_on_alternating_episodes(algorithm, kwargs, "discard")

        assert any(
            info.get(constants.DISCARD_INFO_KEY) for info in recorder.terminal_infos
        )
        assert buffer[constants.BUFFER_DROPPED_EPISODES_FRACTION_KEY] == 0.0

    def test_drops_discarded_episodes_when_enabled(self, algorithm, kwargs):
        recorder, buffer = train_on_alternating_episodes(
            algorithm, kwargs, "discard", drop_discarded_episodes=True
        )

        assert recorder.terminal_infos
        assert not any(
            info.get(constants.DISCARD_INFO_KEY) for info in recorder.terminal_infos
        )
        assert buffer[EpisodeDropReason.DISCARDED.report_key] > 0.0
        assert buffer[EpisodeDropReason.TRUNCATED.report_key] == 0.0
        assert buffer[EpisodeDropReason.TRANSPORT.report_key] == 0.0

    def test_trains_on_truncated_episodes_by_default(self, algorithm, kwargs):
        recorder, buffer = train_on_alternating_episodes(algorithm, kwargs, "truncate")

        assert any(info.get(TRUNCATED) for info in recorder.terminal_infos)
        assert buffer[constants.BUFFER_DROPPED_EPISODES_FRACTION_KEY] == 0.0

    def test_drops_truncated_episodes_when_enabled(self, algorithm, kwargs):
        recorder, buffer = train_on_alternating_episodes(
            algorithm, kwargs, "truncate", drop_truncated_episodes=True
        )

        assert recorder.terminal_infos
        assert not any(info.get(TRUNCATED) for info in recorder.terminal_infos)
        assert buffer[EpisodeDropReason.TRUNCATED.report_key] > 0.0
        assert buffer[EpisodeDropReason.DISCARDED.report_key] == 0.0


def test_counts_drops_from_worker_processes():
    """Drop counters live in the manager namespace when workers are processes."""
    algorithm, kwargs = ALGORITHMS[0]
    recorder, buffer = train_on_alternating_episodes(
        algorithm, kwargs, "discard", drop_discarded_episodes=True, use_mp=True
    )

    assert recorder.terminal_infos
    assert not any(
        info.get(constants.DISCARD_INFO_KEY) for info in recorder.terminal_infos
    )
    assert buffer[EpisodeDropReason.DISCARDED.report_key] > 0.0


class TestOneStepEpisodeDrops:
    """One-step episodes are trained on by default and dropped when enabled."""

    @pytest.mark.parametrize(("algorithm", "kwargs"), ALGORITHMS)
    def test_trains_on_one_step_episodes_by_default(self, algorithm, kwargs):
        recorder, buffer = train_on_alternating_episodes(algorithm, kwargs, "one_step")

        assert 1 in recorder.episode_lengths
        assert buffer[constants.BUFFER_DROPPED_EPISODES_FRACTION_KEY] == 0.0

    @pytest.mark.parametrize(("algorithm", "kwargs"), ALGORITHMS)
    def test_drops_one_step_episodes_when_enabled(self, algorithm, kwargs):
        recorder, buffer = train_on_alternating_episodes(
            algorithm, kwargs, "one_step", drop_one_step_episodes=True
        )

        assert recorder.episode_lengths
        assert 1 not in recorder.episode_lengths
        assert buffer[EpisodeDropReason.ONE_STEP.report_key] > 0.0
        assert buffer[EpisodeDropReason.DISCARDED.report_key] == 0.0


class TestDropOptionsOfLoadedModels:
    """A loaded model follows the drop options it is loaded with, not the saved ones."""

    @pytest.mark.parametrize(
        "option",
        [
            "drop_truncated_episodes",
            "drop_discarded_episodes",
            "drop_one_step_episodes",
        ],
    )
    def test_load_options_override_saved_options(self, option, tmp_path):
        agent_class = get_injected_agent(PPO)
        env = IndexableMultiEnv([partial(AlternatingEpisodeEnv, "discard")])
        agent_class("MlpPolicy", env, device="cpu", n_steps=8, batch_size=8).save(
            tmp_path / "model.zip"
        )

        loaded = agent_class.load(
            tmp_path / "model.zip", env=env, device="cpu", **{option: True}
        )

        assert AsyncAgentInjector.get_worker_kwargs(loaded)[option] is True

    def test_saved_options_apply_without_load_options(self, tmp_path):
        agent_class = get_injected_agent(PPO)
        env = IndexableMultiEnv([partial(AlternatingEpisodeEnv, "discard")])
        agent_class(
            "MlpPolicy",
            env,
            device="cpu",
            n_steps=8,
            batch_size=8,
            drop_discarded_episodes=True,
        ).save(tmp_path / "model.zip")

        loaded = agent_class.load(tmp_path / "model.zip", env=env, device="cpu")

        assert (
            AsyncAgentInjector.get_worker_kwargs(loaded)["drop_discarded_episodes"]
            is True
        )


class TestDropReason:
    """Each dropped episode is counted under exactly one reason."""

    @pytest.mark.parametrize(
        ("info", "expected"),
        [
            ({}, None),
            ({constants.DISCARD_INFO_KEY: True}, EpisodeDropReason.DISCARDED),
            ({TRUNCATED: True}, EpisodeDropReason.TRUNCATED),
            (
                {constants.DISCARD_INFO_KEY: True, TRUNCATED: True},
                EpisodeDropReason.DISCARDED,
            ),
            ({constants.DISCARD_INFO_KEY: False, TRUNCATED: False}, None),
        ],
    )
    def test_classifies_by_terminal_info(self, info, expected):
        assert make_worker()._get_drop_reason(episode_ending_with(info)) is expected

    @pytest.mark.parametrize(
        ("info", "expected"),
        [
            ({}, EpisodeDropReason.ONE_STEP),
            ({TRUNCATED: True}, EpisodeDropReason.TRUNCATED),
            ({constants.DISCARD_INFO_KEY: True}, EpisodeDropReason.DISCARDED),
        ],
    )
    def test_classifies_one_step_episodes_last(self, info, expected):
        episode = [SimpleNamespace(infos=[info])]

        assert make_worker()._get_drop_reason(episode) is expected

    def test_flags_only_matter_at_the_terminal_step(self):
        episode = [
            SimpleNamespace(infos=[{constants.DISCARD_INFO_KEY: True}]),
            SimpleNamespace(infos=[{}]),
        ]

        assert make_worker()._get_drop_reason(episode) is None

    def test_disabled_options_drop_nothing(self):
        info = {constants.DISCARD_INFO_KEY: True, TRUNCATED: True}
        worker = make_worker(enabled=False)

        assert worker._get_drop_reason(episode_ending_with(info)) is None
        assert worker._get_drop_reason([SimpleNamespace(infos=[info])]) is None


def test_report_breaks_drops_down_by_reason(short_episode_on_policy_agent):
    report = short_episode_on_policy_agent.get_profiler_report()
    buffer = report["buffer"]

    assert constants.BUFFER_DROPPED_EPISODES_FRACTION_KEY in buffer
    for reason in EpisodeDropReason:
        assert reason.report_key in buffer
    assert "discarded_episodes_fraction" not in buffer
    assert (
        "dropped=0.00 (truncated=0.00, discarded=0.00, one_step=0.00, transport=0.00)"
        in (render_profiler_report(report))
    )
