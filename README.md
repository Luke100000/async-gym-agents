# Async Gym Agents

Drop-in asynchronous data collection for Stable Baselines 3 agents.

Known framework callbacks are processed from complete episode batches when their
timing permits. Off-policy checkpointing and unrecognized Stable Baselines
callbacks retain their normal per-step behavior.

## Usage

```python
from functools import partial

import gymnasium as gym
from stable_baselines3 import TD3

from async_gym_agents.agents.async_agent import get_injected_agent
from async_gym_agents.envs.multi_env import IndexableMultiEnv

env = IndexableMultiEnv(
    [partial(gym.make, "Pendulum-v1") for _ in range(8)]
)
model = get_injected_agent(TD3)(
    "MlpPolicy",
    env,
    use_mp=False,
    max_episodes_in_buffer=8,
)

model.learn(total_timesteps=10)
model.shutdown()
```

Workers send complete episodes, so on-policy rollouts may exceed `n_steps` by
the final episode. `max_episodes_in_buffer` limits buffered episodes across all
workers. `queue_put_timeout` defaults to `None`; set a finite timeout to allow
episode drops instead of waiting for buffer capacity.

Episodes are decoded in a background assembler. On-policy agents prepare the
next rollout buffer, while off-policy agents prepare one episode ahead and keep
replay-buffer insertion on the trainer thread.

On-policy episode packets retain both the environment reward and the
time-limit-bootstrapped training reward. Stable Baselines callbacks, batched
logging, and pruning receive the environment reward; rollout-buffer returns and
advantages use the training reward. Off-policy episodes retain their existing
single reward view.

## Differences from Stable Baselines 3

With default settings an injected agent trains on the same data as the SB3
algorithm it wraps. The only differences are the effects of collecting
asynchronously:

- Episodes may come from a slightly older policy. Workers load a newly published
  policy every `policy_refresh_interval_steps` of their steps, also in the middle
  of an episode, so one episode can span several policy versions. On-policy
  learners publish once per rollout, so their workers check before every step by
  default. Off-policy learners publish every `train_freq` steps, so their default
  is higher, to avoid loading weights nearly every step. Set it to -1 to load a
  new policy only after an episode ends, so with one sub-environment per worker
  every episode is played by a single version. Each step keeps the
  log-probabilities and values of the version which played it. The profiler
  report's `buffer` section has the exact transition-weighted `avg_policy_lag`,
  the `max_policy_lag` of the oldest step, and the fraction of trained episodes
  which span more than one version (`mixed_policy_episodes_fraction`).
- Workers send complete episodes, so on-policy rollouts may exceed `n_steps`.
- Truncated episodes are bootstrapped on the worker, using its policy copy.
- Known callbacks are processed per episode instead of per step.

Behavior which SB3 does not have is opt-in:

| Option | Default | Effect |
|---|---|---|
| `drop_truncated_episodes` | `False` | Episodes whose last step is truncated (`TimeLimit.truncated`) are not trained on. |
| `drop_discarded_episodes` | `False` | Episodes whose last step has `info["discard"] = True` are not trained on. |
| `drop_one_step_episodes` | `False` | Episodes of a single step are not trained on. |
| `queue_put_timeout` | `None` | With a finite timeout, an episode is dropped when it cannot be enqueued in time, instead of waiting for buffer capacity. |

Dropped episodes are dropped on the worker: they never reach training or
callbacks, and do not count towards `num_timesteps`. The profiler report's
`buffer` section reports the fraction of played episodes which were dropped
(`dropped_episodes_fraction`) and the fraction per reason
(`dropped_truncated_episodes_fraction`,
`dropped_discarded_episodes_fraction`, `dropped_one_step_episodes_fraction`,
`dropped_transport_episodes_fraction`). An episode matching several options is
counted once, under the first of: discarded, truncated, one step. Transport
drops include both enqueue timeouts and failed sends.

## Profiling

Use `get_profiler_report()` to inspect trainer, worker, buffer, transport, and
policy statistics. `transport.utilization` is the current fraction of bounded
episode slots in use. Episode-send backpressure is reported once as
`buffer.avg_push_wait_seconds`; the buffer section does not contain historical
queue utilization or emptiness estimates.
