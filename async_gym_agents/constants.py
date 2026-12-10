import struct

NANOSECONDS_PER_SECOND = 1_000_000_000
MILLISECONDS_PER_SECOND = 1_000

TRANSPORT_ACQUIRE_RETRY_TIMEOUT_SECONDS = 0.1
ASSEMBLER_RECEIVE_TIMEOUT_SECONDS = 0.1
WORKER_HEALTH_CHECK_INTERVAL_SECONDS = 0.1
PROCESS_EXIT_ATTRIBUTION_TIMEOUT_SECONDS = 1.0
SHARED_COUNTER_TYPE_CODE = "q"
SHARED_SLOT_INDEX_TYPE_CODE = "i"
SHARED_SIZE_TYPE_CODE = "Q"
SHARED_GAMMA_TYPE_CODE = "d"
POLICY_SNAPSHOT_SLOT_COUNT = 2
POLICY_INITIAL_SLOT_INDEX = 0
POLICY_UNPUBLISHED_VERSION = -1
# policy_refresh_interval_steps value: workers load a new policy only after an episode ends
POLICY_REFRESH_AT_EPISODE_END = -1
# has policy versions, policy version first, policy version average, policy version end,
# episode kind code, transition count, sub-environment index
EPISODE_PACKET_HEADER = struct.Struct("!BqdqBQI")
EPISODE_KIND_ON_POLICY_CODE = 0
EPISODE_KIND_OFF_POLICY_CODE = 1

BUFFER_AVG_POLICY_LAG_KEY = "avg_policy_lag"
BUFFER_MAX_POLICY_LAG_KEY = "max_policy_lag"
BUFFER_MIXED_POLICY_EPISODES_FRACTION_KEY = "mixed_policy_episodes_fraction"
BUFFER_DROPPED_EPISODES_FRACTION_KEY = "dropped_episodes_fraction"
BUFFER_DROPPED_EPISODES_FRACTION_KEY_TEMPLATE = "dropped_{reason}_episodes_fraction"
DROPPED_EPISODES_STATE_KEY_TEMPLATE = "dropped_{reason}_episodes"

DISCARD_INFO_KEY = "discard"
EPISODE_END_REASON_INFO_KEY = "episode_end_reason"
META_INFO_PREFIX = "meta_"
STEP_METRIC_INFO_PREFIX = "step_metric_"
EPISODE_END_REASON_WINDOW_SIZE = 100
BUFFER_AVG_PUSH_WAIT_SECONDS_KEY = "avg_push_wait_seconds"

ON_POLICY_ENVIRONMENT_REWARDS_FIELD = "environment_rewards"
ON_POLICY_TRAINING_REWARDS_FIELD = "training_rewards"
OFF_POLICY_REWARDS_FIELD = "rewards"
ON_POLICY_ACTIONS_FIELD = "actions"
OFF_POLICY_ACTIONS_FIELD = "buffer_actions"

ASYNC_WORKER_FAILURE_MESSAGE = "Async workers failed: {failures}"
WORKER_FAILURE_MESSAGE = "worker {worker_index}: {reason}"
WORKER_TRANSPORT_CLOSED_REASON = "episode transport closed"
