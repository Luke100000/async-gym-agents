from enum import Enum

from async_gym_agents import constants


class EpisodeKind(str, Enum):
    ON_POLICY = "on_policy"
    OFF_POLICY = "off_policy"


class EpisodeDropReason(str, Enum):
    """Why a worker dropped a complete episode instead of sending it to training."""

    TRUNCATED = "truncated"
    DISCARDED = "discarded"
    ONE_STEP = "one_step"
    TRANSPORT = "transport"

    @property
    def state_key(self) -> str:
        """The shared-state counter of episodes dropped for this reason."""
        return constants.DROPPED_EPISODES_STATE_KEY_TEMPLATE.format(reason=self.value)

    @property
    def report_key(self) -> str:
        """The profiler report's buffer key of the fraction dropped for this reason."""
        return constants.BUFFER_DROPPED_EPISODES_FRACTION_KEY_TEMPLATE.format(
            reason=self.value
        )
