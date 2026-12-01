"""MetaWorld environment: controllers, video recording, and environment setup.

Tasks: door-open, window-open, drawer-close.
"""

from .controller import PDExecutionResult, execute_trajectory_with_pd
from .video import record_trajectory_with_pd
from .environment import (
    FIXED_DOOR_POS,
    DEFAULT_PD_KP,
    DEFAULT_STEPS_PER_WAYPOINT,
    fix_door_position,
    compute_reference_opening_delta,
    openness_exec_vs_dataset_norm,
)

__all__ = [
    "PDExecutionResult",
    "execute_trajectory_with_pd",
    "record_trajectory_with_pd",
    "FIXED_DOOR_POS",
    "DEFAULT_PD_KP",
    "DEFAULT_STEPS_PER_WAYPOINT",
    "fix_door_position",
    "compute_reference_opening_delta",
    "openness_exec_vs_dataset_norm",
]
