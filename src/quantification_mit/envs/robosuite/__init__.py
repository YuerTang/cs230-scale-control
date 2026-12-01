"""Robosuite environment: OSC_POSE controllers, video recording, and custom envs.

Tasks: door (open/close), place (cube into shelf), composites.
"""

from .custom_envs import DoorPreOpened, DoorWithItemPreOpened, DoorWithTwoItemsPreOpened, PID

__all__ = [
    "DoorPreOpened",
    "DoorWithItemPreOpened",
    "DoorWithTwoItemsPreOpened",
    "PID",
]
