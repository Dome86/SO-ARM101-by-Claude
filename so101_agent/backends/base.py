"""Common interface of the simulated and the real arm.

Joint angles are always radians in the convention of the MuJoCo model
(`so101_agent/assets/so101/so101.xml`), in the order of `model.JOINTS`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Backend(ABC):
    name: str = "?"
    #: joint limits of this particular arm (6x2, rad) or None to use the model limits
    joint_limits: np.ndarray | None = None

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def read_joints(self) -> np.ndarray:
        """Measured joint angles (6, rad)."""

    @abstractmethod
    def write_joints(self, q: np.ndarray) -> None:
        """Send position targets (6, rad). Only has an effect while torque is on."""

    @abstractmethod
    def set_torque(self, on: bool) -> None: ...

    @property
    @abstractmethod
    def torque_on(self) -> bool: ...

    @abstractmethod
    def set_gripper_force(self, fraction: float) -> None:
        """Limit the closing force of the gripper (0..1 of the allowed maximum)."""

    def read_health(self) -> dict:
        """Temperatures, loads and warnings, if the hardware reports them."""
        return {}

    @property
    @abstractmethod
    def camera_names(self) -> list[str]: ...

    @abstractmethod
    def capture(self, camera: str) -> np.ndarray:
        """Current image of a camera as a BGR uint8 array."""
