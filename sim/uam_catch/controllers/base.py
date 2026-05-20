"""Controller interface protocol."""
from __future__ import annotations
from typing import Protocol, runtime_checkable
import numpy as np


@runtime_checkable
class ControllerProtocol(Protocol):
    """Minimal interface all benchmark controllers must satisfy."""
    name: str

    def control(self, q: np.ndarray, dq: np.ndarray, t: float, **kw) -> np.ndarray:
        """Return joint torque command given state and time."""
        ...
