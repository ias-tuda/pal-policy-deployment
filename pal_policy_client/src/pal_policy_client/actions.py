"""Policy action vector -> one sensor_msgs/JointState of joint targets for Kangaroo.

The same command that pal_policy_inferer publishes (``publishGraspTarget``): names, target
positions, zero velocity and effort, on ``preview_topic`` always and on ``command_topic`` only
with ``publish_commands``. The gravity bridge (or subscriber_controller) takes it from there.

Config (``actions:``), one entry per slice of the action vector:

    - type: joints            # arm joints
      start_idx: 0
      end_idx: 7
      joint_names: [arm_left_1_joint, ...]
      mode: absolute           # absolute | delta (added to the running target)
      scale: 1.0               # applied to the slice first
      lower: [...]             # target clamp (rad), e.g. the robot config's target_lower
      upper: [...]
    - type: gripper
      start_idx: 7
      end_idx: 8
      joint_names: [gripper_left_finger_joint]
      open: [0.048]            # target for action 0 (open)
      closed: [0.902]          # target for action 1 (closed)
      binary: false            # true: threshold at 0.5 instead of interpolating
      scale: 1.0               # applied to the action first (robot_client's scale_factor)
"""

from __future__ import annotations

import numpy as np


class JointSlice:
    def __init__(self, start_idx: int, end_idx: int, joint_names: list, mode: str = "absolute",
                 scale: float = 1.0, lower=None, upper=None, **_):
        if mode not in ("absolute", "delta"):
            raise ValueError(f"joints mode must be absolute or delta, not {mode!r}")
        self.start, self.end = int(start_idx), int(end_idx)
        self.joint_names = list(joint_names)
        if self.end - self.start != len(self.joint_names):
            raise ValueError(f"slice [{self.start}:{self.end}] does not match {len(self.joint_names)} joints")
        self.mode = mode
        self.scale = float(scale)
        n = len(self.joint_names)
        self.lower = np.asarray(lower if lower is not None else [-np.inf] * n, dtype=np.float64)
        self.upper = np.asarray(upper if upper is not None else [np.inf] * n, dtype=np.float64)
        self.target: np.ndarray | None = None

    def seed(self, measured: dict) -> None:
        """Starts the running target at the measured positions (``delta`` mode)."""
        self.target = np.clip([measured[n] for n in self.joint_names], self.lower, self.upper)

    def targets(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action[self.start:self.end], dtype=np.float64) * self.scale
        if self.mode == "delta":
            if self.target is None:
                raise RuntimeError("delta action before the target was seeded from the joint state")
            a = self.target + a
        self.target = np.clip(a, self.lower, self.upper)
        return self.target


class GripperSlice:
    def __init__(self, start_idx: int, end_idx: int, joint_names: list, open, closed,
                 binary: bool = False, scale: float = 1.0, **_):
        self.start, self.end = int(start_idx), int(end_idx)
        self.joint_names = list(joint_names)
        self.open = np.asarray(open, dtype=np.float64)
        self.closed = np.asarray(closed, dtype=np.float64)
        self.binary = bool(binary)
        self.scale = float(scale)

    def seed(self, measured: dict) -> None:
        pass

    def targets(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action[self.start:self.end], dtype=np.float64) * self.scale
        a = (a > 0.5).astype(np.float64) if self.binary else np.clip(a, 0.0, 1.0)
        return self.open + a * (self.closed - self.open)


def make_slices(config: list) -> list:
    kinds = {"joints": JointSlice, "gripper": GripperSlice}
    out = []
    for entry in config:
        entry = dict(entry)
        kind = entry.pop("type")
        if kind not in kinds:
            raise ValueError(f"action type must be one of {sorted(kinds)}, not {kind!r}")
        out.append(kinds[kind](**entry))
    return out
