"""Kangaroo as the policy runner sees it: ``observe()`` and ``step()``, as robot_client's RosEnv.

``observe()`` gives the dict the policy server expects (one array per ``mappings:`` key, plus
``task``); ``step(action)`` publishes the joint targets. The runner (policy/runner.py, copied from
robot_client) only calls these two, so it does not care that this is ROS 1.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
import roslib.message
import rospy
from sensor_msgs.msg import JointState

from pal_policy_client.actions import make_slices
from pal_policy_client.observations import make_extractor

log = logging.getLogger(__name__)


def _msg_class(msgtype: str):
    cls = roslib.message.get_message_class(msgtype.replace("/msg/", "/"))
    if cls is None:
        raise ValueError(f"unknown message type {msgtype}")
    return cls


class _Feature:
    def __init__(self, key: str):
        self.key = key
        self.values: list = []
        self.stamps: list = []
        self.errors = 0


class KangarooEnv:
    def __init__(self, config: dict):
        self.config = config
        self.max_age = float(config.get("max_observation_age", 0.5))
        self.task = (config.get("policy") or {}).get("task")
        self._lock = threading.Lock()
        self._features: dict[str, _Feature] = {}
        self._subs = []
        self._setup_observations(config.get("mappings") or {})

        acfg = config.get("command") or {}
        self.slices = make_slices(config.get("actions") or [])
        self.action_dim = max((s.end for s in self.slices), default=0)
        self.publish_commands = bool(acfg.get("publish_commands", False))
        self._preview_pub = rospy.Publisher(acfg.get("preview_topic", "/pal_policy/desired_state"),
                                            JointState, queue_size=1)
        self._command_pub = rospy.Publisher(acfg.get("command_topic", "/pal_grasp/desired_state_uncompensated"),
                                            JointState, queue_size=1)
        self._joint_state: dict = {}
        self._joint_state_t = 0.0
        rospy.Subscriber(acfg.get("joint_state_topic", "/joint_states"), JointState, self._on_joint_state,
                         queue_size=1, tcp_nodelay=True)
        self.last_action: np.ndarray | None = None

    # ---- observations -------------------------------------------------------------------------

    def _setup_observations(self, mappings: dict) -> None:
        for key, mapping in mappings.items():
            parts = mapping if isinstance(mapping, list) else [mapping]
            feat = _Feature(key)
            for params in parts:
                params = dict(params)
                msgtype, topic = params.pop("msgtype"), params.pop("topic")
                extractor = make_extractor(msgtype, **params)
                idx = len(feat.values)
                feat.values.append(None)
                feat.stamps.append(0.0)
                self._subs.append(rospy.Subscriber(
                    topic, _msg_class(msgtype),
                    lambda msg, f=feat, i=idx, e=extractor: self._on_msg(msg, f, i, e),
                    queue_size=1, buff_size=2 ** 24, tcp_nodelay=True))
            self._features[key] = feat

    def _on_msg(self, msg, feat: _Feature, idx: int, extractor) -> None:
        try:
            value = extractor.extract(msg)
        except Exception as e:
            feat.errors += 1
            if feat.errors in (1, 100):
                rospy.logwarn("%s: extractor failed: %s", feat.key, e)
            return
        if value is None:
            return
        with self._lock:
            feat.values[idx] = value
            feat.stamps[idx] = time.time()

    def missing(self) -> list[str]:
        """Keys with no message yet, or none newer than ``max_observation_age``."""
        now = time.time()
        with self._lock:
            return [k for k, f in self._features.items()
                    if any(v is None for v in f.values) or any(now - t > self.max_age for t in f.stamps)]

    def observe(self, task: str | None = None) -> dict | None:
        """The observation in the policy's format, or None while a feature is missing or stale."""
        if self.missing():
            return None
        obs: dict = {}
        with self._lock:
            for key, feat in self._features.items():
                obs[key] = feat.values[0] if len(feat.values) == 1 else \
                    np.concatenate(feat.values, axis=-1).astype(np.float32)
        task = self.task if task is None else task
        if task is not None:
            obs["task"] = task
        return obs

    # ---- actions ------------------------------------------------------------------------------

    def _on_joint_state(self, msg: JointState) -> None:
        with self._lock:
            self._joint_state.update(zip(msg.name, msg.position))
            self._joint_state_t = time.time()

    def seed(self, timeout: float = 2.0) -> None:
        """Starts the running targets at the measured joint positions (before every run)."""
        names = [n for s in self.slices for n in s.joint_names]
        deadline = time.time() + timeout
        while True:
            with self._lock:
                fresh = time.time() - self._joint_state_t < self.max_age
                have = all(n in self._joint_state for n in names)
                measured = dict(self._joint_state)
            if fresh and have:
                break
            if time.time() > deadline:
                missing = [n for n in names if n not in measured]
                raise TimeoutError(f"no fresh joint state{' for ' + ', '.join(missing) if missing else ''}")
            time.sleep(0.02)
        for s in self.slices:
            s.seed(measured)

    def step(self, action: np.ndarray, task: str | None = None):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.size < self.action_dim:
            raise ValueError(f"action has {action.size} values, the config's slices need {self.action_dim}")
        cmd = JointState()
        cmd.header.stamp = rospy.Time.now()
        for s in self.slices:
            cmd.name.extend(s.joint_names)
            cmd.position.extend(float(v) for v in s.targets(action))
        cmd.velocity = [0.0] * len(cmd.name)
        cmd.effort = [0.0] * len(cmd.name)
        self._preview_pub.publish(cmd)
        if self.publish_commands:
            self._command_pub.publish(cmd)
        self.last_action = action
        return None, 0.0, False, False, {}
