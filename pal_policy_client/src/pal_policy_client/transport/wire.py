"""What crosses the wire to the policy server: pickled dataclasses.

The server unpickles what the client sends, so these classes must be importable on the server
under the module names it expects. ``configure()`` publishes them under those names (``wire:`` in
the client config / studio.yaml). The defaults are what the lab's policy server expects today:
it aliases ``franka_client.client`` (observations) and ``lerobot_utils`` (the policy config).
Received action chunks are unpickled with any ``TimedAction`` mapped to the local class, whatever
module the server pickled it from.
"""

from __future__ import annotations

import importlib
import io
import pickle  # nosec - trusted policy server on the lab network
import sys
import types
from dataclasses import dataclass, field

import numpy as np

DEFAULT_WIRE = {"observation_module": "franka_client.client", "policy_config_module": "lerobot_utils"}


@dataclass
class TimedData:
    timestamp: float
    timestep: int

    def get_timestamp(self) -> float:
        return self.timestamp

    def get_timestep(self) -> int:
        return self.timestep


@dataclass
class TimedAction(TimedData):
    action: np.ndarray

    def get_action(self) -> np.ndarray:
        return self.action


@dataclass
class TimedObservation(TimedData):
    observation: dict
    must_go: bool = False

    def get_observation(self) -> dict:
        return self.observation


@dataclass
class RemotePolicyConfig:
    policy_type: str
    pretrained_name_or_path: str
    lerobot_features: dict
    actions_per_chunk: int
    device: str = "cpu"
    fps: float = 30.0  # robot control rate; the server derives action timestamps from it
    rename_map: dict = field(default_factory=dict)


def _link_parent(name: str, module: types.ModuleType) -> None:
    """Makes ``name`` importable as an attribute of its parent package, creating stub parents."""
    parent, _, child = name.rpartition(".")
    if not parent:
        return
    if parent not in sys.modules:
        try:  # a real package stays importable with its other modules
            importlib.import_module(parent)
        except ImportError:
            pkg = types.ModuleType(parent)
            pkg.__path__ = []  # still a package: other ``parent.x`` imports fail normally
            sys.modules[parent] = pkg
            _link_parent(parent, pkg)
    setattr(sys.modules[parent], child, module)


def publish_as(module_name: str, *classes: type) -> None:
    """Makes ``module_name.<Class>`` resolve to ``classes``, so pickle writes that path."""
    module = sys.modules.get(module_name)
    if module is None and "." not in module_name:  # a real flat module (e.g. lerobot_utils) wins
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            module = None
    if module is None:
        module = types.ModuleType(module_name)
        sys.modules[module_name] = module
        _link_parent(module_name, module)
    for cls in classes:
        setattr(module, cls.__name__, cls)
        cls.__module__ = module_name


def configure(observation_module: str | None = None, policy_config_module: str | None = None) -> None:
    """Publishes the observation classes and the policy config under the server's module names."""
    publish_as(observation_module or DEFAULT_WIRE["observation_module"],
               TimedData, TimedAction, TimedObservation)
    publish_as(policy_config_module or DEFAULT_WIRE["policy_config_module"], RemotePolicyConfig)


class ActionUnpickler(pickle.Unpickler):
    """Unpickles action chunks with the server's TimedAction etc. mapped to the local classes."""

    LOCAL = {"TimedData": TimedData, "TimedAction": TimedAction, "TimedObservation": TimedObservation}

    def find_class(self, module: str, name: str) -> type:
        if name in self.LOCAL:
            return self.LOCAL[name]
        return super().find_class(module, name)


def load_actions(data: bytes) -> list[TimedAction]:
    """Action chunk bytes from GetActions -> list of TimedAction."""
    return ActionUnpickler(io.BytesIO(data)).load()
