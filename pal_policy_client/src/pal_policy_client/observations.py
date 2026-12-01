"""ROS 1 message -> numpy array, one extractor per message type (the ``mappings:`` of the config).

Same output format as robot_client's extractors, so a policy trained on robot_client data gets
the arrays it expects: float32 vectors, images as (channels, height, width) uint8.
"""

from __future__ import annotations

import numpy as np

EXTRACTORS: dict[str, type] = {}


def register(*msgtypes: str):
    def decorator(cls: type) -> type:
        for name in msgtypes:
            EXTRACTORS[name] = cls
        return cls
    return decorator


def make_extractor(msgtype: str, **config):
    """The extractor for ``msgtype`` ("sensor_msgs/JointState" or "sensor_msgs/msg/JointState")."""
    cls = EXTRACTORS.get(msgtype) or EXTRACTORS.get(msgtype.replace("/msg/", "/"))
    if cls is None:
        raise ValueError(f"no extractor for {msgtype}; known: {sorted(EXTRACTORS)}")
    return cls(**config)


@register("sensor_msgs/JointState")
class JointStateExtractor:
    """``fields`` (position, velocity, effort) of the joints in ``joint_names``, in that order.

    Kangaroo's /joint_states holds every joint of the robot in its own order, so joints are
    picked by name (robot_client takes the message order, which only works for per-arm topics).
    Config: joint_names: [...], fields: [position].
    """

    def __init__(self, joint_names: list, fields: list | None = None, **_):
        self.joint_names = list(joint_names)
        self.fields = list(fields or ["position"])
        self._index: dict | None = None
        self._names_seen: tuple = ()

    def extract(self, msg) -> np.ndarray | None:
        if tuple(msg.name) != self._names_seen:
            self._names_seen = tuple(msg.name)
            index = {n: i for i, n in enumerate(msg.name)}
            missing = [n for n in self.joint_names if n not in index]
            if missing:  # a partial joint state (e.g. only the jaws): not this feature's message
                self._index = None
                return None
            self._index = index
        if self._index is None:
            return None
        idx = [self._index[n] for n in self.joint_names]
        out = []
        for f in self.fields:
            values = getattr(msg, f)
            if len(values) < len(msg.name):
                return None
            out.append(np.asarray([values[i] for i in idx], dtype=np.float32))
        return np.concatenate(out)


RAW_ENCODINGS = {"rgb8": (np.uint8, 3), "bgr8": (np.uint8, 3), "rgba8": (np.uint8, 4),
                 "bgra8": (np.uint8, 4), "mono8": (np.uint8, 1), "16UC1": (np.uint16, 1)}
TARGET_CHANNELS = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1, "16UC1": 1}


@register("sensor_msgs/Image")
class ImageExtractor:
    """An image as (channels, height, width), as robot_client's ImageExtractor.

    Config: encoding: rgb8 (target), center_crop: true | [h, w], resize: [h, w].
    """

    def __init__(self, encoding: str = "rgb8", center_crop=None, resize=None, **_):
        if encoding not in TARGET_CHANNELS:
            raise ValueError(f"unsupported target encoding {encoding}")
        self.encoding = encoding
        self.center_crop = center_crop
        self.resize = resize
        self.channels = TARGET_CHANNELS[encoding]

    def extract(self, msg) -> np.ndarray:
        import cv2

        if msg.encoding not in RAW_ENCODINGS:
            raise ValueError(f"unsupported image encoding {msg.encoding}")
        dtype, raw_channels = RAW_ENCODINGS[msg.encoding]
        row = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
        img = row[:, :msg.width * raw_channels * np.dtype(dtype).itemsize].copy().view(dtype)
        img = img.reshape(msg.height, msg.width, raw_channels)
        img = self._convert(img, msg.encoding, cv2)
        if self.center_crop:
            h, w = img.shape[:2]
            ch, cw = (min(h, w),) * 2 if self.center_crop is True else self.center_crop
            y0, x0 = max(0, h // 2 - ch // 2), max(0, w // 2 - cw // 2)
            img = img[y0:y0 + ch, x0:x0 + cw]
        if self.resize:
            img = cv2.resize(img, (self.resize[1], self.resize[0]), interpolation=cv2.INTER_AREA)
        if img.ndim == 2:
            img = img[:, :, None]
        return np.ascontiguousarray(img.transpose(2, 0, 1))

    def _convert(self, img, raw: str, cv2):
        if raw == self.encoding:
            return img
        codes = {("bgr8", "rgb8"): cv2.COLOR_BGR2RGB, ("rgb8", "bgr8"): cv2.COLOR_RGB2BGR,
                 ("bgra8", "rgb8"): cv2.COLOR_BGRA2RGB, ("rgba8", "rgb8"): cv2.COLOR_RGBA2RGB,
                 ("mono8", "rgb8"): cv2.COLOR_GRAY2RGB, ("bgr8", "mono8"): cv2.COLOR_BGR2GRAY,
                 ("rgb8", "mono8"): cv2.COLOR_RGB2GRAY}
        code = codes.get((raw, self.encoding))
        if code is None:
            raise ValueError(f"no conversion {raw} -> {self.encoding}")
        return cv2.cvtColor(img, code)


@register("std_msgs/Float64MultiArray", "std_msgs/Float32MultiArray")
class ArrayExtractor:
    """``data`` of a Float64/32MultiArray, optionally sliced. Config: start: 0, end: null."""

    def __init__(self, start: int = 0, end: int | None = None, **_):
        self.start, self.end = start, end

    def extract(self, msg) -> np.ndarray:
        return np.asarray(msg.data[self.start:self.end], dtype=np.float32)
