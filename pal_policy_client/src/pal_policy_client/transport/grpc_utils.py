"""gRPC helpers of LeRobot's async-inference transport (chunked sends, channel options)."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass

from pal_policy_client.transport import services_pb2

TransferState = services_pb2.TransferState

CHUNK_SIZE = 2 * 1024 * 1024  # 2 MB
MAX_MESSAGE_SIZE = 4 * 1024 * 1024  # 4 MB


def send_bytes_in_chunks(buffer: bytes, message_class: type, log_prefix: str = "",
                         silent: bool = True) -> Iterator:
    """Yields ``message_class(transfer_state, data)`` chunks of ``buffer`` for a streaming call."""
    stream = io.BytesIO(buffer)
    size = len(buffer)
    sent = 0
    log = logging.debug if silent else logging.info
    log(f"{log_prefix} Buffer size {size / 1024 / 1024} MB")
    while sent < size:
        state = TransferState.TRANSFER_MIDDLE
        if sent + CHUNK_SIZE >= size:
            state = TransferState.TRANSFER_END
        elif sent == 0:
            state = TransferState.TRANSFER_BEGIN
        n = min(CHUNK_SIZE, size - sent)
        yield message_class(transfer_state=state, data=stream.read(n))
        sent += n
        log(f"{log_prefix} Sent {sent}/{size} bytes with state {state}")
    log(f"{log_prefix} Published {sent / 1024 / 1024} MB")


def grpc_channel_options(max_receive_message_length: int = MAX_MESSAGE_SIZE,
                         max_send_message_length: int = MAX_MESSAGE_SIZE,
                         enable_retries: bool = True, initial_backoff: str = "0.1s",
                         max_attempts: int = 5, backoff_multiplier: float = 2,
                         max_backoff: str = "2s") -> list[tuple]:
    """Channel options: message size limits and retries on UNAVAILABLE / DEADLINE_EXCEEDED."""
    service_config = {"methodConfig": [{
        "name": [{}],  # all methods of all services
        "retryPolicy": {
            "maxAttempts": max_attempts,
            "initialBackoff": initial_backoff,
            "maxBackoff": max_backoff,
            "backoffMultiplier": backoff_multiplier,
            "retryableStatusCodes": ["UNAVAILABLE", "DEADLINE_EXCEEDED"],
        },
    }]}
    return [
        ("grpc.max_receive_message_length", max_receive_message_length),
        ("grpc.max_send_message_length", max_send_message_length),
        ("grpc.enable_retries", 1 if enable_retries else 0),
        ("grpc.service_config", json.dumps(service_config)),
    ]


def get_logger(name: str) -> logging.Logger:
    """A logger with basic console logging set up."""
    logging.basicConfig(level=logging.INFO)
    return logging.getLogger(name)


@dataclass
class FPSTracker:
    """Average rate of the observations sent."""

    target_fps: float
    first_timestamp: float | None = None
    total_obs_count: int = 0

    def calculate_fps_metrics(self, current_timestamp: float) -> dict[str, float]:
        self.total_obs_count += 1
        if self.first_timestamp is None:
            self.first_timestamp = current_timestamp
        duration = current_timestamp - self.first_timestamp
        avg = (self.total_obs_count - 1) / duration if duration > 1e-6 else 0.0
        return {"avg_fps": avg, "target_fps": self.target_fps}

    def reset(self) -> None:
        self.first_timestamp = None
        self.total_obs_count = 0
