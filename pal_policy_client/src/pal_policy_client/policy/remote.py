"""gRPC connection to one policy on the async policy server (LeRobot async-inference protocol).

The server unpickles what is sent, so the wire classes are published under the module names it
expects first (``pal_policy_client.transport.wire.configure``, the ``wire:`` section of a config).
"""

from __future__ import annotations

import pickle  # nosec - trusted policy server on the lab network
import threading

from pal_policy_client.transport.wire import RemotePolicyConfig, TimedAction, TimedObservation, load_actions

# grpc and the generated stubs are imported on first use, so that importing this module (the
# studio, tests) works without them.


class RemotePolicy:
    """Connection to one policy on the policy server."""

    def __init__(self, server_address: str, policy_cfg: dict, fps: float) -> None:
        import grpc

        from pal_policy_client.transport import services_pb2, services_pb2_grpc
        from pal_policy_client.transport.grpc_utils import grpc_channel_options

        self._grpc, self._pb2 = grpc, services_pb2
        self.address = server_address
        self.channel = grpc.insecure_channel(server_address, grpc_channel_options())
        self.stub = services_pb2_grpc.AsyncInferenceStub(self.channel)
        self.config = RemotePolicyConfig(
            policy_type=policy_cfg.get("policy_type"),
            pretrained_name_or_path=policy_cfg.get("pretrained_name_or_path"),
            lerobot_features=policy_cfg.get("lerobot_features"),
            actions_per_chunk=int(policy_cfg.get("actions_per_chunk", 32)),
            device=policy_cfg.get("policy_device", "cuda:0"),
            fps=fps,  # the server derives environment_dt from it
        )
        self._closed = threading.Event()

    def connect(self, timeout_s: float = 10.0) -> None:
        """Handshake and send the policy instructions; the server loads the checkpoint."""
        self._grpc.channel_ready_future(self.channel).result(timeout=timeout_s)
        self.stub.Ready(self._pb2.Empty(), timeout=timeout_s)
        self.stub.SendPolicyInstructions(self._pb2.PolicySetup(data=pickle.dumps(self.config)))

    def send_observation(self, obs: TimedObservation) -> None:
        from pal_policy_client.transport.grpc_utils import send_bytes_in_chunks

        payload = pickle.dumps(obs)
        self.stub.SendObservations(send_bytes_in_chunks(
            payload, self._pb2.Observation, log_prefix="[CLIENT] Observation", silent=True))

    def get_actions(self) -> list[TimedAction]:
        """Blocks until the server has a chunk (empty list on an empty answer)."""
        chunk = self.stub.GetActions(self._pb2.Empty())
        if not chunk.data:
            return []
        return load_actions(chunk.data)

    def close(self) -> None:
        self._closed.set()
        try:
            self.channel.close()
        except Exception:
            pass
