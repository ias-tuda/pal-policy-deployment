# pal_policy_client

Runs a LeRobot policy (XVLA, ...) from the lab's async policy server on Kangaroo. The policy
runs on the GPU PC; this ROS 1 node sends Kangaroo's observations there over gRPC and turns the
returned action chunks into joint targets. No ROS 1 / ROS 2 bridge: only the client speaks ROS.

```
/joint_states, camera images ──► KangarooEnv.observe() ──► gRPC ──► policy server
joint targets (JointState)   ◄── KangarooEnv.step()    ◄── action queue ◄──┘
```

## Run

```bash
roslaunch pal_policy_client policy_client.launch config:=<your config>.yaml               # preview only
rostopic echo /pal_policy/desired_state                                                    # check the targets
rosservice call /pal_policy_client/start
rosservice call /pal_policy_client/stop
roslaunch pal_policy_client policy_client.launch config:=<your config>.yaml publish_commands:=true   # moves the robot
```

The controllers come from pal_policy_deployer as for the ONNX policies
(`kang_grasp_controllers.launch task:=...`). The client publishes the same `sensor_msgs/JointState`
as `pal_policy_inferer`: on `preview_topic` always, on `command_topic` (the gravity bridge) only
with `publish_commands`. `~state` (JSON, 2 Hz) shows the run state, the control and inference
rates and the features that are missing or older than `max_observation_age`.

## Config

[`config/kangaroo_left_arm.example.yaml`](config/kangaroo_left_arm.example.yaml), in robot_client's
format:

- `policy`, `server_address`, `wire`: which checkpoint the server loads, and the module names
  it unpickles the observations from.
- `mappings`: one entry per observation key of the checkpoint (`observation.state`,
  `observation.images.<camera>`). Joints are picked from `/joint_states` **by name**.
  Images come out as (3, H, W) uint8, as in robot_client.
- `actions`: slices of the action vector. `joints` (`absolute`, or `delta` added to a running
  target seeded from `/joint_states` on start), clamped to `lower`/`upper`. `gripper` maps
  0..1 to the `open`..`closed` targets.

Keys, shapes and the action layout must match the checkpoint (`input_features` /
`output_features` in its `config.json`). A Franka-only checkpoint does not run on Kangaroo.

## Origin of the code

`transport/` and `policy/` are copied from
[robot_client](https://github.com/ias-tuda/robot_client) at `a702c1c` (2026-11-24), with only
the imports renamed. They use no ROS. When the policy server's protocol changes, copy them again.
`env.py`, `observations.py` and `actions.py` are the ROS 1 side written for Kangaroo.
