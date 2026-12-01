#!/usr/bin/env python3
"""Runs a policy from the LeRobot policy server (gRPC) on Kangaroo.

    rosrun pal_policy_client policy_client_node.py _config:=<yaml> [_publish_commands:=true]
    rosservice call /pal_policy_client/start
    rosservice call /pal_policy_client/stop

The node connects to ``server_address``, makes the server load ``policy.pretrained_name_or_path``,
then waits. ``start`` seeds the joint targets from /joint_states and runs the policy;
``stop`` stops sending targets (the controller holds the last one). ``~state`` (JSON, 2 Hz):
the runner's state, rates, queue and the features that are missing.
"""

import json
import logging

import rospy
import yaml
from std_msgs.msg import String
from std_srvs.srv import Trigger, TriggerResponse

from pal_policy_client.env import KangarooEnv
from pal_policy_client.policy.runner import PolicyRunner
from pal_policy_client.transport import wire


def main():
    rospy.init_node("pal_policy_client")
    logging.basicConfig(level=logging.INFO)
    with open(rospy.get_param("~config")) as f:
        config = yaml.safe_load(f) or {}
    command = config.setdefault("command", {})
    command["publish_commands"] = rospy.get_param("~publish_commands", command.get("publish_commands", False))
    server = rospy.get_param("~server_address", config.get("server_address", ""))
    prompt = rospy.get_param("~task", (config.get("policy") or {}).get("task", ""))

    names = config.get("wire") or {}
    wire.configure(names.get("observation_module"), names.get("policy_config_module"))

    env = KangarooEnv(config)
    runner = PolicyRunner(env, server, config)
    rospy.loginfo("connecting to the policy server at %s (loads %s)", server,
                  (config.get("policy") or {}).get("pretrained_name_or_path"))
    if not runner.load():
        rospy.logfatal(runner.error)
        return
    rospy.loginfo("policy ready; commands %s", "ON" if env.publish_commands else
                  "OFF (preview only, _publish_commands:=true to move the robot)")

    def start(_):
        if runner.running:
            return TriggerResponse(False, "already running")
        try:
            env.seed()
        except TimeoutError as e:
            return TriggerResponse(False, str(e))
        ok, msg = runner.run(prompt)
        return TriggerResponse(ok, msg)

    def stop(_):
        ok, msg = runner.stop()
        return TriggerResponse(ok, msg)

    rospy.Service("~start", Trigger, start)
    rospy.Service("~stop", Trigger, stop)
    state_pub = rospy.Publisher("~state", String, queue_size=1, latch=True)

    def publish_state(_):
        snap = runner.snapshot()
        snap["missing"] = env.missing()
        snap["publish_commands"] = env.publish_commands
        state_pub.publish(json.dumps(snap))

    rospy.Timer(rospy.Duration(0.5), publish_state)
    rospy.on_shutdown(runner.unload)
    rospy.spin()


if __name__ == "__main__":
    main()
