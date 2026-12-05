"""Walk node (KINEMATIC MVP, flag camera_walk_kinematic): /humanoid/human_pose -> WalkIntent -> /humanoid/walk/intent.

  in : /humanoid/human_pose (HumanPose; needs the image anchor from body_cam.py), /humanoid/stop (Empty),
       /humanoid/mode (String, latched; "camera" after a stop resumes), /humanoid/walk/recalibrate (Empty)
  out: /humanoid/walk/intent (geometry_msgs/TwistStamped) linear.x / linear.y / angular.z = FRACTION of the safety
       max speed in [-1, 1] (NOT m/s: the safety node scales, clamps and gates it -> /humanoid/base/cmd_vel)
       /humanoid/walk/state (String): calibrating | active | lost | stopped
Flag camera_full_body: instead of the velocity intent, the base is driven to a POSITION target from the operator's hip
displacement (humanoid_teleop.body_follow; feedback /humanoid/base/pose), yaw rate 0. KINEMATIC.
Published at `rate_hz` (a heartbeat: zero when nothing should move). Mirrored frames count as lost (the image anchor
would be left/right swapped). Core: humanoid_teleop.walk (host-tested).
"""
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty, String

from humanoid_common.flags import load_flags
from humanoid_interfaces.msg import HumanPose
from humanoid_teleop.walk import WalkIntent, WalkObservation, hip_yaw_from_world, load_walk_config

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class WalkNode(Node):
    def __init__(self):
        super().__init__("walk_node")
        from humanoid_common.flags import load_flags
        fl = load_flags()
        if not (fl.get("camera_walk_kinematic") or fl.get("rl_walk_policy")):   # kinematic MVP or physics walking (S3)
            raise SystemExit("camera_walk_kinematic and rl_walk_policy flags are off (config/features.yaml / HUMANOID_FLAGS)")
        self.declare_parameter("walk_config", "")
        self.declare_parameter("rate_hz", 50.0)
        self.intent = WalkIntent(load_walk_config(self.get_parameter("walk_config").value or None))
        self.follow, self.base_xy, self.follow_state = None, None, None
        if load_flags().get("camera_full_body"):
            from humanoid_teleop.body_follow import BasePositionFollower, load_body_follow_config
            self.fcfg = load_body_follow_config()
            self.follow = BasePositionFollower(self.fcfg)
            self.create_subscription(PoseStamped, "/humanoid/base/pose",
                                     lambda m: setattr(self, "base_xy", (m.pose.position.x, m.pose.position.y)), 10)
        self.pub = self.create_publisher(TwistStamped, "/humanoid/walk/intent", 10)
        self.state_pub = self.create_publisher(String, "/humanoid/walk/state", 10)
        self.create_subscription(HumanPose, "/humanoid/human_pose", self._on_pose, 5)
        self.create_subscription(Empty, "/humanoid/stop", self._on_stop, 10)
        self.create_subscription(String, "/humanoid/mode", self._on_mode, LATCHED)
        self.create_subscription(Empty, "/humanoid/walk/recalibrate", lambda _: self.intent.recalibrate(), 10)
        self.create_timer(1.0 / self.get_parameter("rate_hz").value, self._tick)
        self.last, self.state = None, None
        self.get_logger().info("walk node up (KINEMATIC MVP): stand still to calibrate the neutral")

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_stop(self, _):
        self.intent.stop()
        self._publish(self.intent.tick(self._now()))

    def _on_mode(self, m):
        if m.data == "camera" and self.intent.stopped:
            self.intent.resume()
        elif m.data != "camera":
            self.intent.stop()

    def _on_pose(self, m):
        o = None
        if m.valid and m.has_pose and m.has_anchor and len(m.anchor) == 4 and not m.mirrored:
            yaw = None
            if len(m.pose_world) == 33:
                yaw = hip_yaw_from_world([[p.x, p.y, p.z] for p in m.pose_world])
            o = WalkObservation(*[float(v) for v in m.anchor], yaw)
        if self.follow is not None:
            self.follow_state = self.follow.update(self._now(), o)
            return
        self.last = self.intent.update(self._now(), o)

    def _tick(self):
        if self.follow is not None:
            from humanoid_teleop.body_follow import intent
            from humanoid_teleop.walk import WalkCommand
            fs = self.follow_state
            if self.intent.stopped:
                return self._publish(WalkCommand((0.0, 0.0, 0.0), "stopped"))
            if fs is None or fs.target is None or self.base_xy is None:
                return self._publish(WalkCommand((0.0, 0.0, 0.0), "calibrating"))
            return self._publish(WalkCommand(intent(fs.target, self.base_xy, self.fcfg), "follow_" + fs.state))
        self._publish(self.intent.tick(self._now()))

    def _publish(self, cmd):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "pelvis"
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z = cmd.u
        self.pub.publish(msg)
        if cmd.state != self.state:
            self.state = cmd.state
            self.get_logger().info(f"walk: {cmd.state}")
        self.state_pub.publish(String(data=cmd.state))


def main():
    rclpy.init()
    node = WalkNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
