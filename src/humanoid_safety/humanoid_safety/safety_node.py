"""Safety node: the LAST gate before the controllers. Nothing else publishes to the controller.

  in : /humanoid/teleop/target (sensor_msgs/JointState, stream)     -> StreamGate at `rate_hz`
       /humanoid/cmd/brain     (trajectory_msgs/JointTrajectory, frame_id "task:<id>") -> TrajectoryFilter.prepare
       /humanoid/mode (std_msgs/String, latched)  which source may drive (camera/teach: teleop, command: brain)
       /humanoid/stop (std_msgs/Empty)            always obeyed: cancel + hold measured pose, block until a new mode
                                                  that arrives in a LATER tick (humanoid_safety.arbiter: stop wins
                                                  over every mode/brain/target input of its own tick)
       /joint_states
       /humanoid/walk/intent (geometry_msgs/TwistStamped, fraction of walk.max_speed; flag camera_walk_kinematic)
       /humanoid/legs/target (JointState, KINEMATIC leg animation from gait_node; flag walk_leg_animation)
       RL_TARGET /humanoid/rl/target (JointState, 29 stage-2 policy targets, frame_id = track | stand | off),
       RL_STATUS, RL_SIM_JOINTS (flag rl_stage2_live; Gazebo integration version A)
  out: /upper_body_trajectory_controller/joint_trajectory
       /humanoid/base/cmd_vel (TwistStamped, m/s + rad/s) every tick when the walk flag is on: BaseVelocityGate
                              (scale + clamp from safety.yaml walk, zero when stale / stopped / mode != camera);
                              zero at once on stop. KINEMATIC MVP: humanoid_control's kinematic_base_node sets the pose.
       /leg_trajectory_controller/joint_trajectory  (flag walk_leg_animation) LegGate: URDF limits, safety.yaml legs speed
                              caps, stale -> hold; stop / mode != camera -> hold (legs never carry weight here).
       RL_ACTUATOR /humanoid/rl/actuator_cmd (flag rl_stage2_live) -> the MuJoCo sim node: RLGate (URDF + safety.yaml
                              limits and speed caps; stop always wins, only "stand" targets after it; fall -> freeze
                              at the measured pose). With the flag on, the kinematic camera outputs are skipped.
       display (flag rl_stage2_live; Gazebo renders only): the MEASURED MuJoCo state (RL_SIM_JOINTS + RL_SIM_ODOM) ->
                              upper / leg trajectory controllers + /humanoid/base/pose_cmd (full orientation); the G1+
                              neck from the operator through its own RLGate (rl_display.RLDisplay); CAPTION latched on
                              /humanoid/display/caption.
       /humanoid/safety/events (std_msgs/String, JSON): {"id","status": accepted|rejected|done|aborted|cancelled,"reason"}
       /humanoid/safety/stream_stats (std_msgs/String, JSON every 2 s): gate status counts, target->command latency
Callbacks for mode/brain/target only push into a TickInbox; `_tick` drains it once per tick (brain motions are
therefore sent at most one tick, 20 ms at 50 Hz, after arrival). Clamps come from `safety_config` (config/safety.yaml).
Cores (host-tested): humanoid_safety.{arbiter, config, trajectory_filter, stream_gate, tracker, convert}. Not run yet.
"""
import json
import math
import os
import time
from collections import Counter, deque

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from humanoid_safety.arbiter import TickInbox
from humanoid_safety.base_gate import BaseVelocityGate
from humanoid_safety.base_pose_gate import BasePoseGate
from humanoid_safety.full_body_clip import check_full_body, split
from humanoid_safety.leg_gate import LegGate
from humanoid_safety.rl_display import CAPTION, DISPLAY_CAPTION, RLDisplay
from humanoid_safety.rl_gate import RL_ACTUATOR, RL_SIM_JOINTS, RL_SIM_ODOM, RL_STATUS, RL_TARGET, RLGate, rl_limits
from humanoid_safety.config import DEFAULT_SAFETY_CONFIG, load_safety_config
from humanoid_safety.convert import clip_to_points, points_to_clip, sec_to_duration
from humanoid_common.joints import LEG_JOINTS
from humanoid_common.kinematics import URDFModel
from humanoid_common.paths import G1PL_URDF
from humanoid_safety.stream_gate import StreamGate
from humanoid_safety.tracker import TrajectoryTracker
from humanoid_safety.trajectory_filter import UPPER_BODY_JOINTS, SafetyFilter

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class SafetyNode(Node):
    def __init__(self):
        super().__init__("safety_node")
        self.declare_parameter("urdf_path", str(G1PL_URDF))
        self.declare_parameter("safety_config", str(DEFAULT_SAFETY_CONFIG))
        self.declare_parameter("rate_hz", 50.0)
        self.declare_parameter("stale_timeout", 0.3)
        self.declare_parameter("done_tolerance", 0.05)
        self.declare_parameter("settle_s", 1.5)
        self.declare_parameter("controller_topic", "/upper_body_trajectory_controller/joint_trajectory")
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.sf = SafetyFilter(g("urdf_path"), config=g("safety_config"))
        self.inbox = TickInbox()
        self.gate = StreamGate(self.sf, g("rate_hz"), g("stale_timeout"))
        self.mode, self.stopped = "idle", True
        self.measured = dict.fromkeys(UPPER_BODY_JOINTS, 0.0)
        self.have_state = False
        self.cmd = None                       # last streaming command
        self.target, self.target_t = None, None
        self.task_id, self.tracker = None, None
        self.counts, self.lat = Counter(), deque(maxlen=500)
        self.pub = self.create_publisher(JointTrajectory, g("controller_topic"), 10)
        self.ev = self.create_publisher(String, "/humanoid/safety/events", 20)
        self.stats = self.create_publisher(String, "/humanoid/safety/stream_stats", 5)
        from humanoid_common.flags import load_flags
        # version A: the RL gate + display use the MuJoCo state; Gazebo's /joint_states (~190-390 / s) is not needed
        # and its wakeups starved the node (INC-0070)
        self.rl = bool(load_flags().get("rl_stage2_live", False))
        if not self.rl:
            self.create_subscription(JointState, "/joint_states", self._on_js, 20)
        self.create_subscription(JointState, "/humanoid/teleop/target", self._on_target, 5)
        self.create_subscription(JointTrajectory, "/humanoid/cmd/brain", self._on_brain, 5)
        self.create_subscription(String, "/humanoid/mode", self._on_mode, LATCHED)
        self.create_subscription(Empty, "/humanoid/stop", self._on_stop, 10)
        from humanoid_common.flags import load_flags
        self.walk = bool(load_flags().get("camera_walk_kinematic", False))
        self.walk_req, self.walk_req_t, self.walk_counts = None, None, Counter()
        if self.walk:
            self.base_gate = BaseVelocityGate(load_safety_config(g("safety_config")))
            self.base_pub = self.create_publisher(TwistStamped, "/humanoid/base/cmd_vel", 10)
            self.create_subscription(TwistStamped, "/humanoid/walk/intent", self._on_walk, 10)
            self.get_logger().info(f"walk gate on (KINEMATIC MVP), max speed {self.base_gate.vmax}")
        fl = load_flags()
        self.legs = bool(fl.get("walk_leg_animation", False) or fl.get("camera_full_body", False))
        self.leg_target, self.leg_target_t, self.leg_measured, self.leg_counts = None, None, {}, Counter()
        if self.legs:
            from humanoid_common.joints import LEG_JOINTS
            from humanoid_common.kinematics import URDFModel
            from humanoid_safety.leg_gate import leg_limits
            scfg = load_safety_config(g("safety_config"))
            self.leg_names = LEG_JOINTS
            self.leg_gate = LegGate(scfg, leg_limits(scfg, URDFModel(G1PL_URDF)), g("rate_hz"))
            self.leg_pub = self.create_publisher(JointTrajectory, "/leg_trajectory_controller/joint_trajectory", 10)
            if not self.rl:                                   # unused in RL mode (INC-0070)
                self.create_subscription(JointState, "/humanoid/legs/target", self._on_legs, 5)
            self.get_logger().info("leg gate on (KINEMATIC leg animation)")
        self.full = bool(fl.get("camera_full_body", False))
        self.fb_task = None                                   # running full-body teach clip (legs / base parts)
        from std_msgs.msg import Bool
        self.walk_on = True                                   # walk_mode: base motion from the operator on / off
        self.walk_on_pub = self.create_publisher(Bool, "/humanoid/walk/enabled", LATCHED)
        self.create_subscription(Bool, "/humanoid/walk/enable_request", self._on_walk_request, 10)
        self.walk_on_pub.publish(Bool(data=self.walk_on))
        self.pose_req, self.pose_req_t, self.pose_counts = None, None, Counter()
        if self.full:
            self.declare_parameter("stand_z", 0.81)
            self.pose_gate = BasePoseGate(load_safety_config(g("safety_config")), g("stand_z"), g("rate_hz"))
            from humanoid_common.foot_lock import FootLock, load_foot_lock_config
            self.footlock = FootLock(load_foot_lock_config())     # on the MEASURED legs: feet stay planted
            self.pose_pub = self.create_publisher(PoseStamped, "/humanoid/base/pose_cmd", 10)
            if not self.rl:                                   # unused in RL mode (INC-0070)
                self.create_subscription(PoseStamped, "/humanoid/base/pose_request", self._on_pose_req, 10)
            self.get_logger().info("base pose gate on (full-body emulator v2, KINEMATIC)")
        self.rl_target, self.rl_target_t, self.rl_mode, self.rl_measured = None, None, "track", {}
        self.rl_fallen, self.rl_counts, self.rl_last_step = False, Counter(), 0.0
        self.rl_wd_t, self.rl_wd_gap = time.monotonic(), 0.0
        if self.rl:
            from humanoid_common.joints import LEG_JOINTS
            from humanoid_common.kinematics import URDFModel
            scfg = load_safety_config(g("safety_config"))
            self.rl_names = list(LEG_JOINTS) + [n for n in UPPER_BODY_JOINTS if not n.startswith("neck")]
            lim, caps = rl_limits(scfg, URDFModel(G1PL_URDF), self.rl_names)
            self.declare_parameter("rl_stand_fresh_s", 0.1)   # stand targets older than this -> gate fallback (PD hold)
            self.rl_gate = RLGate(lim, caps, g("rate_hz"), g("stale_timeout"), g("rl_stand_fresh_s"))
            # watchdog on the STEADY wall clock (the RL loop's clock), not on Gazebo's sim time
            self.create_timer(1.0 / g("rate_hz"), self._rl_watchdog, clock=Clock(clock_type=ClockType.STEADY_TIME))
            self.rl_pub = self.create_publisher(JointState, RL_ACTUATOR, 10)
            self.create_subscription(JointState, RL_TARGET, self._on_rl_target, 5)
            self.create_subscription(String, RL_STATUS, self._on_rl_status, 5)
            self.create_subscription(JointState, RL_SIM_JOINTS, self._on_rl_js, 5)
            # display (Gazebo renders only): the MEASURED MuJoCo state + the kinematic G1+ neck through its own gate
            neck = [n for n in UPPER_BODY_JOINTS if n.startswith("neck")]
            nlim, ncap = rl_limits(scfg, URDFModel(G1PL_URDF), neck)
            self.rl_display = RLDisplay(UPPER_BODY_JOINTS, LEG_JOINTS, neck, nlim, ncap, g("rate_hz"), g("stale_timeout"))
            self.rl_pose, self.rl_disp_counts = None, Counter()
            self.create_subscription(Odometry, RL_SIM_ODOM, self._on_rl_odom, 5)
            self.rl_leg_pub = self.leg_pub if self.legs else self.create_publisher(
                JointTrajectory, "/leg_trajectory_controller/joint_trajectory", 10)
            self.rl_pose_pub = self.pose_pub if self.full else self.create_publisher(PoseStamped, "/humanoid/base/pose_cmd", 10)
            self.caption_pub = self.create_publisher(String, DISPLAY_CAPTION, LATCHED)
            self.caption_pub.publish(String(data=CAPTION))
            self.get_logger().info("RL gate on (stage-2 policy -> MuJoCo sim; version A)")
        # physics walking policy (flag rl_walk_policy; humanoid2 S3): cmd_vel to the policy, its leg targets back here
        self.wp = bool(load_flags().get("rl_walk_policy", False))
        self.wp_target, self.wp_target_t, self.wp_req_t, self.wp_measured = None, None, None, {}
        self.wp_fallen, self.wp_counts = False, Counter()
        if self.wp:
            if self.rl:
                raise RuntimeError("rl_walk_policy and rl_stage2_live are exclusive")
            from humanoid_safety.walk_policy_gate import (CMD_VEL, WALK_POLICY_ACTUATOR, WALK_POLICY_SIM_JOINTS,
                                                          WALK_POLICY_STATUS, WALK_POLICY_TARGET, WalkPolicyGate)
            self.wp_gate = WalkPolicyGate(load_safety_config(g("safety_config")), URDFModel(G1PL_URDF), g("rate_hz"))
            self.wp_cmd_pub = self.base_pub if self.walk else self.create_publisher(TwistStamped, CMD_VEL, 10)
            if not self.walk:
                self.create_subscription(TwistStamped, "/humanoid/walk/intent", self._on_walk, 10)
            self.wp_pub = self.create_publisher(JointState, WALK_POLICY_ACTUATOR, 10)
            self.create_subscription(JointState, WALK_POLICY_TARGET, self._on_wp_target, 5)
            self.create_subscription(JointState, WALK_POLICY_SIM_JOINTS, self._on_wp_js, 5)
            self.create_subscription(String, WALK_POLICY_STATUS, self._on_wp_status, 5)
            self.get_logger().info("walk-policy gate on (physics walking; leg caps = rl_walk_policy_legs, wz = 0)")
        self.create_timer(1.0 / g("rate_hz"), self._tick)
        self.create_timer(2.0, self._publish_stats)
        self.get_logger().info("safety node up: blocking all motion until a mode is set")

    # ------------------------------------------------------------------ helpers
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _event(self, tid, status, reason=""):
        self.ev.publish(String(data=json.dumps({"id": tid, "status": status, "reason": reason})))

    def _send(self, names, points):
        msg = JointTrajectory()
        msg.joint_names = list(names)
        for q, t in points:
            p = JointTrajectoryPoint(positions=list(q))
            s, ns = sec_to_duration(t)
            p.time_from_start = Duration(sec=s, nanosec=ns)
            msg.points.append(p)
        self.pub.publish(msg)

    def _hold(self):
        self._send(UPPER_BODY_JOINTS, [([self.measured[n] for n in UPPER_BODY_JOINTS], 0.2)])
        self.cmd = dict(self.measured)

    def _on_walk_request(self, m):
        from std_msgs.msg import Bool
        self.walk_on = bool(m.data)
        if not self.walk_on:
            self.walk_req, self.walk_req_t = None, None
        self.walk_on_pub.publish(Bool(data=self.walk_on))
        self.get_logger().info(f"walking {'on' if self.walk_on else 'off'}")

    def _fb_sample(self, now):
        """Leg targets and base pose request of the running full-body clip at task time (held before / after)."""
        fb = self.fb_task
        tau = max(0.0, now - fb["t0"])
        legs = None if fb["legs"] is None else dict(zip(fb["legs"].joint_names, map(float, fb["legs"].sample(tau))))
        pose = None
        if fb["base"] is not None:
            b = dict(zip(fb["base"].joint_names, map(float, fb["base"].sample(tau))))
            last = self.pose_gate.last if self.full else (0.0, 0.0, 0.81, 0.0, 0.0)
            pose = (fb["xy0"][0] + b.get("base_x", 0.0), fb["xy0"][1] + b.get("base_y", 0.0), b.get("base_z", last[2]),
                    b.get("base_roll", 0.0), b.get("base_yaw", 0.0))
        return legs, pose

    def _cancel_task(self, reason):
        if self.tracker is not None and self.tracker.status == "running":
            self.tracker.cancel()
            self._event(self.task_id, "cancelled", reason)
        self.tracker = None
        self.fb_task = None

    # ------------------------------------------------------------------ callbacks
    def _on_js(self, m):
        if self.legs:
            for n, p in zip(m.name, m.position):
                if n in self.leg_names:
                    self.leg_measured[n] = float(p)
        for n, p in zip(m.name, m.position):
            if n in self.measured:
                self.measured[n] = float(p)
        self.have_state = True

    def _on_target(self, m):
        self.inbox.push_target(({n: float(p) for n, p in zip(m.name, m.position)},
                                m.header.stamp.sec + m.header.stamp.nanosec * 1e-9))

    def _on_mode(self, m):
        self.inbox.push_mode(m.data)

    def _on_brain(self, m):
        self.get_logger().info(f"brain trajectory received ({m.header.frame_id}, {len(m.joint_names)} channels)")
        self.inbox.push_brain(m)

    def _on_walk(self, m):
        self.walk_req = (m.twist.linear.x, m.twist.linear.y, m.twist.angular.z)
        self.walk_req_t = self._now()           # receive time on our clock (the walk node may use another clock)
        self.wp_req_t = time.monotonic()        # the walk-policy loop runs on the steady wall clock (as INC-0068)

    # ------------------------------------------------------------------ physics walking policy (flag rl_walk_policy)
    def _on_wp_target(self, m):
        self.wp_target = {n: float(p) for n, p in zip(m.name, m.position)}
        self.wp_target_t = time.monotonic()

    def _on_wp_js(self, m):
        for n, p in zip(m.name, m.position):
            if n in LEG_JOINTS:
                self.wp_measured[n] = float(p)

    def _on_wp_status(self, m):
        try:
            self.wp_fallen = self.wp_fallen or bool(json.loads(m.data).get("fallen", False))
        except (ValueError, AttributeError):
            pass

    def _wp_tick(self, stop=False):
        if stop:
            self.walk_req, self.wp_req_t = None, None
        allowed = not self.stopped and self.mode == "camera" and self.walk_on
        out = self.wp_gate.tick(time.monotonic(), stop=stop, allowed=allowed, walk_req=self.walk_req,
                                walk_req_t=self.wp_req_t, leg_target=self.wp_target, leg_target_t=self.wp_target_t,
                                measured=self.wp_measured, fallen=self.wp_fallen)
        self.wp_counts[f"cmd_{out.cmd_status}"] += 1
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "pelvis"
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z = out.cmd_vel
        self.wp_cmd_pub.publish(msg)
        if len(self.wp_measured) == len(LEG_JOINTS):          # no actuator command before the legs are measured
            self.wp_counts[f"legs_{out.leg_status}"] += 1
            js = JointState()
            js.header.stamp = msg.header.stamp
            js.name = list(LEG_JOINTS)
            js.position = [float(out.legs[n]) for n in LEG_JOINTS]
            self.wp_pub.publish(js)

    def _publish_base(self, v):
        if not self.walk:
            return
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "pelvis"
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z = v
        self.base_pub.publish(msg)

    def _on_legs(self, m):
        self.leg_target = {n: float(p) for n, p in zip(m.name, m.position)}
        self.leg_target_t = self._now()

    def _send_legs(self, q):
        msg = JointTrajectory()
        msg.joint_names = list(self.leg_names)
        p = JointTrajectoryPoint(positions=[q[n] for n in self.leg_names])
        s, ns = sec_to_duration(2.0 / self.get_parameter("rate_hz").value)
        p.time_from_start = Duration(sec=s, nanosec=ns)
        msg.points.append(p)
        self.leg_pub.publish(msg)

    def _on_pose_req(self, m):
        p, o = m.pose.position, m.pose.orientation
        # orientation carries Rz(yaw) Rx(roll) as a quaternion
        roll = math.atan2(2 * (o.w * o.x + o.y * o.z), 1 - 2 * (o.x * o.x + o.y * o.y))
        yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z))
        self.pose_req, self.pose_req_t = (p.x, p.y, p.z, roll, yaw), self._now()

    def _full_body_pose(self, now):
        """Base pose request: xy and feet-on-floor z from the foot lock on the MEASURED legs (with the orientation the
        gate last set), flight + yaw / roll from teleop's request (position.z = flight above the feet-on-floor height)."""
        if self.pose_req is None or len(self.leg_measured) < 12:
            return None
        _, _, flight, roll, yaw = self.pose_req
        _, _, _, groll, gyaw = self.pose_gate.last
        cr, sr, cy, sy = math.cos(groll), math.sin(groll), math.cos(gyaw), math.sin(gyaw)
        R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        st = self.footlock.update(self.leg_measured, R, flight)
        return (st.pos[0], st.pos[1], st.pos[2], roll, yaw)

    def _send_pose(self, pose):
        x, y, z, roll, yaw = pose
        m = PoseStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "walk_odom"
        m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, z
        cr, sr, cy, sy = math.cos(roll / 2), math.sin(roll / 2), math.cos(yaw / 2), math.sin(yaw / 2)
        m.pose.orientation.w, m.pose.orientation.x = cy * cr, cy * sr
        m.pose.orientation.y, m.pose.orientation.z = sy * sr, sy * cr
        self.pose_pub.publish(m)

    def _hold_base_pose(self):
        if not self.full:
            return
        self.pose_req, self.pose_req_t = None, None
        self.pose_gate.freeze()
        self._send_pose(self.pose_gate.step(None, None, self._now(), False).pose)

    def _hold_legs(self):
        if not self.legs:
            return
        self.leg_target, self.leg_target_t = None, None
        if len(self.leg_measured) == len(self.leg_names):
            self.leg_gate.freeze(self.leg_measured)
        out = self.leg_gate.step(None, None, self._now(), self.leg_measured, False)
        self._send_legs(out.q)

    def _publish_base_zero(self):
        self.walk_req, self.walk_req_t = None, None
        self._publish_base((0.0, 0.0, 0.0))

    # ------------------------------------------------------------------ RL policy (flag rl_stage2_live)
    def _rl_now(self):
        """The RL loop's clock: monotonic WALL time (the MuJoCo + policy nodes run on the wall clock; Gazebo is display
        only and must not pace the loop, INC-0068)."""
        return time.monotonic()

    def _on_rl_target(self, m):
        """Event-driven: gate each target as it arrives (no timer phase between policy and sim, INC-0068)."""
        self.rl_target = {n: float(p) for n, p in zip(m.name, m.position)}
        self.rl_target_t = self._rl_now()                       # receive time on our own clock
        self.rl_mode = m.header.frame_id or "track"
        self._rl_gate_step()

    def _rl_gate_step(self, stop=False):
        if len(self.rl_measured) < len(self.rl_names):
            return
        now = self._rl_now()
        nfb = self.rl_gate.fallback_events
        out = self.rl_gate.step(self.rl_target, self.rl_target_t, self.rl_mode, now, self.rl_measured,
                                self.mode == "camera", stop, self.rl_fallen or self.rl_mode == "off")
        self.rl_counts[out.status] += 1
        if self.rl_gate.fallback_events != nfb:
            age = float("nan") if self.rl_target_t is None else now - self.rl_target_t
            self.get_logger().warn(f"RL gate FALLBACK #{self.rl_gate.fallback_events}: no fresh stand target for "
                                   f"{self.get_parameter('rl_stand_fresh_s').value:.2f} s -> PD hold at the last command "
                                   f"(last target {age * 1e3:.0f} ms ago; watchdog gap {self.rl_wd_gap * 1e3:.0f} ms)")
        self.rl_last_step = now
        if not self.rl_gate.engaged:       # nothing reaches the sim before the policy's first passed target (INC-0067)
            return
        msg = JointState(name=list(self.rl_names), position=[out.q[n] for n in self.rl_names])
        msg.header.stamp = self.get_clock().now().to_msg()
        self.rl_pub.publish(msg)

    def _on_rl_status(self, m):
        try:
            self.rl_fallen = self.rl_fallen or json.loads(m.data).get("status") == "fallen"
        except ValueError:
            pass

    def _on_rl_js(self, m):
        self.rl_measured.update({n: float(p) for n, p in zip(m.name, m.position)})

    def _on_rl_odom(self, m):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        self.rl_pose = ((p.x, p.y, p.z), (o.w, o.x, o.y, o.z))

    def _rl_display_tick(self, now, d):
        neck = self.target if self.mode == "camera" else None
        out = self.rl_display.step(self.rl_measured if len(self.rl_measured) >= len(self.rl_names) else None,
                                   self.rl_pose, neck, self.target_t, now, d.stop)
        self.rl_disp_counts[out.status] += 1
        if out.status != "ok":
            return
        dt = 2.0 / self.get_parameter("rate_hz").value
        self._send(UPPER_BODY_JOINTS, [([out.upper[n] for n in UPPER_BODY_JOINTS], dt)])
        msg = JointTrajectory()
        msg.joint_names = list(LEG_JOINTS)
        pt = JointTrajectoryPoint(positions=[out.legs[n] for n in LEG_JOINTS])
        s, ns = sec_to_duration(dt)
        pt.time_from_start = Duration(sec=s, nanosec=ns)
        msg.points.append(pt)
        self.rl_leg_pub.publish(msg)
        (x, y, z), (w, qx, qy, qz) = out.pose
        ps = PoseStamped()
        ps.header.stamp, ps.header.frame_id = self.get_clock().now().to_msg(), "walk_odom"
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = x, y, z
        o = ps.pose.orientation
        o.w, o.x, o.y, o.z = w, qx, qy, qz
        self.rl_pose_pub.publish(ps)

    def _rl_tick(self, now, d):
        self._rl_display_tick(now, d)
        if d.stop:                                             # latched already in _on_stop; re-latching is harmless
            self._rl_gate_step(stop=True)

    def _rl_watchdog(self):
        """No target lately (wall clock): step the gate so its stale / fallback path acts within stand_fresh_s."""
        t = self._rl_now()
        self.rl_wd_gap, self.rl_wd_t = t - self.rl_wd_t, t        # > 1 period: this node itself was stalled
        if self._rl_now() - self.rl_last_step > 1.5 / self.get_parameter("rate_hz").value:
            self._rl_gate_step()

    def _on_stop(self, _):
        """Acts at once (no waiting for the tick) AND marks the tick, so nothing else in it can undo the stop."""
        self.inbox.push_stop()
        self._apply_stop()
        if self.rl:                                   # latch the RL gate's stop at once (stop always wins)
            self._rl_gate_step(stop=True)
        if self.wp:                                   # walk policy: zero cmd_vel at once, latched until a new mode
            self._wp_tick(stop=True)

    # ------------------------------------------------------------------ applied from the tick
    def _apply_stop(self):
        self._publish_base_zero()
        if self.rl:            # version A: the RL display path handles the stop (MuJoCo state forwarded, neck held)
            self.stopped = True
            self.target, self.target_t = None, None
            self._cancel_task("stopped")
            self.get_logger().warn("STOP: RL gate latched; the policy stands (display keeps the MuJoCo state)")
            return
        self._hold_base_pose()
        self._hold_legs()
        self.stopped = True
        self.target, self.target_t = None, None
        self._cancel_task("stopped")
        if self.have_state:
            self._hold()
        self.get_logger().warn("STOP: holding measured pose until a new mode is set")

    def _apply_mode(self, new):
        if new != self.mode:
            self._cancel_task(f"mode changed to {new}")
            if self.have_state:
                self._hold()
        self.mode, self.stopped = new, new == "idle"
        self.cmd = dict(self.measured)
        self.get_logger().info(f"mode -> {new}")

    @staticmethod
    def _task_id(m):
        tid = None
        if m.header.frame_id.startswith("task:"):
            try:
                tid = int(m.header.frame_id[5:])
            except ValueError:
                tid = None
        return tid

    def _apply_brain(self, m):
        tid = self._task_id(m)
        if self.stopped or self.mode != "command":
            return self._event(tid, "rejected", f"not accepting brain motion in mode {self.mode}"
                               + (" (stopped)" if self.stopped else ""))
        if not self.have_state:
            return self._event(tid, "rejected", "no /joint_states yet")
        try:
            pts = [(list(p.positions), p.time_from_start.sec + p.time_from_start.nanosec * 1e-9) for p in m.points]
            clip = points_to_clip(m.joint_names, pts)
        except Exception as e:  # noqa: BLE001  malformed trajectory
            return self._event(tid, "rejected", f"invalid trajectory: {e}")
        # full-body teach clip: legs + base channels re-checked here (the LAST gate), streamed by the tick
        upper, legs, base = split(clip)
        fb = None
        if legs is not None or base is not None:
            if (legs is not None and not self.legs) or (base is not None and not self.full):
                return self._event(tid, "rejected", "full-body clip but this launch has no leg / base control "
                                                    "(kinematic_walk:=true full_body:=true)")
            v = check_full_body(clip, stand_z=self.get_parameter("stand_z").value if self.full else 0.81)
            if not v.ok:
                return self._event(tid, "rejected", f"{v.rule}: {v.reason}")
            if upper is None:
                return self._event(tid, "rejected", "full-body clip without upper-body joints")
            clip, fb = upper, {"legs": legs, "base": base}
        traj, v = self.sf.prepare(clip, start=dict(self.measured))
        if not v.ok:
            return self._event(tid, "rejected", f"{v.rule}: {v.reason}")
        self._cancel_task("replaced by a new motion")
        if fb is not None:
            fb["t0"] = self._now() + (traj.duration - clip.duration)      # after the approach
            fb["xy0"] = self.pose_gate.last[:2] if self.full else (0.0, 0.0)
            self.fb_task = fb
        names, points = clip_to_points(traj)
        self._send(names, points)
        self.task_id = tid
        final = dict(zip(names, points[-1][0]))
        self.tracker = TrajectoryTracker(final, self._now(), traj.duration, self.get_parameter("done_tolerance").value,
                                         self.get_parameter("settle_s").value)
        self._event(tid, "accepted")

    # ------------------------------------------------------------------ periodic
    def _tick(self):
        now = self._now()
        d = self.inbox.drain()
        if d.stop:                    # already applied (hold sent) in _on_stop; here it only vetoes the rest
            self.stopped, self.target, self.target_t = True, None, None
        if d.mode is not None:
            self._apply_mode(d.mode)
            if self.rl and not d.stop:
                self.rl_gate.clear_stop(now)          # a mode message in a LATER tick than the stop unlatches it
                self.rl_display.clear_stop(now)
        for m, reason in d.rejected:
            self._event(self._task_id(m), "rejected", reason)
        for m in d.brain:
            self._apply_brain(m)
        if d.target is not None:
            self.target, self.target_t = d.target
        if self.tracker is not None:
            st = self.tracker.update(now, self.measured)
            if st in ("done", "aborted"):
                reason = "" if st == "done" else f"tracking error {self.tracker.max_err:.3f} rad at the end"
                self._event(self.task_id, st, reason)
                self.tracker = None
                self.fb_task = None
        if self.rl:                                   # version A: the policy drives the MuJoCo robot; no kinematic outputs
            self._rl_tick(now, d)
            return
        if self.wp:                                   # physics walking: cmd_vel comes only from the walk-policy gate
            if d.mode is not None and not d.stop:
                self.wp_gate.clear_stop()             # a mode message in a LATER tick than the stop unlatches it
            self._wp_tick(stop=d.stop)
        elif self.walk:
            if d.stop:
                self.walk_req, self.walk_req_t = None, None
            out = self.base_gate.step(self.walk_req, self.walk_req_t, now,
                                      not self.stopped and self.mode == "camera" and self.walk_on)
            self.walk_counts[out.status] += 1
            self._publish_base(out.v)
        follow = not self.stopped and self.mode in ("camera", "teach")          # operator drives legs / base
        playing = not self.stopped and self.mode == "command" and self.fb_task is not None
        fb_legs, fb_pose = self._fb_sample(now) if playing else (None, None)
        if self.full:
            if d.stop:
                self.pose_req, self.pose_req_t = None, None
            if playing and fb_pose is not None:
                po = self.pose_gate.step(fb_pose, now, now, True)
            else:
                req = self._full_body_pose(now)
                if req is not None and not self.walk_on:          # walking off: base xy stays, the rest follows
                    req = (*self.pose_gate.last[:2], *req[2:])
                po = self.pose_gate.step(req, self.pose_req_t, now, follow)
            self.pose_counts[po.status] += 1
            self._send_pose(po.pose)
        if self.legs and len(self.leg_measured) == len(self.leg_names):
            if d.stop:
                self.leg_target, self.leg_target_t = None, None
            if playing and fb_legs is not None:
                lo = self.leg_gate.step(fb_legs, now, now, self.leg_measured, True)
            else:
                lo = self.leg_gate.step(self.leg_target, self.leg_target_t, now, self.leg_measured, follow)
            self.leg_counts[lo.status] += 1
            self._send_legs(lo.q)
        if self.stopped or self.mode not in ("camera", "teach") or not self.have_state:
            return
        if self.cmd is None:
            self.cmd = dict(self.measured)
        out = self.gate.step(self.target, self.target_t, now, self.cmd)
        self.counts[out.status] += 1
        if out.status in ("ok", "clamped", "rate_limited"):
            self._send(UPPER_BODY_JOINTS, [([out.command[n] for n in UPPER_BODY_JOINTS], 2.0 / self.get_parameter("rate_hz").value)])
            self.cmd = out.command
            if self.target_t is not None:
                self.lat.append((now - self.target_t) * 1e3)

    def _publish_stats(self):
        lat = np.asarray(self.lat) if self.lat else np.array([np.nan])
        self.stats.publish(String(data=json.dumps({"mode": self.mode, "stopped": self.stopped, "gate": dict(self.counts),
                                                   "walk_gate": dict(self.walk_counts),
                                                   "leg_gate": dict(self.leg_counts),
                                                   "rl_gate": dict(self.rl_counts),
                                                   "rl_display": dict(getattr(self, "rl_disp_counts", {})),
                                                   "target_to_cmd_ms": {"p50": float(np.nanpercentile(lat, 50)),
                                                                        "p95": float(np.nanpercentile(lat, 95)),
                                                                        "n": int(len(self.lat))}})))


def main():
    rclpy.init()
    node = SafetyNode()
    out = os.environ.get("HUMANOID_PROFILE_OUT")        # diagnostics: cProfile, dumped every 10 s
    if out:
        import cProfile
        prof = cProfile.Profile()

        def dump():
            prof.dump_stats(out)
            prof.enable()
        node.create_timer(10.0, dump, clock=Clock(clock_type=ClockType.STEADY_TIME))
        prof.enable()
    try:
        if os.environ.get("HUMANOID_EVENTS_EXECUTOR") == "1":      # diagnostics (INC-0070): rclpy's experimental executor
            from rclpy.experimental import EventsExecutor
            ex = EventsExecutor()
            ex.add_node(node)
            node.get_logger().info("EventsExecutor (experimental)")
            ex.spin()
        else:
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
