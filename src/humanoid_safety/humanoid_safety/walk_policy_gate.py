"""Safety gate for the PHYSICS walking policy (flag rl_walk_policy; humanoid2 S3). Pure Python; no numbers here: the
walk caps / request timeout come from safety.yaml `walk`, the leg speed caps from `rl_walk_policy_legs` (G1+ URDF
actuator limits, INC-0074), the leg positions from the tightened `legs.joint_limit_overrides`.

tick(now, stop, allowed, walk_req, walk_req_t, leg_target, leg_target_t, measured, fallen) -> WalkTick
  cmd_vel (to /humanoid/base/cmd_vel, read by the walk policy node), first match wins:
    fallen   -> zero (latched until reset())
    stopped  -> zero; a stop this tick wins over a walk request of the same tick and is latched until clear_stop()
                (the node calls it for a mode message after the stop's tick, the arbiter rule)
    blocked / stale / invalid / clamped / ok -> BaseVelocityGate (safety.yaml walk); wz is ALWAYS 0 (v1 does not turn)
  legs (to WALK_POLICY_ACTUATOR):
    fallen   -> freeze at the MEASURED pose, latched
    else     -> the policy's target through LegGate (rl_walk_policy_legs caps, tight limits). NOT blocked by stop / mode:
                the policy is what keeps the robot up; stop reaches it as a zero cmd_vel (it holds a stand).
    stale    -> hold the last passed command (LegGate)."""
from __future__ import annotations

from dataclasses import dataclass

from humanoid_safety.base_gate import BaseVelocityGate
from humanoid_safety.leg_gate import rl_walk_leg_gate

WALK_POLICY_TARGET = "/humanoid/walk_policy/leg_target"      # walk policy node -> safety node (JointState)
WALK_POLICY_ACTUATOR = "/humanoid/walk_policy/actuator_cmd"  # safety node -> physics sim (JointState)
CMD_VEL = "/humanoid/base/cmd_vel"
WALK_POLICY_SIM_JOINTS = "/humanoid/walk_policy/sim/joint_states"   # physics sim -> safety node (measured legs)
WALK_POLICY_STATUS = "/humanoid/walk_policy/status"                 # walk policy node -> safety node (JSON: fallen)
ZERO = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class WalkTick:
    cmd_vel: tuple
    cmd_status: str
    legs: dict
    leg_status: str


class WalkPolicyGate:
    def __init__(self, cfg, model, rate_hz: float):
        self.base = BaseVelocityGate(cfg)
        self.legs = rl_walk_leg_gate(cfg, model, rate_hz)
        self.stopped = False
        self.fallen = False

    def clear_stop(self):
        self.stopped = False

    def reset(self):
        self.stopped = self.fallen = False
        self.legs.last = None

    def tick(self, now, *, stop, allowed, walk_req, walk_req_t, leg_target, leg_target_t, measured, fallen) -> WalkTick:
        if fallen and not self.fallen:
            self.fallen = True
            self.legs.freeze(measured)
        if stop:
            self.stopped = True
        if self.fallen:
            hold = self.legs.step(None, None, now, measured, False)
            return WalkTick(ZERO, "fallen", hold.q, "fallen")
        if self.stopped:
            cmd, cst = ZERO, "stopped"
        else:
            b = self.base.step(walk_req, walk_req_t, now, allowed)
            cmd, cst = (b.v[0], b.v[1], 0.0), b.status                # wz always 0 (v1 does not turn)
        leg = self.legs.step(leg_target, leg_target_t, now, measured, True)
        return WalkTick(cmd, cst, leg.q, leg.status)
