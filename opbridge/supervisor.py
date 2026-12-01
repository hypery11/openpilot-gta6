"""opbridge decision timing: when to switch to route following, how long to wait, how
long to pause after giving up, how far the camera may drift before R3 pulls it back.

All of it lives in the [supervisor] section of the settings (opbridge/settings.py); editing configs/opbridge.local.toml
takes effect while driving, and `--set supervisor.parked_wait_s=8` works for
A/B. Used in: opbridge/run.py, opbridge/loop/drive.py, nav.py, gates.py.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SupervisorConfig:
    # after unstuck recovery (opgta6/control/recovery.py) tries too often
    # within window_s and gives up: stay disengaged this long before retrying
    give_up_pause_s: float = 15.0
    # when disengaging because of no lane, camera drift or wrong-way, first brake to a stop in the current
    # direction for this long (2026-11-20: letting go let the car coast at 26 km/h into grass and a wall)
    brake_hold_s: float = 4.0
    # openpilot quits on its own (excessiveActuation, commIssue) while we still want to
    # drive: brake to a stop for this long (2026-11-20: coasted 15 s with nobody in control)
    op_fault_brake_s: float = 6.0
    # engaged and stopped where no lane is visible (dirt slope, middle of an intersection)
    # this long, with a route → switch to route following (2026-11-20 run 13: kept waiting)
    stall_to_route_s: float = 6.0
    # stopped and openpilot cannot engage (parking lot, farm, off road) this long, with a route → switch to route following
    noengage_to_route_s: float = 8.0
    # route line missing this long while route following → abandon this turn / route following
    route_lost_s: float = 4.0
    # route behind the car (U-turn needed) this long before doing a K-turn
    route_behind_s: float = 1.0
    # max K-turns within kturn_window_s (prevents turning around in place forever)
    kturn_max: int = 5
    kturn_window_s: float = 60.0
    # no U-turns in traffic; drive straight ahead this long instead: openpilot takes over once it sees a lane, and GTA
    # re-plans the route (2026-11-22 run 93: a K-turn in traffic hit
    # the car alongside → its driver got out and started a fight)
    go_forward_s: float = 12.0
    # openpilot engaged within this long → assume we are in traffic (no U-turn)
    traffic_after_engaged_s: float = 20.0
    # route following blocked by a stopped obstacle this long before reversing around it: cars queueing
    # at an intersection will move (measured: reversing after 2.5 s left the car crooked in traffic)
    parked_wait_s: float = 15.0
    # just handed over because "openpilot is blocked by a stopped obstacle": go around
    # after this long (2026-11-21: 25 s + 15 s before reversing started, too long)
    parked_wait_handoff_s: float = 3.0
    # route seen on the minimap within this long → still counts as having a route
    route_memory_s: float = 180.0
    # no lane lines for this long → treat as an unmarked road, limit to --unmarked-kph
    # (2026-11-20 run 18: drove into a vegetable patch on a farm track at cruise speed)
    no_lines_s: float = 3.0
    # wrong-way recovery back to the right side makes no progress this
    # long → give up, mute wrong-way detection for wrong_way_mute_s
    wrong_way_stuck_s: float = 15.0
    wrong_way_mute_s: float = 30.0
    # camera (minimap arrow angle) off the rear of the car by more than this many degrees: engagement not allowed
    cam_gate_deg: float = 12.0
    # when stopped, press R3 to pull the camera back behind the car at this offset
    # (2026-11-20 run 20: at 24° off, neither side acted; stuck for 2 minutes)
    cam_reset_deg_stopped: float = 25.0
    # route following: press R3 at this offset; engaged: disengage after 1 s at
    # this offset (with the camera facing sideways openpilot is not seeing ahead)
    cam_reset_deg_driving: float = 35.0
    # min interval between two R3 resets (route following / stopped)
    cam_reset_every_s: float = 3.0
    cam_reset_every_stopped_s: float = 4.0
    # offset beyond cam_gate_deg blocking engagement this long → also press R3
    cam_gate_reset_s: float = 3.0
    # how long to hold R3 (GTA needs to see a press and a release before it pulls the chase camera back behind the car)
    cam_reset_press_s: float = 0.4
    # after an R3 reset, the camera counts as back behind the car after this long (before that
    # the minimap rotation and arrow angle disagree, so the route looks like it is behind)
    cam_settle_s: float = 1.5
