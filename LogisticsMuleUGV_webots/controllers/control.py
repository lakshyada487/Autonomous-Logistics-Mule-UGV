"""Shared drive / safety logic for the Mule UGV.

Pure Python: no GPIO, no Webots, no OpenCV imports. The same code runs on the
Raspberry Pi and inside the Webots controller, so the behaviour you show in the
simulation video is the behaviour the real robot has.

Outputs are left/right wheel commands in the range -1..1 (fraction of full
scale). The caller converts to PWM duty (Pi) or rad/s (Webots).
"""
from dataclasses import dataclass, field
import time

# Operating modes
STOPPED, MANUAL, FOLLOW = "STOPPED", "MANUAL", "FOLLOW"

# Obstacle states reported to the dashboard
CLEAR, SLOWING, OBSTACLE_STOP, SENSOR_FAULT = "CLEAR", "SLOWING", "OBSTACLE_STOP", "SENSOR_FAULT"


@dataclass
class Params:
    stop_cm: float = 30.0       # stop when the front ultrasonic reads <= this
    release_cm: float = 35.0    # hysteresis: only resume above this
    slow_cm: float = 80.0       # start slowing inside this distance
    cruise: float = 0.5         # forward speed (fraction of full scale)
    min_scale: float = 0.25     # slowest creep while approaching (avoids stalling)
    turn_speed: float = 0.45    # spin speed for manual LEFT / RIGHT
    steer_gain: float = 0.6     # follow-me steering gain on normalised image error
    reverse_scale: float = 0.6  # BACKWARD speed relative to cruise (no rear sensor)
    search_spin: float = 0.0    # spin speed when FOLLOW has no target (0 = just stop)
    manual_ttl: float = 0.6     # s; manual commands expire (dead-man switch)


@dataclass
class Controller:
    p: Params = field(default_factory=Params)
    mode: str = STOPPED
    manual_cmd: str = "HALT"
    manual_time: float = 0.0
    last_cmd: str = "STOP"
    obstacle: str = CLEAR
    _blocked: bool = False

    # ---- command handling -------------------------------------------------
    def handle_command(self, cmd, now=None):
        """Apply one dashboard command. Returns a short log line (or None)."""
        now = time.monotonic() if now is None else now
        cmd = (cmd or "").upper()
        if cmd == "START":
            self.mode, self.manual_cmd = MANUAL, "HALT"
        elif cmd == "STOP":
            self.mode, self.manual_cmd = STOPPED, "HALT"
        elif cmd == "FOLLOW":
            self.mode = FOLLOW
        elif cmd in ("FORWARD", "BACKWARD", "LEFT", "RIGHT"):
            if self.mode == STOPPED:
                return "Command ignored: press START first."
            if self.mode == FOLLOW:
                self.mode = MANUAL
            refresh = self.mode == MANUAL and self.manual_cmd == cmd   # held button re-sending
            self.manual_cmd, self.manual_time = cmd, now
            if refresh:
                return None                                            # keep the log quiet
        elif cmd == "HALT":
            self.manual_cmd = "HALT"
        else:
            return f"Unknown command: {cmd}"
        self.last_cmd = cmd
        return f"Command: {cmd}"

    # ---- obstacle logic ---------------------------------------------------
    def speed_scale(self, front_cm):
        """0..1 forward-speed limiter from the front ultrasonic reading."""
        p = self.p
        if front_cm is None:
            self._blocked, self.obstacle = True, SENSOR_FAULT   # fail safe
            return 0.0
        if self._blocked and self.obstacle != SENSOR_FAULT:
            if front_cm >= p.release_cm:
                self._blocked = False
        elif self.obstacle == SENSOR_FAULT:
            self._blocked = front_cm <= p.stop_cm
        if front_cm <= p.stop_cm:
            self._blocked = True
        if self._blocked:
            self.obstacle = OBSTACLE_STOP
            return 0.0
        if front_cm >= p.slow_cm:
            self.obstacle = CLEAR
            return 1.0
        self.obstacle = SLOWING
        frac = (front_cm - p.stop_cm) / (p.slow_cm - p.stop_cm)
        return max(p.min_scale, min(1.0, frac))

    # ---- main entry -------------------------------------------------------
    def step(self, front_cm, target=None, frame_w=640, now=None):
        """Return (left, right) wheel commands in -1..1.

        target: None or (cx, cy, w, h) in pixels for the thing to follow.
        """
        now = time.monotonic() if now is None else now
        p = self.p
        scale = self.speed_scale(front_cm)
        left = right = 0.0

        if self.mode == MANUAL:
            if self.manual_cmd != "HALT" and now - self.manual_time > p.manual_ttl:
                self.manual_cmd = "HALT"                       # dead-man timeout
            c = self.manual_cmd
            if c == "FORWARD":
                left = right = p.cruise * scale                # blocked -> 0
            elif c == "BACKWARD":
                left = right = -p.cruise * p.reverse_scale
            elif c == "LEFT":
                left, right = -p.turn_speed, p.turn_speed
            elif c == "RIGHT":
                left, right = p.turn_speed, -p.turn_speed

        elif self.mode == FOLLOW:
            if target is not None:
                err = (target[0] - frame_w / 2.0) / (frame_w / 2.0)   # -1 left .. +1 right
                fwd = p.cruise * scale
                steer = p.steer_gain * err * p.cruise
                left, right = fwd + steer, fwd - steer
                if scale == 0.0:                                # at the obstacle: hold still
                    left = right = 0.0
            elif p.search_spin:
                left, right = p.search_spin, -p.search_spin

        clamp = lambda v: max(-1.0, min(1.0, v))
        return clamp(left), clamp(right)


def pick_target(detections, frame_w=640, frame_h=480):
    """Largest detection (usually the closest) -> (cx, cy, w, h) or None.

    detections: iterable of objects with a .box = (x, y, w, h) attribute.
    """
    best = max(detections, key=lambda d: d.box[2] * d.box[3], default=None)
    if best is None:
        return None
    x, y, w, h = best.box
    return (x + w / 2.0, y + h / 2.0, w, h)
