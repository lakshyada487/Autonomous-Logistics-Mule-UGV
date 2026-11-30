#!/usr/bin/env python3
"""
Logistics Mule UGV - onboard Raspberry Pi server
=================================================
Pin numbers are BCM and come from the builder's handwritten pin notes.

  Right L298N: IN1=17 IN2=27 EN=12 | IN3=22 IN4=6  EN=13
  Left  L298N: IN1=24 IN2=25 EN=18 | IN3=8  IN4=7  EN=19
  HC-SR04 front: TRIG=5   ECHO=23   (echo through 1k/2k divider)
  HC-SR04 left : TRIG=16  ECHO=20
  HC-SR04 right: TRIG=21  ECHO=26
  MPU-6050 (I2C bus 1): SDA=GPIO2, SCL=GPIO3, address 0x68
  Pi camera: CSI ribbon cable (no GPIO)
  GPS NEO-6M: intentionally not used here.

Ports
  :8000  control + telemetry API (CORS enabled, so the dashboard can be opened from anywhere)
  :5000  MJPEG camera stream at "/"   (same address the dashboard already used)

Run
  python3 ugv_pi_server.py            # real hardware
  python3 ugv_pi_server.py --mock     # no hardware needed (any computer), fake sensors
  python3 ugv_pi_server.py --no-camera          # if another script already owns port 5000
  python3 ugv_pi_server.py --invert-left        # if the left wheels spin the wrong way
"""
import argparse
import atexit
import io
import json
import math
import random
import signal
import socketserver
import sys
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ---------------------------------------------------------------- pin map (BCM)
RIGHT_CHANNELS = [  # (IN_a, IN_b, EN)
    (17, 27, 12),
    (22, 6, 13),
]
LEFT_CHANNELS = [
    (24, 25, 18),
    (8, 7, 19),
]
ULTRASONICS = {     # name: (TRIG, ECHO)
    "front": (5, 23),
    "left": (16, 20),
    "right": (21, 26),
}
I2C_BUS = 1
MPU_ADDRS = (0x68, 0x69)

# ---------------------------------------------------------------- behaviour
API_PORT = 8000
CAMERA_PORT = 5000
DEFAULT_SPEED = 0.6          # 0..1 PWM duty for straight driving
TURN_FACTOR = 0.85           # spot-turn duty = speed * this
WATCHDOG_S = 0.6             # no command for this long -> motors stop
FRONT_STOP_CM = 25           # forward motion is blocked below this distance
LOOP_HZ = 20
PWM_HZ = 1000
MAX_RANGE_M = 2.0


# ================================================================= hardware: real
class RealMotorChannel:
    def __init__(self, in_a, in_b, en):
        from gpiozero import DigitalOutputDevice, PWMOutputDevice
        self.a = DigitalOutputDevice(in_a)
        self.b = DigitalOutputDevice(in_b)
        self.en = PWMOutputDevice(en, frequency=PWM_HZ)

    def drive(self, v):
        v = max(-1.0, min(1.0, v))
        if v > 0:
            self.a.on(); self.b.off()
        elif v < 0:
            self.a.off(); self.b.on()
        else:
            self.a.off(); self.b.off()
        self.en.value = abs(v)

    def close(self):
        self.drive(0)
        for d in (self.a, self.b, self.en):
            d.close()


class RealUltrasonic:
    def __init__(self, trig, echo):
        from gpiozero import DistanceSensor
        warnings.filterwarnings("ignore", module="gpiozero")
        self.s = DistanceSensor(echo=echo, trigger=trig, max_distance=MAX_RANGE_M,
                                queue_len=5)

    def read_cm(self):
        try:
            return round(self.s.distance * 100.0, 1)
        except Exception:
            return None

    def close(self):
        self.s.close()


class MPU6050:
    PWR, SMPLRT, CONFIG, GYRO_CFG, ACC_CFG, DATA = 0x6B, 0x19, 0x1A, 0x1B, 0x1C, 0x3B

    def __init__(self, bus=I2C_BUS):
        try:
            from smbus2 import SMBus
        except ImportError:
            from smbus import SMBus      # python3-smbus ships with Raspberry Pi OS
        self.bus = SMBus(bus)
        self.addr = None
        for a in MPU_ADDRS:
            try:
                self.bus.read_byte_data(a, 0x75)   # WHO_AM_I
                self.addr = a
                break
            except OSError:
                continue
        if self.addr is None:
            raise OSError("MPU-6050 not found on I2C (check SDA/SCL, 3.3V, `i2cdetect -y 1`)")
        w = lambda r, v: self.bus.write_byte_data(self.addr, r, v)
        w(self.PWR, 0x01)        # wake, clock = gyro X PLL
        w(self.SMPLRT, 9)        # 1 kHz / (1+9) = 100 Hz
        w(self.CONFIG, 0x03)     # DLPF ~44 Hz
        w(self.GYRO_CFG, 0x00)   # +-250 deg/s
        w(self.ACC_CFG, 0x00)    # +-2 g

    def read(self):
        d = self.bus.read_i2c_block_data(self.addr, self.DATA, 14)
        s16 = lambda i: int.from_bytes(bytes(d[i:i + 2]), "big", signed=True)
        ax, ay, az = s16(0) / 16384.0, s16(2) / 16384.0, s16(4) / 16384.0
        temp = s16(6) / 340.0 + 36.53
        gx, gy, gz = s16(8) / 131.0, s16(10) / 131.0, s16(12) / 131.0
        return (ax, ay, az), (gx, gy, gz), temp

    def close(self):
        self.bus.close()


# ================================================================= hardware: mock
class MockMotorChannel:
    def __init__(self, *_):
        self.v = 0.0

    def drive(self, v):
        self.v = max(-1.0, min(1.0, v))

    def close(self):
        pass


class MockUltrasonic:
    def __init__(self, *_):
        self.d = random.uniform(80, 180)

    def read_cm(self):
        self.d = min(250, max(8, self.d + random.uniform(-6, 6)))
        return round(self.d, 1)

    def close(self):
        pass


class MockIMU:
    def __init__(self):
        self.drive = None      # set by Robot so the fake gyro follows commanded turns

    def read(self):
        turn = self.drive() if self.drive else 0.0
        gz = turn * 60.0 + random.uniform(-0.3, 0.3)
        return ((random.uniform(-.02, .02), random.uniform(-.02, .02), 1.0),
                (random.uniform(-.2, .2), random.uniform(-.2, .2), gz),
                31.0 + random.uniform(-0.2, 0.2))

    def close(self):
        pass


# ================================================================= robot logic
class Robot:
    def __init__(self, mock, invert_left, invert_right, speed):
        self.mock = mock
        self.lock = threading.Lock()
        self.armed = False
        self.cmd = "HALT"
        self.cmd_t = 0.0
        self.speed = speed
        self.sign_l = -1 if invert_left else 1
        self.sign_r = -1 if invert_right else 1
        self.faults = []
        self.running = True

        M = MockMotorChannel if mock else RealMotorChannel
        U = MockUltrasonic if mock else RealUltrasonic
        self.right = [self._try(lambda c=c: M(*c), f"right motor {c}") for c in RIGHT_CHANNELS]
        self.left = [self._try(lambda c=c: M(*c), f"left motor {c}") for c in LEFT_CHANNELS]
        self.sonar = {n: self._try(lambda p=p: U(*p), f"ultrasonic {n}")
                      for n, p in ULTRASONICS.items()}
        self.imu = self._try(MockIMU if mock else MPU6050, "MPU-6050")
        if mock and self.imu:
            self.imu.drive = lambda: self._turn_rate

        self._turn_rate = 0.0
        self.dist = {n: None for n in ULTRASONICS}
        self.heading = 0.0
        self.gyro_bias = (0.0, 0.0, 0.0)
        self.accel = (0.0, 0.0, 0.0)
        self.gyro = (0.0, 0.0, 0.0)
        self.temp = None
        self.pitch = self.roll = 0.0
        self.blocked = False
        self.last_sent = (0.0, 0.0)

        threading.Thread(target=self._imu_loop, daemon=True).start()
        threading.Thread(target=self._sonar_loop, daemon=True).start()
        threading.Thread(target=self._control_loop, daemon=True).start()

    # ---- helpers
    def _try(self, make, label):
        try:
            return make()
        except Exception as e:                       # keep running with a fault flag
            msg = f"{label}: {e}"
            self.faults.append(msg)
            print("[FAULT]", msg, file=sys.stderr)
            return None

    # ---- sensor loops
    def _imu_loop(self):
        if not self.imu:
            return
        # gyro bias calibration - keep the robot still for the first ~2 s
        n, sx, sy, sz = 0, 0.0, 0.0, 0.0
        t_end = time.time() + 2.0
        while time.time() < t_end and self.running:
            try:
                _, g, _ = self.imu.read()
                sx += g[0]; sy += g[1]; sz += g[2]; n += 1
            except OSError:
                pass
            time.sleep(0.01)
        if n:
            self.gyro_bias = (sx / n, sy / n, sz / n)
        last = time.time()
        while self.running:
            try:
                a, g, t = self.imu.read()
            except OSError as e:
                self._set_fault("MPU-6050 read", str(e))
                time.sleep(0.2)
                continue
            now = time.time()
            dt, last = now - last, now
            gz = g[2] - self.gyro_bias[2]
            if abs(gz) < 0.25:                       # dead-band against drift
                gz = 0.0
            with self.lock:
                # Heading is RELATIVE (no magnetometer). Clockwise from above = positive.
                self.heading = (self.heading - gz * dt) % 360.0
                self.accel, self.temp = a, t
                self.gyro = (g[0] - self.gyro_bias[0], g[1] - self.gyro_bias[1], gz)
                self.pitch = math.degrees(math.atan2(-a[0], math.hypot(a[1], a[2])))
                self.roll = math.degrees(math.atan2(a[1], a[2]))
            time.sleep(0.01)

    def _sonar_loop(self):
        while self.running:
            for name, s in self.sonar.items():
                if s:
                    d = s.read_cm()
                    with self.lock:
                        self.dist[name] = d
                time.sleep(0.03)
            time.sleep(0.05)

    def _set_fault(self, key, msg):
        full = f"{key}: {msg}"
        with self.lock:
            if full not in self.faults:
                self.faults.append(full)

    # ---- drive
    def command(self, cmd, speed=None):
        cmd = cmd.upper()
        with self.lock:
            if speed is not None:
                self.speed = max(0.2, min(1.0, float(speed)))
            if cmd == "START":
                self.armed = True
                self.cmd = "HALT"
            elif cmd == "STOP":                       # emergency stop: motion off + disarm
                self.armed = False
                self.cmd = "HALT"
            elif cmd in ("FORWARD", "BACKWARD", "LEFT", "RIGHT", "HALT"):
                self.cmd = cmd
            elif cmd == "ZERO_HEADING":
                self.heading = 0.0
            else:
                raise ValueError(f"unknown command {cmd!r}")
            self.cmd_t = time.time()

    def _control_loop(self):
        period = 1.0 / LOOP_HZ
        while self.running:
            with self.lock:
                cmd, armed, speed = self.cmd, self.armed, self.speed
                stale = (time.time() - self.cmd_t) > WATCHDOG_S
                front = self.dist.get("front")
            if not armed or stale:
                cmd = "HALT"
            self.blocked = False
            if cmd == "FORWARD" and front is not None and front < FRONT_STOP_CM:
                cmd, self.blocked = "HALT", True      # obstacle ahead
            t = speed * TURN_FACTOR
            left, right = {
                "FORWARD": (speed, speed), "BACKWARD": (-speed, -speed),
                "LEFT": (-t, t), "RIGHT": (t, -t),
            }.get(cmd, (0.0, 0.0))
            self._apply(left, right)
            self._turn_rate = (right - left) / 2.0 if cmd in ("LEFT", "RIGHT") else 0.0  # CCW positive
            time.sleep(period)
        self._apply(0.0, 0.0)

    def _apply(self, left, right):
        self.last_sent = (left, right)
        for ch in self.left:
            if ch:
                ch.drive(left * self.sign_l)
        for ch in self.right:
            if ch:
                ch.drive(right * self.sign_r)

    # ---- output
    def telemetry(self):
        with self.lock:
            return {
                "t": round(time.time(), 3),
                "armed": self.armed,
                "cmd": self.cmd,
                "blocked": self.blocked,
                "speed_setting": self.speed,
                "front_cm": self.dist["front"],
                "left_cm": self.dist["left"],
                "right_cm": self.dist["right"],
                "heading_deg": round(self.heading % 360.0, 1) % 360.0,
                "imu_temp_c": None if self.temp is None else round(self.temp, 1),
                "pitch_deg": round(self.pitch, 1),
                "roll_deg": round(self.roll, 1),
                "accel_g": [round(x, 3) for x in self.accel],
                "gyro_dps": [round(x, 2) for x in self.gyro],
                # hardware that is not fitted on this build:
                "battery_v": None, "speed_mps": None, "gps_sats": None,
                "mock": self.mock,
                "faults": list(self.faults),
            }

    def shutdown(self):
        self.running = False
        time.sleep(0.15)
        for ch in self.left + self.right:
            if ch:
                ch.close()
        for s in self.sonar.values():
            if s:
                s.close()
        if self.imu:
            self.imu.close()


# ================================================================= API server
ROBOT = None


class ApiHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path.startswith("/api/telemetry"):
            return self._json(ROBOT.telemetry())
        if self.path.startswith("/api/health"):
            return self._json({"ok": True, "mock": ROBOT.mock})
        if self.path.startswith("/api/events"):      # Server-Sent Events, 10 Hz
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    self.wfile.write(b"data: " + json.dumps(ROBOT.telemetry()).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self.path.startswith("/api/command"):
            return self._json({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n) or b"{}")
            ROBOT.command(data.get("cmd", ""), data.get("speed"))
        except (ValueError, TypeError) as e:
            return self._json({"ok": False, "error": str(e)}, 400)
        self._json({"ok": True, "armed": ROBOT.armed, "cmd": ROBOT.cmd})


class ThreadedHTTP(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


# ================================================================= camera (MJPEG on :5000)
class FrameBuffer(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.cond = threading.Condition()

    def write(self, buf):
        with self.cond:
            self.frame = bytes(buf)
            self.cond.notify_all()
        return len(buf)


def start_camera(port, mock):
    buf = FrameBuffer()
    cam = None
    try:
        if mock:
            raise ImportError("mock mode: using generated test frames")
        from picamera2 import Picamera2
        from picamera2.encoders import MJPEGEncoder
        from picamera2.outputs import FileOutput
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(main={"size": (640, 480)}))
        cam.start_recording(MJPEGEncoder(), FileOutput(buf))
        print("[camera] Pi camera streaming via picamera2")
    except Exception as e:
        try:
            if mock:
                raise ImportError("mock")
            import cv2                                  # USB webcam fallback
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise RuntimeError("no camera found")

            def pump():
                while True:
                    ok, img = cap.read()
                    if ok:
                        buf.write(cv2.imencode(".jpg", img)[1].tobytes())
            threading.Thread(target=pump, daemon=True).start()
            print("[camera] OpenCV fallback streaming")
        except Exception as e2:
            if not mock:
                print(f"[camera] unavailable ({e}; {e2})", file=sys.stderr)
            if not mock:
                ROBOT.faults.append("camera unavailable")
            try:                                         # mock: generated test frames if Pillow exists
                from PIL import Image, ImageDraw

                def fake():
                    n = 0
                    while True:
                        img = Image.new("RGB", (640, 360), (20, 28, 40))
                        d = ImageDraw.Draw(img)
                        d.text((20, 20), f"UGV mock camera  frame {n}", fill=(79, 209, 197))
                        d.ellipse((300 + 120 * math.sin(n / 10), 150, 340 + 120 * math.sin(n / 10), 190),
                                  outline=(110, 231, 160))
                        out = io.BytesIO()
                        img.save(out, "JPEG")
                        buf.write(out.getvalue())
                        n += 1
                        time.sleep(0.1)
                threading.Thread(target=fake, daemon=True).start()
            except ImportError:
                pass                                     # handler answers 503 -> dashboard shows "unavailable"

    class CamHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if buf.frame is None:
                with buf.cond:
                    buf.cond.wait(timeout=1.5)
                if buf.frame is None:
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            try:
                while True:
                    with buf.cond:
                        buf.cond.wait(timeout=2)
                        frame = buf.frame
                    if frame is None:
                        continue
                    self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n"
                                     + f"Content-Length: {len(frame)}\r\n\r\n".encode()
                                     + frame + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    srv = ThreadedHTTP(("0.0.0.0", port), CamHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[camera] MJPEG stream on :{port}/")
    return srv, cam


# ================================================================= main
def main():
    global ROBOT
    ap = argparse.ArgumentParser(description="Logistics Mule UGV Pi server")
    ap.add_argument("--mock", action="store_true", help="fake hardware, runs on any computer")
    ap.add_argument("--no-camera", action="store_true", help="do not start the camera stream")
    ap.add_argument("--invert-left", action="store_true")
    ap.add_argument("--invert-right", action="store_true")
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    ap.add_argument("--api-port", type=int, default=API_PORT)
    ap.add_argument("--camera-port", type=int, default=CAMERA_PORT)
    a = ap.parse_args()

    ROBOT = Robot(a.mock, a.invert_left, a.invert_right, a.speed)
    cam_srv = cam = None
    if not a.no_camera:
        cam_srv, cam = start_camera(a.camera_port, a.mock)

    def cleanup(*_):
        ROBOT.shutdown()
        if cam:
            try:
                cam.stop_recording()
            except Exception:
                pass
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)
    atexit.register(lambda: ROBOT.running and ROBOT.shutdown())

    api = ThreadedHTTP(("0.0.0.0", a.api_port), ApiHandler)
    print(f"[api] http://<pi-ip>:{a.api_port}/api/telemetry   (mock={a.mock})")
    print("[imu] calibrating gyro for 2 s - keep the robot still")
    if ROBOT.faults:
        print("[warn] faults:", *ROBOT.faults, sep="\n   ")
    try:
        api.serve_forever()
    except KeyboardInterrupt:
        cleanup()


if __name__ == "__main__":
    main()
