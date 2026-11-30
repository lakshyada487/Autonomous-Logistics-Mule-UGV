"""Tiny stdlib HTTP server shared by the Pi and the Webots controller.

Endpoints (port 5000 by default, CORS open so the dashboard can be opened from
anywhere):
    GET  /            MJPEG live video (same URL your dashboard already uses)
    GET  /stream      alias of /
    GET  /snapshot.jpg  latest frame
    GET  /telemetry   latest telemetry JSON
    POST /command     {"cmd": "START|STOP|FOLLOW|FORWARD|BACKWARD|LEFT|RIGHT|HALT"}

stdlib only, so it runs inside Webots' Python without extra installs.
"""
import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class SharedState:
    def __init__(self):
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self.telemetry = {}
        self._cmds = deque(maxlen=64)

    # --- producer side (main loop) ---
    def set_frame(self, jpeg_bytes):
        with self._cond:
            self._jpeg = jpeg_bytes
            self._seq += 1
            self._cond.notify_all()

    def set_telemetry(self, d):
        self.telemetry = d

    def pop_commands(self):
        out = []
        while self._cmds:
            out.append(self._cmds.popleft())
        return out

    # --- consumer side (HTTP threads) ---
    def wait_frame(self, last_seq, timeout=2.0):
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return self._seq, self._jpeg

    def push_command(self, cmd):
        self._cmds.append(cmd)


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):   # keep the console quiet
            pass

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _send(self, code, body, ctype):
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/stream"):
                return self._mjpeg()
            if path == "/telemetry":
                return self._send(200, json.dumps(state.telemetry).encode(), "application/json")
            if path == "/snapshot.jpg":
                _, jpg = state.wait_frame(-1, 0.1)
                if jpg is None:
                    return self._send(503, b"no frame yet", "text/plain")
                return self._send(200, jpg, "image/jpeg")
            if path == "/health":
                return self._send(200, b"ok", "text/plain")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path.split("?")[0] != "/command":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                cmd = str(json.loads(self.rfile.read(n) or b"{}").get("cmd", "")).upper()
            except Exception:
                return self._send(400, b'{"ok":false}', "application/json")
            if cmd not in {"START", "STOP", "FOLLOW", "FORWARD", "BACKWARD", "LEFT", "RIGHT", "HALT"}:
                return self._send(400, b'{"ok":false,"error":"unknown cmd"}', "application/json")
            state.push_command(cmd)
            self._send(200, b'{"ok":true}', "application/json")

        def _mjpeg(self):
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = -1
            try:
                while True:
                    seq, jpg = state.wait_frame(seq)
                    if jpg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    return Handler


def start_server(state, host="0.0.0.0", port=5000):
    srv = ThreadingHTTPServer((host, port), make_handler(state))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
