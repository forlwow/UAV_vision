"""单机离线观察台。只调用会话的 view、snapshot 和 action，不依赖 ROS 或 OpenCV。"""
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _validate(data, state):
    """防止重放上一轮选窗。会话仍须在处理动作时持锁复核，避免时序竞争。"""
    if not isinstance(data, dict):
        raise ValueError("需要动作对象")
    action = data.get("action")
    if action not in ("select", "handoff", "skip", "pause", "resume", "retry", "cancel"):
        raise ValueError("未知动作")
    required = {"action", "task_id", "attempt_id", "stage", "seq"}
    if not required.issubset(data) or type(data["seq"]) is not int:
        raise ValueError("动作字段错误")
    for key in ("task_id", "attempt_id", "stage"):
        if type(data[key]) is not type(state[key]) or data[key] != state[key]:
            raise ValueError("任务或阶段已变，请重新核对")
    if (data["seq"] > state["seq"] or
            (action not in ("pause", "cancel", "handoff") and data["seq"] != state["seq"])):
        raise ValueError("画面已更新，请重新核对")
    if action not in state["actions"]:
        raise ValueError("当前阶段不允许此动作")
    if action == "handoff":
        required.add("ready_key")
        if not data.get("ready_key") or data["ready_key"] != state["handoff"]["ready_key"]:
            raise ValueError("交接条件已变化")
    if action == "select":
        required.add("idx")
        idx = data.get("idx")
        item = next((c for c in state["candidates"] if c["idx"] == idx), None)
        if type(idx) is not int or item is None:
            raise ValueError("请选中本帧的一扇窗")
        if not item.get("polygon"):
            required.update(("boundary", "polygon"))
            points = data.get("polygon")
            if not item.get("bbox") or data.get("boundary") not in ("glass", "frame_outer"):
                raise ValueError("仅有检测框，请标明实际边界")
            if (not isinstance(points, list) or len(points) != 4 or
                    any(not isinstance(p, list) or len(p) != 2 or
                        any(type(v) not in (int, float) or not 0 <= v < float("inf")
                            for v in p) for p in points)):
                raise ValueError("请沿同一扇窗的边缘标出四角")
    if set(data) != required:
        raise ValueError("动作字段错误")


def make_server(session, port=0):
    """返回未启动的本地服务。调用者负责 serve_forever、shutdown 和 server_close。"""
    page = Path(__file__).with_name("desk.html").read_bytes()

    class Desk(BaseHTTPRequestHandler):
        timeout = 3

        def log_message(self, *args):
            pass  # 不在任务日志里逐帧记录轮询

        def _send(self, status, payload):
            is_html = isinstance(payload, bytes)
            body = payload if is_html else json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", ("text/html" if is_html else "application/json") + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                             "connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _local(self, posting=False):
            host = "127.0.0.1:%d" % self.server.server_port
            origins = self.headers.get_all("Origin", [])
            if (self.headers.get_all("Host") != [host] or
                    ((posting or origins) and origins != ["http://" + host]) or
                    self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none")):
                self._send(403, {"error": "只接受本机同源请求"})
                return False
            return True

        def do_GET(self):
            if not self._local():
                return
            if self.path == "/":
                self._send(200, page)
            elif self.path == "/api/state":
                # 必须在同一次读取中取到状态和匹配的图像。
                state, jpeg = session.view()
                self._send(200, dict(state, jpeg_b64=base64.b64encode(jpeg or b"").decode("ascii")))
            else:
                self._send(404, {"error": "无此页面"})

        def do_POST(self):
            if not self._local(posting=True):
                return
            if self.path != "/api/action":
                return self._send(404, {"error": "无此操作"})
            if self.headers.get_content_type() != "application/json":
                return self._send(415, {"error": "需要 JSON"})
            try:
                lengths = self.headers.get_all("Content-Length", [])
                if len(lengths) != 1 or "Transfer-Encoding" in self.headers:
                    raise ValueError()
                size = int(lengths[0])
                if not 0 < size <= 2048:
                    raise ValueError()
                data = json.loads(self.rfile.read(size).decode("utf-8"))
            except (ValueError, RecursionError, OSError):
                return self._send(400, {"error": "动作请求格式错误"})
            try:
                _validate(data, session.snapshot())
                result = session.action(data)
            except ValueError as exc:
                return self._send(409, {"error": str(exc)})
            self._send(200, result)

    return ThreadingHTTPServer(("127.0.0.1", port), Desk)
