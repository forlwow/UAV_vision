"""只在 127.0.0.1 的随机端口测试桌面会话，双目图为合成数据。"""
from http.client import HTTPConnection
import json
import threading
from types import SimpleNamespace
import unittest

if __package__:
    from tools.window_seed.desk import make_server
else:
    from desk import make_server


class Session:
    def __init__(self):
        self.identity = dict(task_id="inspection-1", attempt_id=2, seq=91, stage="SELECT")
        self.calls = []
        self.reject = False

    def snapshot(self):
        return dict(self.identity, actions=["select", "skip", "pause", "cancel"], candidates=[
            dict(idx=0, boundary="glass", polygon=[[2, 4], [9, 3], [9, 8], [2, 9]]),
            dict(idx=1, bbox=[30, 60, 50, 90]),
        ])

    def view(self):
        return self.snapshot(), b"frame91"

    def action(self, data):
        if self.reject:
            raise ValueError("确认时帧已过期")
        self.calls.append(data)
        return self.snapshot()


class ServerTests(unittest.TestCase):
    make_session = Session

    @classmethod
    def setUpClass(cls):
        cls.session = cls.make_session()
        cls.server = make_server(cls.session)
        cls.origin = "http://127.0.0.1:%d" % cls.server.server_port
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def request(self, method, path, data=None, **headers):
        conn = HTTPConnection(*self.server.server_address, timeout=3)
        try:
            conn.request(method, path, data, headers)
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def send(self, data, **headers):
        options = {"Content-Type": "application/json", "Origin": self.origin}
        options.update(headers)
        return self.request("POST", "/api/action", json.dumps(data), **options)[0]


class DeskTests(ServerTests):
    def setUp(self):
        self.session.calls.clear()
        self.session.reject = False
        self.select = dict(self.session.identity, action="select", idx=0)

    def test_view(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")
        code, page = self.request("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn("不发送飞控指令", page.decode())
        code, raw = self.request("GET", "/api/state")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw), dict(self.session.snapshot(), jpeg_b64="ZnJhbWU5MQ=="))
        self.assertEqual(self.request("GET", "/api/action")[0], 404)
        self.assertEqual(self.request("GET", "/api/state", Host="example.org")[0], 403)

    def test_selection(self):
        self.assertEqual(self.send(self.select), 200)
        self.assertEqual(self.session.calls, [self.select])
        self.session.reject = True
        self.assertEqual(self.send(self.select), 409)
        self.assertEqual(len(self.session.calls), 1)

    def test_manual_corners_only_for_box(self):
        box = dict(self.select, idx=1)
        marked = dict(box, boundary="glass", polygon=[[31, 64], [48, 62], [48, 80], [31, 85]])
        for invalid in (box, dict(marked, boundary="unknown"), dict(marked, polygon=[]),
                        dict(marked, polygon=[[30, None]] * 4), dict(marked, idx=0)):
            self.assertEqual(self.send(invalid), 409)
        self.assertEqual(self.send(marked), 200)
        self.assertEqual(self.session.calls, [marked])

    def test_stale_and_invalid(self):
        for changes in (dict(attempt_id=1), dict(seq=90), dict(seq=92), dict(seq=True),
                        dict(task_id="old"), dict(stage="VERIFY"), dict(idx=False),
                        dict(idx=99), dict(action="retry"), dict(velocity=1)):
            self.assertEqual(self.send(dict(self.select, **changes)), 409)
        self.assertEqual(self.session.calls, [])
        older = dict(self.session.identity, seq=90, action="pause")
        self.assertEqual(self.send(older), 200)
        self.assertEqual(self.send(dict(older, action="cancel")), 200)
        self.assertEqual(self.send(dict(older, stage="PATROL")), 409)
        self.assertEqual(self.send(dict(older, action="skip")), 409)

    def test_origin_and_body(self):
        self.assertEqual(self.send(self.select, Origin="https://example.org"), 403)
        self.assertEqual(self.send(self.select, **{"Sec-Fetch-Site": "cross-site"}), 403)
        self.assertEqual(self.request("POST", "/api/action", b"{}")[0], 403)
        self.assertEqual(self.send(self.select, **{"Content-Type": "text/plain"}), 415)
        for body in (b"[]a", b"a" * 2049):
            self.assertEqual(self.request("POST", "/api/action", body, Origin=self.origin,
                                          **{"Content-Type": "application/json"})[0], 400)
        self.assertEqual(self.session.calls, [])


class BoxWorker:
    """同步返回只有框的候选，模拟一次请求和一次复核。"""
    ready = True
    reply = None

    def start(self, task_id, attempt_id):
        self.calls = 0

    def cancel(self):
        self.reply = None

    def submit(self, meta, left):
        self.calls += 1
        self.reply = dict(meta=meta, candidates=[dict(idx=0, bbox=[420, 200, 541, 341])])
        return True

    def poll(self):
        reply, self.reply = self.reply, None
        return reply


class DeskHandoffTest(ServerTests):
    @classmethod
    def make_session(cls):
        import numpy as np
        if __package__:
            from tools.window_seed.pair import example
        else:
            from pair import example
        from vb09.perception.window.config import WindowConfig
        from vb09.perception.window.plan import WindowPlan
        from vb09.perception.window.session import WindowSession
        cls.left, cls.right, cam, _ = example()
        cls.pose = np.eye(4)
        rig = SimpleNamespace(size=cls.left.shape[1::-1], f=cam["fx"], cx=cam["cx"],
                              cy=cam["cy"], B=cam["baseline"], R1=np.eye(3))
        return WindowSession(rig, WindowConfig(), BoxWorker(), clock=lambda: 100.,
                             plan=WindowPlan(window_handoff="手动"))

    def test_box_to_local(self):
        def push(seq):
            self.session.push(self.left, self.right, seq, seq * .1, T_WC=self.pose)

        push(1)
        push(2)
        state = json.loads(self.request("GET", "/api/state")[1])
        self.assertEqual((state["stage"], state["seq"]), ("SELECT", 1))
        self.assertTrue(state["jpeg_b64"])
        select = {k: state[k] for k in ("task_id", "attempt_id", "stage", "seq")}
        select.update(action="select", idx=0)
        self.assertEqual(self.send(select), 409)
        select.update(boundary="glass", polygon=[[420, 200], [540, 200], [540, 340], [420, 340]])
        self.assertEqual(self.send(select), 200)
        self.assertEqual(self.send(select), 409)
        for seq in range(3, 12):
            push(seq)
        ready = json.loads(self.request("GET", "/api/state")[1])
        self.assertEqual((ready["stage"], ready["patrol"]), ("VERIFY", "WAIT"))
        confirm = {k: ready[k] for k in ("task_id", "attempt_id", "stage", "seq")}
        confirm.update(action="handoff", ready_key=ready["handoff"]["ready_key"])
        push(12)
        self.assertEqual(self.send(dict(confirm, ready_key="stale")), 409)
        self.assertEqual(self.send(confirm), 200)
        self.assertEqual(self.send(confirm), 409)
        self.assertFalse(self.session.committed)
        push(13)
        local = json.loads(self.request("GET", "/api/state")[1])
        self.assertEqual((local["stage"], local["patrol"]), ("LOCAL", "HANDOFF"))
        self.assertFalse(local["approach_allowed"])
        self.assertAlmostEqual(local["geometry"]["filtered_plane_distance_m"], 12., delta=.05)
        self.assertEqual(self.session.worker.calls, 2)


if __name__ == "__main__":
    unittest.main()
