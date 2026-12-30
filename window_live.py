"""实时窗户链路。飞机持有双目、位姿、关联与引导。地面只交换左图、检测及点击。"""
import argparse
import json
import math
import os
from pathlib import Path
import socket
import struct
import threading
import time
from uuid import uuid4

os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "2")
import cv2
import numpy as np

from tools.window_seed.fpv import WindowTrial
from tools.window_seed.inspection_worker import InspectionWorker, _raw_boxes
from tools.window_seed.trial_log import encode
from vb09.flight.window_link import AGE, SPEED, YAW, fingerprint, number
from vb09.perception.stereo_rig import StereoRig
from vb09.perception.window.guidance_link import LIVE_OBSERVATION
from vb09.perception.window.settings import WindowSettings

ROOT = Path(__file__).resolve().parent
ADDRESS = ("127.0.0.1", 5568)
CFG = WindowSettings(max_speed_mps=SPEED, max_yaw_dps=YAW, hover_prediction_s=0.)
BASIS = np.array([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
LIMIT = 2 * 1024 * 1024


def send(sock, data, image=b""):
    header = encode(data).encode()
    if max(len(header), len(image)) > LIMIT:
        raise ValueError("超长数据")
    sock.sendall(struct.pack("!II", len(header), len(image)) + header + image)


def read(sock, n):
    buf = bytearray()
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            raise EOFError("窗户通道关闭")
        buf.extend(part)
    return buf


def receive(sock, kind):
    size, n = struct.unpack("!II", read(sock, 8))
    if not 0 < size <= LIMIT or n > LIMIT or bool(n) != (kind == "frame"):
        raise ValueError("报文长度错误")
    data = json.loads(read(sock, size))
    if not isinstance(data, dict) or data.get("kind") != kind:
        raise ValueError("报文类型错误")
    return data, read(sock, n)


def handshake(sock):
    sock.settimeout(5.)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    version = fingerprint()
    send(sock, dict(kind="hello", version=version))
    if receive(sock, "hello")[0].get("version") != version:
        raise ValueError("双端代码或标定不一致")
    return version


class RemoteDetector:
    remote = True

    def __init__(self, sock):
        self.sock = sock
        self.sent = None

    def reset(self, task_id, attempt_id):
        self.key = [task_id, attempt_id]

    def detect(self, left, meta):
        ok, data = cv2.imencode(".jpg", left, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError("JPEG 编码失败")
        self.sent = meta["seq"]
        send(self.sock, dict(kind="frame", meta=meta), data.tobytes())
        result, _ = receive(self.sock, "detection")
        if (result["seq"] != self.sent or result["key"] != self.key
                or not isinstance(result["items"], list) or len(result["items"]) > 32):
            raise ValueError("检测回包不匹配")
        boxes, scores = _raw_boxes((result["boxes"], result["scores"]), meta["size"])
        return dict(boxes=boxes, scores=scores, items=result["items"],
                    hint_candidates=result.get("hint_candidates", []), inference_ms=result.get("inference_ms"))

    def display(self, state, active):
        if self.sent != state["seq"]:
            raise RuntimeError("缺少有效双目或检测，终止本次会话")
        send(self.sock, dict(kind="display", state=dict(state, live=True, active=active)))
        ack, _ = receive(self.sock, "ack")
        if ack["seq"] != self.sent:
            raise ValueError("过期点击")
        return ack


def ground_frame(sock, worker, key, display):
    packet, image = receive(sock, "frame")
    meta = packet["meta"]
    left = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    if left is None or left.shape != (540, 960, 3) or meta["size"] != [960, 540]:
        raise ValueError("校正左图尺寸错误")
    new = [meta["task_id"], meta["attempt_id"]]
    if key != new:
        worker.reset(*new)
    result = worker.detect(left, meta)
    send(sock, dict(result, kind="detection", key=new, seq=meta["seq"]))
    state = receive(sock, "display")[0]["state"]
    if state["seq"] != meta["seq"]:
        raise ValueError("过期画面")
    click, cancel = display(left, state)
    send(sock, dict(kind="ack", seq=state["seq"], click=click, cancel=cancel))
    return new


class Display:
    name = "Window inspection - LIVE"

    def __init__(self):
        self.click = None
        cv2.namedWindow(self.name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.name, self.mouse)

    def mouse(self, event, x, y, flags, param):
        from tools.window_seed.fpv_ui import _TOP
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < 960 and _TOP <= y < _TOP + 540:
            self.click = [x, y - _TOP]

    def __call__(self, left, state):
        from tools.window_seed.fpv_ui import render
        queued = cv2.waitKey(1) & 255
        self.click = None  # 不把上一帧排队的点击带到当前格
        cv2.imshow(self.name, render(left, state))
        key = cv2.waitKey(90 if state["stage"] == "SELECT" else 2) & 255
        if 27 in (key, queued) or cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) < 1:
            raise KeyboardInterrupt
        return self.click, any(chr(k).lower() in "m wasdrfqe" for k in (key, queued))


def sample(T_WC, R1, t, previous):
    p = BASIS @ T_WC[:3, 3]
    rot = BASIS @ T_WC[:3, :3] @ R1.T
    dt = t - previous["t"] if previous else .2
    if not 0. < dt <= .5 or not np.isfinite(T_WC).all():
        raise ValueError("帧中断或位姿无效")
    v = (p - previous["p"]) / dt if previous else np.zeros(3)
    return dict(t=t, dt=dt, p=p.tolist(), R=rot.tolist(), v=v.tolist(),
                yaw=math.degrees(math.atan2(rot[0, 2], rot[2, 2])), pose_ok=True)


class Session:
    def __init__(self, sock, version, rig, folder):
        self.bridge = uuid4().hex
        self.version, self.folder = version, folder
        self.camera = (*rig.size, rig.f, rig.cx, rig.cy, rig.B)
        self.remote = RemoteDetector(sock)
        self.trial = self.control = self.epoch = None
        self.grant = ""
        self.retired = set()

    def on_control(self, msg):
        try:
            row = json.loads(msg.data)
            if (isinstance(row, dict) and row.get("bridge") == self.bridge and row.get("version") == self.version
                    and all(isinstance(row.get(k), str) and len(row[k]) in (0, 32) for k in ("epoch", "grant"))
                    and number(row.get("t")) and number(row.get("granted_at"))
                    and (not self.control or row["t"] > self.control["t"])):
                self.control = row
        except (ValueError, TypeError, OverflowError):
            return

    def close(self):
        if self.trial:
            self.trial.log.close()
            self.trial = None

    def interrupt(self):
        """预热慢帧可以重建观测；活动会话断帧后必须由人重新按 T。"""
        if self.epoch:
            self.retired.add(self.epoch)
        self.close()
        self.epoch = None
        self.grant = ""

    def process(self, left, right, sensors, seq, clock):
        t = sensors["t"]
        control = self.control
        if not control or not 0 <= clock() - control["t"] < .35:
            control = {}
        epoch = control.get("epoch", "")
        if epoch in self.retired:
            epoch = ""
        if self.epoch != epoch:
            if self.epoch:
                self.retired.add(self.epoch)
            self.close()
            self.epoch, self.grant = epoch, ""
            self.trial = WindowTrial(self.camera, self.remote, CFG, self.folder / uuid4().hex,
                                     dry_run=LIVE_OBSERVATION)
        trial = self.trial
        keys = ""
        if epoch and control.get("grant") and not self.grant and t > control["granted_at"]:
            if t - control["granted_at"] <= AGE and trial.mission.stage == "READY":
                self.grant = control["grant"]
                keys = "k"
            else:
                self.retired.add(epoch)
        state = trial.step(left, right, sensors, seq, keys=keys)
        ack = self.remote.display(state, bool(epoch))
        if ack["cancel"] or state["stage"] in ("HOLD", "MANUAL"):
            if epoch:
                self.retired.add(epoch)
            if ack["cancel"]:
                state["stage"], state["reason"] = "HOLD", "display_cancel"
        elif (epoch and state["stage"] == "SELECT" and ack["click"] and clock() - t <= AGE):
            x, y = ack["click"]
            if type(x) is int and type(y) is int and 0 <= x < 960 and 0 <= y < 540:
                trial.click(x, y, seq)
        cmd = state["command"]
        move = bool(epoch and self.grant and state["stage"] in ("APPROACH", "DOCKED")
                    and number(state["plane_m"]) and state["plane_m"] > CFG.safety_min_m
                    and state["source_seq"] == seq and 0 <= clock() - t <= AGE)
        return dict(version=self.version, live=True, sim=False, bridge=self.bridge, epoch=epoch, grant=self.grant,
                    seq=seq, t=t, lock_valid=state["lock_valid"], stage=state["stage"], reason=state["reason"], plane_m=state["plane_m"],
                    v=cmd["v"] if move else [0., 0., 0.], yaw_rate=cmd["yaw_rate"] if move else 0.)


def air(rig, folder):
    from vision_bridge import NewCam, PoseBuffer, make_T_BC, rospy, PoseStamped, String
    from run_vision import CAM
    rospy.init_node("window_bridge")
    if rospy.get_param("/use_sim_time", False):
        raise ValueError("禁止仿真时钟")
    poses = PoseBuffer(max_extrap=0.)
    rospy.Subscriber("/mavros/local_position/pose", PoseStamped, poses.add, queue_size=10)
    pub = rospy.Publisher("/window/status", String, queue_size=1)
    T_BC = make_T_BC(CAM["cam_pitch_deg"], CAM["cam_roll_deg"], CAM["cam_yaw_deg"],
                     [CAM[k] for k in ("cam_x", "cam_y", "cam_z")])
    cam = NewCam("", 3840, 1080, 15, 6)
    threading.Thread(target=cam.run, daemon=True).start()

    def clock():
        return rospy.Time.now().to_sec()

    with socket.create_server(ADDRESS) as server:
        server.settimeout(.5)
        print("等待 SSH 转发的地面检测窗口", ADDRESS, flush=True)
        while not rospy.is_shutdown():
            try:
                sock, _ = server.accept()
            except socket.timeout:
                continue
            with sock:
                try:
                    # 每次连接使用新桥 ID。已有任务不会接受重连后的指令。
                    session = Session(sock, handshake(sock), rig, folder)
                    control = rospy.Subscriber("/window/control", String, session.on_control, queue_size=1)
                    _serve(session, cam, poses, T_BC, rig, clock, pub, control, rospy)
                except (EOFError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                    rospy.logwarn("检测连接结束，原授权作废，需重开任务 " + str(exc))


def _serve(session, cam, poses, T_BC, rig, clock, pub, control, rospy):
    deadline = time.monotonic() + 5.
    previous, seq = None, 0
    try:
        while not rospy.is_shutdown():
            if time.monotonic() > deadline:
                raise TimeoutError("超过 5 秒没有同步双目和位姿")
            if not cam.event.wait(.2):
                continue
            cam.event.clear()
            item = cam.take()
            if item is None:
                continue
            raw, bgr, stamp = item
            t = stamp.to_sec()
            if cam.actual_wh != (3840, 1080) or not 0. <= clock() - t <= .2:
                continue
            end = time.monotonic() + .09
            pose, _ = poses.at(t)
            while pose is None and time.monotonic() < end:
                time.sleep(.005)
                pose, _ = poses.at(t)
            if pose is None:
                continue
            if bgr is None:
                bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape != (1080, 3840, 3):
                raise ValueError("机载双目尺寸不匹配")
            left, right = rig.rectify(*rig.split(bgr))
            if previous and t - previous["t"] > .5:
                session.interrupt()
                previous = None
            sensors = sample(pose @ T_BC, rig.R1, t, previous)
            row = session.process(left, right, sensors, seq, clock)
            pub.publish(encode(row))
            deadline = time.monotonic() + 5.
            previous, seq = sensors, seq + 1
    finally:
        control.unregister()
        session.close()


def ground(plugin):
    plugin = Path(plugin).expanduser().resolve(strict=True)
    if not plugin.is_file():
        raise ValueError("请提供可信的巡检组 inspection.py")
    print("窗户链路", fingerprint()[:16], flush=True)
    with InspectionWorker(plugin, CFG) as worker:
        display = Display()
        with socket.create_connection(ADDRESS, timeout=5.) as sock:
            handshake(sock)
            key = None
            while True:
                key = ground_frame(sock, worker, key, display)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=("ground", "air"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--live", action="store_true")
    parser.add_argument("--plugin", type=Path)
    parser.add_argument("--check-plugin", action="store_true",
                        help="仅 ground --dry-run。执行可信本地插件，预热并检测一张空白图，不连接飞机")
    args = parser.parse_args()
    if args.check_plugin and (not args.dry_run or args.side != "ground"):
        parser.error("--check-plugin 仅用于 ground --dry-run")
    rig = StereoRig.from_file(str(ROOT / "stereo_calib.yaml"), (1920, 1080), .5)
    print("窗户链路", fingerprint()[:16], rig.size, "基线", rig.B, flush=True)
    if args.side == "ground" and (not args.plugin or not args.plugin.is_file()):
        parser.error("ground 需要 --plugin 指定巡检组 inspection.py")
    if args.dry_run:
        if args.check_plugin:
            with InspectionWorker(args.plugin, CFG) as worker:
                worker.detect(np.zeros((540, 960, 3), np.uint8), dict(
                    v=1, task_id="offline-check", attempt_id=1, calib_id="offline",
                    seq=1, t_cap=1., size=[960, 540], view="left_rect", four_corners=True,
                    waypoint_id="offline", sector_index=0))
            print("巡检插件已完成预热和单帧推理。未检查显示器、通信或检测精度。")
        return
    if args.side == "air":
        air(rig, Path.home() / "uav_logs" / "window")
    else:
        ground(args.plugin)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
