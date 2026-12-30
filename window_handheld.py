"""手持窗户诊断。机载只采集，笔记本本地试算，和飞行图传互斥。"""
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import socket
from statistics import median
import threading
import time
from uuid import uuid4

import cv2
import numpy as np

from vb09.perception.window.plan import WindowPlan
from window_live import ADDRESS, CFG, ROOT, InspectionWorker, StereoRig, WindowTrial, fingerprint, receive, sample, send

# 手持试算单独扩展到观测计划的上限，飞行桥仍用原来的 7–10 m。
FAR_HITS = 2
PREVIEW_CFG = replace(CFG, handoff_max_m=WindowPlan().window_handoff_max)
FULL_CFG = replace(PREVIEW_CFG, min_box_px=12.)
TITLE = "Window inspection - HANDHELD / NO CONTROL"


def version():
    digest = hashlib.sha256(fingerprint().encode())
    for name in ("window_handheld.py", "tools/window_handheld_ui.py", "tools/window_far.py"):
        digest.update((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def handshake(sock):
    sock.settimeout(5.)
    tag = version()
    send(sock, dict(kind="handheld", version=tag))
    if receive(sock, "handheld")[0].get("version") != tag:
        raise ValueError("手持模式双端版本或标定不一致")


def send_pair(sock, seq, sensors, left, right):
    ok, jpg = cv2.imencode(".jpg", np.hstack((left, right)), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("双目编码失败")
    send(sock, dict(kind="frame", seq=seq, sensors=sensors), jpg.tobytes())


def capture(cam, poses, rig, transform, ros):
    """只取有同一曝光时刻位姿的前视双目帧。"""
    deadline = time.monotonic() + 5
    while not ros.is_shutdown() and time.monotonic() < deadline:
        if not cam.event.wait(.2):
            continue
        cam.event.clear()
        item = cam.take()
        if item is None:
            continue
        raw, image, stamp = item
        t = stamp.to_sec()
        if cam.actual_wh != (3840, 1080) or not 0 <= ros.Time.now().to_sec() - t <= .2:
            continue
        end = time.monotonic() + .09
        pose, _ = poses.at(t)
        while pose is None and time.monotonic() < end:
            time.sleep(.005)
            pose, _ = poses.at(t)
        if pose is None:
            continue
        if image is None:
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (1080, 3840, 3):
            raise ValueError("前视双目尺寸异常")
        return t, pose @ transform, rig.rectify(*rig.split(image))
    raise TimeoutError("未取得同步双目和 MAVROS 位姿")


def air(rig):
    from vision_bridge import NewCam, PoseBuffer, make_T_BC, rospy, PoseStamped
    from run_vision import CAM

    # 先独占原图传端口，避免与飞行桥同时打开相机。不启动/关闭任何已有服务。
    with socket.create_server(ADDRESS) as server:
        rospy.init_node("window_handheld", anonymous=True)
        if rospy.get_param("/use_sim_time", False):
            raise ValueError("手持模式不能使用仿真时钟")
        poses = PoseBuffer(max_extrap=0.)
        rospy.Subscriber("/mavros/local_position/pose", PoseStamped, poses.add, queue_size=10)
        transform = make_T_BC(CAM["cam_pitch_deg"], CAM["cam_roll_deg"], CAM["cam_yaw_deg"],
                              [CAM[k] for k in ("cam_x", "cam_y", "cam_z")])
        cam = NewCam("", 3840, 1080, 15, 6)
        threading.Thread(target=cam.run, daemon=True).start()
        server.settimeout(.5)
        print("仅手持，等候笔记本连接", ADDRESS, flush=True)
        while not rospy.is_shutdown():
            try:
                sock, _ = server.accept()
            except socket.timeout:
                continue
            with sock:
                try:
                    handshake(sock)
                    previous, seq = None, 0
                    while not rospy.is_shutdown():
                        t, pose, images = capture(cam, poses, rig, transform, rospy)
                        if previous and t - previous["t"] > .5:
                            previous = None
                        sensors = sample(pose, rig.R1, t, previous)
                        send_pair(sock, seq, sensors, *images)
                        previous, seq = sensors, seq + 1
                        time.sleep(.10)  # 限制双目带宽，相机线程继续取最新曝光
                except (EOFError, OSError, ValueError) as exc:
                    rospy.logwarn("手持连接结束 %s" % exc)


class Latest:
    """持续排空 TCP，慢推理只跳帧，不回放积压画面。"""
    def __init__(self, sock):
        self.ready = threading.Condition()
        self.latest = self.error = None
        self.thread = threading.Thread(target=self._read, args=(sock,), daemon=True)
        self.thread.start()

    def _read(self, sock):
        try:
            while True:
                meta, image = receive(sock, "frame")
                with self.ready:
                    self.latest = (meta, image)
                    self.ready.notify()
        except (EOFError, OSError, ValueError) as exc:
            with self.ready:
                self.error = exc
                self.ready.notify()

    def take(self):
        with self.ready:
            if not self.ready.wait_for(lambda: self.error or self.latest, 5):
                raise TimeoutError("双目图传中断")
            if self.error:
                raise self.error
            frame, self.latest = self.latest, None
            return frame


def decode_pair(image):
    pair = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    if pair is None or pair.shape != (540, 1920, 3):
        raise ValueError("手持双目尺寸错误")
    return pair[:, :960].copy(), pair[:, 960:].copy()


class Preview:
    """本地选择与抵近试算。没有 socket 或 ROS 句柄。"""
    def __init__(self, rig, worker, folder, long_range=None):
        self.long_range = long_range
        self.request = False
        self.camera = (*rig.size, rig.f, rig.cx, rig.cy, rig.B)
        self.worker, self.folder = worker, folder
        self.trial = self.state = None
        self.far_hits = 0

    def reset(self):
        self.request = False
        if self.long_range:
            self.long_range.reset()
        if self.trial:
            self.trial.log.close()
        self.trial = self.state = None
        self.far_hits = 0

    def click(self, x, y, seq):
        if self.long_range:
            selected = self.long_range.select(self.trial, self.state, x, y, seq)
            if self.trial:
                self.trial.log.event(seq, self.trial.t, "long_select", xy=[x, y], accepted=selected)
            return selected
        return bool(self.trial and self.trial.click(x, y, seq))

    def _handoff(self, state):
        """沿用 E 版的当前测距和中值检查，远端要求两次同窗观测连续有效。"""
        ranges = self.trial.mission.ranges
        d = state["plane_m"]
        far = d is not None and d > CFG.handoff_max_m
        ready = state["stage"] == "READY"
        valid = (state["stage"] in ("OBSERVE", "READY") and state["via"] == "yolo"
                 and not state["evidence"]["preview_partial"] and not state.get("weak_ambiguity")
                 and state["evidence"]["source_geometry"] in ("range", "fit", "coarse_only", "precise")
                 and ranges and ranges[-1][0] == state["t"] and d is not None)
        near_ready = False
        if valid:
            current = ranges[-1][1]
            mid = median(v for _, v in ranges)
            near_ready = ready and max(current, mid, d) <= CFG.handoff_max_m
            valid = (far and d <= PREVIEW_CFG.handoff_max_m
                     and CFG.handoff_max_m < current <= PREVIEW_CFG.handoff_max_m
                     and abs(current - mid) <= max(.5, .1 * mid))
        self.far_hits = min(self.far_hits + 1, FAR_HITS) if valid else 0
        state.update(far=far, far_hits=self.far_hits, far_required=FAR_HITS,
                     far_max=PREVIEW_CFG.handoff_max_m, near_max=CFG.handoff_max_m,
                     simulate=near_ready or (ready and self.far_hits == FAR_HITS))
        if self.far_hits or ready:
            self.trial.log.event(state["seq"], state["t"], "handheld_review",
                                 far_hits=self.far_hits, simulate=state["simulate"], plane_m=d)

    def step(self, left, right, sensors, seq):
        t = sensors["t"]
        if self.state and (seq <= self.state["seq"] or t <= self.state["t"]):
            raise ValueError("曝光顺序异常")
        dt = t - self.state["t"] if self.state else sensors["dt"]
        gap = dt > .5
        if gap:
            self.reset()
        elif self.state:
            # 跳帧后，试算时间步以两次实际处理的曝光为准。
            sensors = dict(sensors, dt=dt)
        if self.trial is None:
            cfg = FULL_CFG if self.long_range else PREVIEW_CFG
            self.trial = WindowTrial(self.camera, self.worker, cfg, self.folder / uuid4().hex, dry_run=True)
        # 仅在本地模拟确认。仍需等待确认后的新曝光通过原有复核。
        keys = "k" if self.state and self.state["simulate"] else ""
        state = self.trial.step(left, right, sensors, seq, keys=keys)
        state.pop("command", None)
        self._handoff(state)
        if self.long_range:
            self.long_range.update(self.trial, state, self.request)
            self.request = False
        state["gap"] = gap
        self.state = state
        return state


def show(frames, preview):
    from tools.window_handheld_ui import render, point
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE | getattr(cv2, "WINDOW_GUI_NORMAL", 0))
    clicks = []

    def mouse(event, x, y, flags, seq):
        xy = point(x, y)
        if event == cv2.EVENT_LBUTTONDOWN and xy is not None:
            clicks.append((*xy, seq))

    while True:
        meta, image = frames.take()
        left, right = decode_pair(image)
        state = preview.step(left, right, meta["sensors"], meta["seq"])
        # 清掉推理期间在旧图上的点击，不将旧坐标应用于下一帧。
        queued = cv2.waitKey(1) & 255
        clicks.clear()
        cv2.setMouseCallback(TITLE, mouse, state["seq"])
        cv2.imshow(TITLE, render(left, right, state))
        selecting = state["stage"] == "SELECT" and state.get("long", {}).get("status", "select") in ("select", "pane")
        key = cv2.waitKey(125 if selecting else 8) & 255
        if 27 in (key, queued) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            return
        if any(k in (ord('c'), ord('C')) for k in (key, queued)):
            preview.reset()
        elif any(k in (ord('t'), ord('T')) for k in (key, queued)):
            preview.request = True
        elif clicks and selecting:
            preview.click(*clicks[-1])


def ground(rig, plugin, long_range=None):
    folder = Path.home() / "uav_logs" / "window_handheld"
    with InspectionWorker(plugin, FULL_CFG if long_range else PREVIEW_CFG, timeout_s=15.) as worker, \
            socket.create_connection(ADDRESS, timeout=5.) as sock:
        handshake(sock)
        sock.shutdown(socket.SHUT_WR)  # 握手后物理关闭发送方向，点击和试算结果都留在本机
        preview = Preview(rig, worker, folder, long_range)
        try:
            show(Latest(sock), preview)
        finally:
            preview.reset()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=["air", "ground"])
    parser.add_argument("--plugin", type=Path)
    parser.add_argument("--full", action="store_true", help="笔记本启用巡检组远距跟踪和近距交接")
    parser.add_argument("--window-width", type=float, help="单个检测框对应的实体窗宽，单位 m，默认 1.5")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rig = StereoRig.from_file(str(ROOT / "stereo_calib.yaml"), (1920, 1080), .5)
    print("手持双目测试，零飞控指令", version()[:16], rig.size, flush=True)
    if args.side == "ground" and (not args.plugin or not args.plugin.is_file()):
        parser.error("ground 需要 --plugin 指定本地巡检插件")
    if args.full and args.side != "ground" or args.window_width is not None and not args.full:
        parser.error("--full 仅用于 ground，--window-width 仅用于 --full")
    long_range = None
    if args.full:
        from tools.window_far import LongRange, load_tracker
        width = 1.5 if args.window_width is None else args.window_width
        long_range = LongRange(load_tracker(), width, rig.f)
        print("远距单窗跟踪，标称窗宽 %g m，50 m 预计宽 %.1f px，视差 %.2f px" %
              (width, rig.f * width / 50., rig.f * rig.B / 50.))
    if args.dry_run:
        return
    if args.side == "air":
        air(rig)
    else:
        ground(rig, args.plugin, long_range)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (EOFError, OSError, ValueError) as exc:
        raise SystemExit("手持图传异常，检查双端模式、SSH 转发和 5568 占用。%s" % exc)
