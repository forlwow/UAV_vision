"""同机巡检阶段演练。仅使用内置图或用户录制的双目，绝不连接飞控。"""
import argparse
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "vb09").is_dir() else HERE.parents[1]))
if __package__:
    from .desk import make_server
    from .stage import StageWorker
else:
    from desk import make_server
    from stage import StageWorker
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.plan import WindowPlan
from vb09.perception.window.pose import ExposurePoses
from vb09.perception.window.session import WindowSession


def example_rig():
    return SimpleNamespace(size=(960, 540), f=800., cx=480., cy=270., B=.06, R1=np.eye(3))


def example_pair(z, *, camera_x=0., half=.6, offset=.9):
    """两扇独立合成窗，场景固定于世界 Z=12。T_WC 仅给几何侧。"""
    rig = example_rig()
    images = []
    for shift in (0., rig.B):
        img = np.full((540, 960, 3), 32, np.uint8)
        for x in (-offset, offset):
            q = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
            uv = (q + [x - camera_x - shift, 0.]) * (rig.f / z) + [rig.cx, rig.cy]
            cv2.fillConvexPoly(img, np.rint(uv * 16).astype(np.int32), (255, 255, 255),
                               lineType=cv2.LINE_AA, shift=4)
        images.append(img)
    pose = np.eye(4)
    pose[0, 3] = camera_x
    pose[2, 3] = 12. - z
    return images[0], images[1], pose


def _manifest(path, cfg=None):
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    c, frames = data["camera"], data["frames"]
    w, h = c["size"]
    f, fy, cx, cy, B = (float(c[k]) for k in ("fx", "fy", "cx", "cy", "baseline"))
    R = np.asarray(c.get("R1", np.eye(3)), float)
    if (type(w) is not int or type(h) is not int or min(w, h) < 16 or not frames
            or not np.isfinite([f, fy, cx, cy, B]).all() or f <= 0 or not 0 < B <= 1
            or abs(f - fy) > 1e-6 or float(c.get("doffs", 0)) != 0
            or R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3)) or np.linalg.det(R) < 0):
        raise ValueError("需要水平校正双目、相同主点、fx=fy、米制基线和有效 R1")
    rig = SimpleNamespace(size=(w, h), f=f, cx=cx, cy=cy, B=B, R1=R)
    if "pose_samples" in data:
        if cfg is None:
            raise ValueError("机体位姿时间序列只用于 --localize-only")
        if any("T_WC" in row for row in frames):
            raise ValueError("请只提供 pose_samples 或逐帧 T_WC 中的一种")
        rig.poses = ExposurePoses(data["pose_samples"], c.get("T_BC"), cfg)
    elif any(set(row).intersection(("t_right", "t_process", "calib_id")) for row in frames):
        raise ValueError("逐帧曝光诊断须提供 pose_samples 和 T_BC")
    return rig, frames


def _replay(session, manifest, frames, clock):
    """回放按录制顺序读取。冻结人工选择时等待，不能把重复显示帧计入几何。"""
    for i, row in enumerate(frames):
        state = session.snapshot()
        while state["stage"] in ("SELECT", "PAUSED", "HOLD") or "handoff" in state["actions"]:
            time.sleep(.05)
            state = session.snapshot()
        if session.snapshot()["stage"] in ("FAULT", "DONE"):
            break
        clock[0] = row["t_cap"]
        left, right = [cv2.imread(str(manifest.parent / row[k])) for k in ("left", "right")]
        if left is None or right is None:
            raise ValueError("无法读取第 %d 对图" % (i + 1))
        pose = np.asarray(row["T_WC"], float) if row.get("T_WC") is not None else None
        point = (row.get("waypoint_id", "回放"), row.get("sector_index", 0))
        exposure = {key: row[key] for key in ("t_right", "t_process", "calib_id") if key in row}
        session.push(left, right, row.get("seq", i), row["t_cap"], checkpoint=point, T_WC=pose,
                     exposure=exposure or None)
        while session.poll_recording():
            time.sleep(.01)
        yield session.snapshot()


def _demo(session, clock=None):
    # 只在接管成功后推进合成图的视差。没有运动控制接口。
    p = session.plan
    low, high = p.window_handoff_min, p.window_handoff_max
    depth = 12. if low < 12. < high else (low + high) / 2
    if session.localize_only:
        depth = 4.5
    # 近距离演示换用较小的合成窗，整段保持同一尺寸。1 m 边界给估计误差留余量。
    offset = min(.9, .28 * depth)
    half = min(.6, .25 * p.dock_dist, .8 * offset)
    stop = max(1.04, p.dock_dist)
    sector, camera_x, seq = 0, 0., 0
    while True:
        state = session.snapshot()
        if state["patrol"] == "RESUME":
            sector += 1
        if session.localize_only and state["track_key"]:
            # 只改变合成相机横向位置。固定垂距，检验联合估计与静止后复核。
            camera_x = min(.35, camera_x + .035)
        if state["patrol"] == "HANDOFF":
            target_x = offset if state["geometry"]["filtered_center_world_m"][0] > 0 else -offset
            step = min(.01 * depth, .25 * half)
            camera_x += np.clip(target_x - camera_x, -step, step)
            depth = max(stop, depth - min(.10, .04 * depth))
        left, right, pose = example_pair(depth, camera_x=camera_x, half=half, offset=offset)
        seq += 1
        if clock is not None:
            clock[0] = seq * .1
        session.push(left, right, seq, 100. + seq * .1, checkpoint=("P1", sector), T_WC=pose)
        if clock is not None:
            while session.poll_recording():
                time.sleep(.01)
        yield session.snapshot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--port", type=int, default=0, help="本机观察台端口，默认自动选择")
    parser.add_argument("--window-stage", help="巡检组本地插件文件或模块名")
    parser.add_argument("--window-corners", action="store_true", help="交接前后均使用巡检组逐帧提供的四角")
    parser.add_argument("--window-plan", type=Path, help="可选的观测交接计划 JSON")
    parser.add_argument("--manifest", type=Path, help="含标定、同步位姿和图像路径的 JSON")
    parser.add_argument("--auto-demo", action="store_true", help="仅在内置合成图上自动点选第二扇窗并退出")
    parser.add_argument("--localize-only", action="store_true",
                        help="使用逐帧四角定位单窗，不进入交接或停靠")
    parser.add_argument("--window-params", type=Path, help="纯定位参数 JSON，未指定的字段沿用默认值")
    parser.add_argument("--results", type=Path, help="逐帧保存 JSONL，不覆盖已有文件")
    args = parser.parse_args()
    if args.localize_only and args.window_plan:
        parser.error("--localize-only 不使用交接计划")
    if args.window_params and not args.localize_only:
        parser.error("--window-params 只适用于 --localize-only")
    if args.localize_only:
        args.window_corners = True
    if args.auto_demo:
        cv2.setNumThreads(1)
    if args.auto_demo and (args.manifest or args.window_stage):
        parser.error("自动演练仅支持内置合成图和示例插件")
    if args.manifest and not args.window_stage:
        parser.error("回放真实图片时请指定 --window-stage")
    try:
        plan = WindowPlan.load(args.window_plan) if args.window_plan else WindowPlan()
        cfg = WindowConfig.load(args.window_params) if args.window_params else WindowConfig()
        if args.localize_only and cfg.min_hits > cfg.fit_frames:
            parser.error("定位缓存帧数须覆盖最少观测帧数")
    except (ValueError, OSError) as exc:
        parser.error("窗户参数无效，%s" % exc)
    print((f"单窗定位 · 观测下限 {cfg.position_min_m:g} m · 安全距离 {cfg.safety_min_m:g} m"
           f" · 首次视差角 ≥{cfg.min_parallax_deg:g}° · 不交接、不控制飞机")
          if args.localize_only else plan.summary(), flush=True)
    print("四角来源", "巡检组逐帧提供" if args.window_corners else "选窗后本地光流跟踪", flush=True)
    try:
        rig, frames = (_manifest(args.manifest, cfg if args.localize_only else None)
                       if args.manifest else (example_rig(), None))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error("回放清单无效，%s" % exc)
    worker = StageWorker(args.window_stage or HERE / "example_stage.py", timeout_s=5. if args.auto_demo else 2.)
    replay_clock = [0.]
    recording = bool(args.manifest or args.auto_demo)
    session = WindowSession(rig, cfg, worker, recording=recording, plan=None if args.localize_only else plan,
                            localize_only=args.localize_only, poses=getattr(rig, "poses", None),
                            continuous_corners=args.window_corners,
                            clock=(lambda: replay_clock[0]) if recording else time.monotonic)
    try:
        results = args.results.open("x", encoding="utf-8") if args.results else None
    except OSError as exc:
        parser.error("无法新建结果文件，%s" % exc)
    server = None
    try:
        if not args.auto_demo:
            server = make_server(session, args.port)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            print("本机观察台 http://127.0.0.1:%d/  %s" %
                  (server.server_port, "录制数据" if args.manifest else "内置合成双目"), flush=True)
        source = (_replay(session, args.manifest, frames, replay_clock) if args.manifest
                  else _demo(session, replay_clock if args.auto_demo else None))
        end = time.monotonic() + 30.
        last = None
        for state in source:
            stage = state["stage"]
            if results is not None:
                results.write(json.dumps(state, ensure_ascii=False, allow_nan=False) + "\n")
                results.flush()
            if last != stage:
                print(stage, state["reason"], flush=True)
                last = stage
            if stage == "DONE":
                return 0
            if stage == "FAULT":
                return 1
            if args.auto_demo:
                if stage == "SELECT" or "handoff" in state["actions"]:
                    token = {k: state[k] for k in ("task_id", "attempt_id", "seq", "stage")}
                    if stage == "SELECT":
                        session.action(dict(token, action="select", idx=1))
                    else:
                        print("合成演练模拟人工确认，等待新帧", flush=True)
                        session.action(dict(token, action="handoff", ready_key=state["handoff"]["ready_key"]))
                if stage == "HOLD" or time.monotonic() > end:
                    return 1
                if args.localize_only and stage == "POSITIONED":
                    print(json.dumps(state["geometry"]["position"], allow_nan=False), flush=True)
                    return 0
                if state["dock"].get("arrived"):
                    print(json.dumps({k: state[k] for k in ("handoff", "geometry", "dock")},
                                     allow_nan=False), flush=True)
                    return 0
                time.sleep(.015)
            else:
                time.sleep(.1)
        if session.snapshot()["stage"] == "DONE":
            return 0
        session.finish_recording()
        print("回放结束。保留末帧供检查，按 Ctrl+C 退出。", flush=True)
        while True:
            time.sleep(.25)
    except KeyboardInterrupt:
        return 0
    finally:
        if results is not None:
            results.close()
        session.close()
        if server is not None:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    sys.exit(main())
