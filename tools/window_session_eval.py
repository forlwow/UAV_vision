"""用同机观察台的实际状态机回放连续手标。只以手标答复代替外部检测进程。"""
import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.window_dock_eval import calibration, camera_pose, reference
from tools.window_seed.stage import make_stage_reply
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.session import WindowSession


class AnnotationWorker:
    """同时提供这一帧所有已标注的窗，不回填漏掉的目标。"""
    ready = True
    reply = None

    def __init__(self, annotations):
        self.annotations = annotations

    def start(self, task, attempt):
        self.cancel()

    def submit(self, meta, left):
        items = [dict(track_id=row["tag"], polygon=json.loads(row["uv"]), boundary="frame_outer")
                 for row in self.annotations[meta["seq"]]]
        self.reply = make_stage_reply(meta, items)
        return True

    def poll(self):
        item, self.reply = self.reply, None
        return item

    def cancel(self):
        self.reply = None

    close = cancel


def command(state, action, **kwargs):
    ids = {k: state[k] for k in ("task_id", "attempt_id", "stage", "seq")}
    return dict(ids, action=action, **kwargs)


def replay(root, annotations, tag, start, stop):
    clock = [0.]
    session = None
    try:
        for i in range(start, stop + 1):
            rows = annotations[i]
            row, = (r for r in rows if r["tag"] == tag)
            if any(r["path"] != row["path"] for r in rows):
                raise ValueError("同一帧的图像路径不一致")
            folder = root / row["path"]
            k, T = calibration(folder), camera_pose(folder)
            t = int(folder.name.split("cam4-")[1].split(".")[0]) * 1e-9
            clock[0] = t
            left, right = (cv2.imread(str(folder / name)) for name in ("im0.png", "im1.png"))
            if left is None or right is None:
                raise ValueError("找不到校正双目")
            if session is None:
                rig = SimpleNamespace(size=left.shape[1::-1], f=k["fx"], cx=k["cx"], cy=k["cy"],
                                      B=k["baseline"], R1=np.eye(3))
                session = WindowSession(rig, WindowConfig(), AnnotationWorker(annotations), recording=True,
                                        clock=lambda: clock[0], localize_only=True)
            # 独立联调包固定标定。仅为验证状态机，整段沿用首帧参数，不改图像和手标。
            if (k["doffs"] != 0 or k["fx"] != rig.f or k["fy"] != rig.f or abs(k["cx"]-rig.cx) > .5
                    or abs(k["cy"]-rig.cy) > .5 or abs(k["baseline"]/rig.B - 1) > .001):
                raise ValueError("该段校正参数变化过大，不能用首帧标定回放")
            session.push(left, right, i, t, T_WC=T)
            if session.poll_recording():
                raise RuntimeError("同步标注未及时返回")
            s = session.snapshot()
            if s["approach_allowed"] or s["patrol"] == "HANDOFF" or s["stage"] == "FAULT":
                raise RuntimeError("异常会话状态 " + s["reason"])
            record = dict(frame=i, window=tag, attempt=s["attempt_id"], stage=s["stage"], reason=s["reason"])
            if s["stage"] == "SELECT":
                idx, = (c["idx"] for c in s["candidates"] if c["track_id"] == tag)
                session.action(command(s, "select", idx=idx))
            elif s["stage"] == "HOLD":
                # 记录失败后仅为下一次尝试重启。当前帧不会作为新选窗帧再输入。
                session.action(command(s, "retry"))
            elif s["stage"] == "POSITIONED":
                fit = s["geometry"]["position"]
                if not fit["ready"] or fit["t_cap"] != t or not fit["anchor"]:
                    raise RuntimeError("固定值未经本帧确认")
                a = fit["anchor"]
                c, n = reference(row, folder, k)
                center = T[:3, :3] @ c + T[:3, 3]
                dot = np.dot(a["normal_world"], T[:3, :3] @ n)
                record.update(held_s=round(t - a["t_cap"], 4),
                              center_cm=round(100 * float(np.linalg.norm(a["center_world_m"] - center)), 3),
                              normal_deg=round(float(np.degrees(np.arccos(np.clip(dot, -1., 1.)))), 3))
            yield record
    finally:
        if session is not None:
            session.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", required=True)
    p.add_argument("--root", type=Path, default=Path.home() / "download/glass_stereo_eval")
    p.add_argument("--output", type=Path)
    p.add_argument("--steep", action="store_true", help="单独回放大角度窗格 200–231 帧")
    args = p.parse_args()
    cv2.setNumThreads(1)
    annotations = {}
    extra = "window-electro-steep.csv" if args.steep else "window-electro-extra.csv"
    for name in ("window-electro-labels.csv", extra):
        with (ROOT / "docs/validation" / name).open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                annotations.setdefault(int(row["i"]), []).append(row)
    results = []
    spans = (("window", 200, 231),) if args.steep else (("right", 161, 185), ("left", 169, 190))
    for tag, start, stop in spans:
        rows = list(replay(args.root, annotations, tag, start, stop))
        fixed = [r for r in rows if r["stage"] == "POSITIONED"]
        print(tag, "positioned", [r["frame"] for r in fixed],
              "hold", [(r["frame"], r["reason"]) for r in rows if r["stage"] == "HOLD"])
        results.extend(rows)
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ("frame", "window", "attempt", "stage", "reason", "held_s",
                                        "center_cm", "normal_deg"), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
