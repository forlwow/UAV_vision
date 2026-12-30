"""用曝光时刻的观测和延迟清单，离线重放取景、交接和仅依赖里程计的末段。"""
import argparse
import heapq
import json
import math
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .guidance_replay import _pair
else:
    from guidance_replay import _pair

from vb09.perception.window.guidance_image import GuidanceObserver
from vb09.perception.window.guidance_link import Approach


def replay(path, *, target_m, switch_m=4., visual_safety_m=3., dry_run=False):
    """重放一次已选单窗任务。盲段不打开图片，也不读取排队的观测。"""
    if target_m is None:
        raise ValueError("missing_blind_target")
    control = Approach(dry_run=dry_run, blind_target_m=target_m, switch_m=switch_m,
                       safety_m=visual_safety_m)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    k = data["camera"]
    camera = (*k["size"], k["fx"], k["cx"], k["cy"], k["baseline"])
    if (len(camera) != 6 or not np.isfinite(camera).all() or min(camera) <= 0.
            or k.get("fy", k["fx"]) != k["fx"] or k.get("doffs", 0) != 0):
        raise ValueError("expected_rectified_stereo")
    if not data["frames"]:
        raise ValueError("empty_sequence")
    observer = GuidanceObserver(camera)
    queue = []
    previous = None
    for seq, row in enumerate(data["frames"], 1):
        tick = float(row["t_cap"])
        dt = float(data["period_s"]) if previous is None else tick - previous
        was_blind = control.blind
        if not math.isfinite(tick) or not math.isfinite(dt) or dt <= 0.:
            raise ValueError("invalid_time")
        if not was_blind and dt > .25 + 1.e-9:
            raise ValueError("invalid_time")
        previous = tick
        # 盲段漏帧和断流都要产生可追查的停车记录，不将长间隔截成正常周期。
        pose = row.get("pose")
        if pose is None:
            pose = {}
        if not isinstance(pose, dict):
            raise ValueError("invalid_pose")
        pose = dict(pose, t=tick, dt=.25 if .25 < dt <= .25 + 1.e-9 else dt)
        if row.get("reset"):
            pose["reset"] = True
        delivered = []
        diagnostics = None
        if not was_blind:
            if not pose.get("pose_ok") or pose.get("reset"):
                raise ValueError("restart_after_pose_loss")
            delay = row.get("delay_ms", 0)
            if type(delay) not in (float, int) or not math.isfinite(delay) or delay < 0.:
                raise ValueError("invalid_delay")
            left, right = _pair(path.parent, row)
            obs, diagnostics = observer.observe(left, right, pose, row.get("box"), row.get("quad"),
                                                locked=control.control.lock is not None)
            for key in ("world_id", "reset_id"):
                if key in pose:
                    obs[key] = pose[key]
            heapq.heappush(queue, (tick + delay / 1000., seq, obs))
            while queue and queue[0][0] <= tick + 1.e-9:
                _, sample, observation = heapq.heappop(queue)
                delivered.append((sample, observation))
        cmd, source, freeze = control.step(pose, delivered)
        if freeze:
            queue.clear()
        yield dict(seq=seq, t=tick, dry_run=True, published=False, source_seq=source,
                   phase="blind" if was_blind else "visual", freeze=freeze,
                   anchor=control.terminal.anchor if freeze else None,
                   terminal=control.terminal.reason, guidance=cmd, diagnostics=diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--blind-target-m", type=float, required=True)
    parser.add_argument("--switch-m", type=float, default=4.)
    parser.add_argument("--visual-safety-m", type=float, default=3.)
    args = parser.parse_args()
    try:
        for row in replay(args.manifest, target_m=args.blind_target_m, switch_m=args.switch_m,
                          visual_safety_m=args.visual_safety_m, dry_run=args.dry_run):
            print(json.dumps(row, ensure_ascii=False, allow_nan=False))
    except (TypeError, KeyError, OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
