"""已选单窗的离线引导回放。只读取本地校正双目和同曝光位姿，逐帧输出 JSON 行。"""
import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "vb09").is_dir() else HERE.parents[1]))
from vb09.perception.window.guidance import WindowGuidance
from vb09.perception.window.guidance_image import GuidanceObserver


def _pair(root, row):
    images = []
    for side in ("left", "right"):
        file = root / row[side]
        if not file.is_file():
            raise ValueError("missing_" + side)
        image = cv2.imread(str(file), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("bad_" + side)
        images.append(image)
    return images


def replay(path, target_m=4., safety_m=3.):
    """一份清单代表一次选窗。调用方负责逐帧校时和同窗关联，切换目标重新建清单。"""
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    k = manifest["camera"]
    camera = (*k["size"], k["fx"], k["cx"], k["cy"], k["baseline"])
    if (len(camera) != 6 or not np.isfinite(camera).all() or min(camera) <= 0.
            or k.get("fy", k["fx"]) != k["fx"] or k.get("doffs", 0) != 0):
        raise ValueError("expected_rectified_stereo")
    observer = GuidanceObserver(camera)
    control = WindowGuidance(target_m, safety_m)
    previous = None
    if not manifest["frames"]:
        raise ValueError("empty_sequence")
    for seq, row in enumerate(manifest["frames"], 1):
        stamp = float(row["t_cap"])
        dt = float(manifest["period_s"]) if previous is None else stamp - previous
        if not math.isfinite(stamp) or not 0. < dt <= .5:
            raise ValueError("invalid_time")
        previous = stamp
        if not row["pose"].get("pose_ok") or row.get("reset"):
            raise ValueError("restart_after_pose_loss")
        sensors = dict(row["pose"], t=stamp, dt=dt)
        left, right = _pair(path.parent, row)
        obs, diagnostics = observer.observe(left, right, sensors, row.get("box"), row.get("quad"),
                                             locked=control.lock is not None)
        command = control.step(obs)
        yield dict(seq=seq, t_cap=stamp, dry_run=True, published=False, guidance=command,
                   observation=obs, diagnostics=diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target-m", type=float, default=4.)
    parser.add_argument("--safety-m", type=float, default=3.)
    args = parser.parse_args()
    try:
        for row in replay(args.manifest, args.target_m, args.safety_m):
            print(json.dumps(row, ensure_ascii=False, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
