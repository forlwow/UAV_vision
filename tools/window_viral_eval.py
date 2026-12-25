"""NTU VIRAL 室外远窗的单帧对照。近时激光仅列作旁证，不用于选窗、匹配或判定。"""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.edges import refine_corners
from vb09.perception.window.locate import estimate
from vb09.perception.window.plugin import _match
from vb09.perception.window.stereo import match_window


def compare(root):
    cfg = WindowConfig()
    labels = json.loads((root / "single_panes.json").read_text(encoding="utf-8"))
    for row in labels:
        path = root / "refined_lidar" / row["frame"]
        a, b = [cv2.imread(str(path / name)) for name in ("im0.png", "im1.png")]
        k = json.loads((path / "camera.json").read_text(encoding="utf-8"))
        if a is None or b is None or a.shape != b.shape or k["doffs"] or k["fx"] != k["fy"]:
            raise ValueError("需要校正双目和配套标定")
        camera = [*a.shape[1::-1], k["fx"], k["cx"], k["cy"], k["baseline"]]
        q, _ = refine_corners(a, np.float32(row["corners"]))
        result = dict(frame=row["frame"], lidar_region_z_m=round(row["scan_z_p10_median_p90_m"][1], 3))
        for name, disp in (("old", _match(a, b, q, cfg)), ("new", match_window(a, b, q, cfg, camera))):
            try:
                z = estimate(dict(quad=q, disp=disp), camera, cfg)["center_rect_m"][2]
                result[name + "_z_m"] = round(z, 3)
            except ValueError as exc:
                result[name + "_reject"] = str(exc)
        yield result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", required=True)
    p.add_argument("--root", type=Path, default=Path.home() / "download/glass_stereo_eval/source_check/spms_02")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    rows = list(compare(args.root))
    for mode in ("old", "new"):
        print(mode, [r["frame"] for r in rows if mode + "_z_m" in r], "of", len(rows))
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, ("frame", "lidar_region_z_m", "old_z_m", "old_reject",
                                        "new_z_m", "new_reject"), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
