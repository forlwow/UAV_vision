"""用 ETH3D Electro 逐窗顺序回放。身份、左目四角和相机位姿已知，参考面只用于评分。"""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.window_dock_eval import calibration, camera_pose, reference
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.edges import refine_corners
from vb09.perception.window.locate import WindowLocator, estimate
from vb09.perception.window.plugin import _match
from vb09.perception.window.session import _provided_corners
from vb09.perception.window.wire import WindowFrame


def stereo(left, right, quad, cfg, correct):
    q = _provided_corners(dict(polygon=quad), left.shape[:2], cfg)
    used = 0
    if correct:
        q, used = refine_corners(left, q)
    return dict(quad=q.tolist(), disp=_match(left, right, q, cfg),
                boundary="frame_outer", refined_edges=used)


def canonical(candidate, camera, rig):
    # ETH3D 每对图单独校正。匹配后转换角点射线和 fB/d 到该窗首帧的虚拟内参，
    # 保持真实相机位姿、像素射线和三角化深度，不向实机放宽标定变更检查。
    scale = rig[2] / camera[2]
    uv = (np.asarray(candidate["quad"]) - camera[3:5]) * scale + rig[3:5]
    disp = [None if d is None else d * scale * rig[5] / camera[5] for d in candidate["disp"]]
    return dict(candidate, quad=uv.tolist(), disp=disp)


def run(root, rows, mode):
    cfg = WindowConfig()
    tracks = {}
    outputs = []
    for row in sorted(rows, key=lambda r: int(r["i"])):
        folder = root / row["path"]
        k, T = calibration(folder), camera_pose(folder)
        tag = row["tag"]
        seconds = int(folder.name.split("cam4-")[1].split(".")[0]) * 1e-9
        left, right = [cv2.imread(str(folder / name)) for name in ("im0.png", "im1.png")]
        if (left is None or right is None or left.shape != right.shape or k["doffs"]
                or abs(k["fx"] - k["fy"]) > 1e-6):
            raise ValueError("需要同一时刻的校正双目图和标定")
        camera = [*left.shape[1::-1], k["fx"], k["cx"], k["cy"], k["baseline"]]
        if tag not in tracks:
            tracks[tag] = (camera, WindowLocator(cfg, camera[2], np.eye(3), localize_only=True))
        rig, loc = tracks[tag]
        t0 = perf_counter()
        out = dict(mode=mode, frame=int(row["i"]), window=tag)
        try:
            candidate = stereo(left, right, json.loads(row["uv"]), cfg, mode == "edges")
            out["edges"] = candidate["refined_edges"]
            if mode == "single":
                s = estimate(candidate, camera, cfg)
                center = T[:3, :3] @ s["center_rect_m"] + T[:3, 3]
                normal = T[:3, :3] @ s["normal_rect"]
                out.update(stage="single", frames=1)
            else:
                fr = WindowFrame(t=seconds, camera=rig, track_key=tag,
                                 cands=[canonical(candidate, camera, rig)])
                loc.update(fr, T, seconds)
                result = fr.dbg["window"].get("position")
                if not result:
                    raise ValueError(fr.stage)
                center, normal = map(np.asarray, (result["center_world_m"], result["normal_world"]))
                out.update(stage=result["reason"], frames=result["frames"])
                if result["ready"]:
                    out["anchor"] = result["anchor"]
            out.update(center=center, normal=normal)
        except (ValueError, np.linalg.LinAlgError) as exc:
            out["stage"] = str(exc)
            # 每次失败都撤销。下一张由人工真值指定身份，作为新的观测段起点。
            tracks.pop(tag, None)
        out["elapsed_ms"] = (perf_counter() - t0) * 1000.
        outputs.append((out, T, folder, k, row))
    return outputs


def score(out, T, folder, k, row):
    center, n = reference(row, folder, k)
    center, n = T[:3, :3] @ center + T[:3, 3], T[:3, :3] @ n
    out["reference_m"] = round(float(row["H"]), 4)
    if "center" in out:
        c, v = out.pop("center"), out.pop("normal")
        out["center_cm"] = round(float(100 * np.linalg.norm(c-center)), 3)
        out["plane_cm"] = round(abs(float((T[:3, 3]-c) @ v) - float(row["H"])) * 100, 3)
        out["normal_deg"] = round(float(np.degrees(np.arccos(np.clip(v @ n, -1., 1.)))), 3)
    anchor = out.pop("anchor", None)
    if anchor is not None:
        out["anchor_cm"] = round(float(100*np.linalg.norm(anchor["center_world_m"]-center)), 3)
        out["anchor_deg"] = round(float(np.degrees(np.arccos(np.clip(anchor["normal_world"] @ n, -1., 1.)))), 3)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", required=True)
    p.add_argument("--root", type=Path, default=Path.home() / "download/glass_stereo_eval")
    p.add_argument("--labels", type=Path, default=ROOT / "docs/validation/window-electro-labels.csv")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    with args.labels.open(encoding="utf-8-sig", newline="") as f:
        inputs = list(csv.DictReader(f))
    scored = []
    for mode in ("single", "raw", "edges"):
        rows = [score(*item) for item in run(args.root, inputs, mode)]
        scored.extend(rows)
        times = [r.pop("elapsed_ms") for r in rows]
        for name, subset in (("all", rows), ("3-5m", [r for r in rows if 3 <= r["reference_m"] <= 5])):
            valid = [r for r in subset if "center_cm" in r]
            median = [float(np.median([r[k] for r in valid]))
                      for k in ("center_cm", "plane_cm", "normal_deg")] if valid else []
            print(mode, name, "candidate %d/%d" % (len(valid), len(subset)),
                  "fixed", sum("anchor_cm" in r for r in valid), "median cm/cm/deg", median)
        print("CPU ms P50/P95", np.round(np.percentile(times, [50, 95]), 2))
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as f:
            fields = ("mode", "frame", "window", "reference_m", "stage", "frames", "edges",
                      "center_cm", "plane_cm", "normal_deg", "anchor_cm", "anchor_deg")
            writer = csv.DictWriter(f, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(scored)


if __name__ == "__main__":
    main()
