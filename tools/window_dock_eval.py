"""离线检查单窗几何误差传播到停靠点的大小。仅读 ETH3D 小样，不连接飞机。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.window_seed.pair import measure
from vb09.perception.window.plan import WindowPlan


def calibration(folder):
    raw = dict(line.split("=", 1) for line in (folder / "calib.txt").read_text().splitlines() if "=" in line)
    left, right = [np.fromstring(raw[k].strip("[]").replace(";", " "), sep=" ").reshape(3, 3)
                   for k in ("cam0", "cam1")]
    if not np.allclose(left, right, rtol=0, atol=1e-6):
        raise ValueError("本检查只接受校正后同内参的双目")
    return dict(fx=left[0, 0], fy=left[1, 1], cx=left[0, 2], cy=left[1, 2],
                doffs=float(raw["doffs"]), baseline=float(raw["baseline"]) / 1000.)


def camera_pose(folder):
    """COLMAP 世界到相机变换取逆，得到校正左相机到世界的刚体变换。"""
    pose = next(line.split() for line in (folder / "images.txt").read_text().splitlines()
                if line.endswith(" im0.png"))
    q = np.asarray(pose[1:5], float)
    w, x, y, z = q / np.linalg.norm(q)
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    rotation = np.eye(3) + 2 * (w * skew + skew @ skew)
    transform = np.eye(4)
    transform[:3, :3] = rotation.T
    transform[:3, 3] = -rotation.T @ np.asarray(pose[5:8], float)
    return transform


def reference(row, folder, camera):
    rotation = camera_pose(folder)[:3, :3].T
    normal = rotation @ np.array([float(row[k]) for k in ("nx", "ny", "nz")])
    center = float(row["Z"]) * np.array([(float(row["u"]) - camera["cx"]) / camera["fx"],
                                          (float(row["v"]) - camera["cy"]) / camera["fy"], 1.])
    if (row["valid"] != "True" or not np.isclose(normal @ normal, 1., atol=1e-6)
            or not np.isclose(-center @ normal, float(row["H"]), atol=1e-4)):
        raise ValueError("参考面和参考点不一致，请检查坐标系、帧号和单位")
    return center, normal


def saved_predictions(root, method):
    path = root / "results/multiview" / (method + "_pred.json")
    values = json.loads(path.read_text(encoding="utf-8"))
    lookup = {(v["i"], v["tag"]): v["fit"] for v in values if v["method"] == method}
    if len(lookup) != len(values):
        raise ValueError("预测文件方法不一致或存在重复帧")
    return lookup, hashlib.sha256(path.read_bytes()).hexdigest()


def from_plane(fit, corners, camera):
    """对历史方法用手标对角线交点求射线，和原评测保持同一选点。"""
    if not fit["ok"]:
        return dict(stage="no_plane")
    a, b, c, d = np.column_stack((corners, np.ones(4)))
    uv = np.cross(np.cross(a, c), np.cross(b, d))
    u, v = uv[:2] / uv[2]
    ray = np.array([(u - camera["cx"]) / camera["fx"], (v - camera["cy"]) / camera["fy"], 1.])
    n = np.asarray(fit["n"], float)
    if not np.isclose(n @ n, 1.) or n @ ray >= 0. or not fit["r"] > 0:
        raise ValueError("历史平面方向或垂距无效")
    return dict(stage="camera_only", normal_rect=n, plane_distance_m=fit["r"],
                center_rect_m=ray * (-fit["r"] / (n @ ray)))


def evaluate(root, row, distance, predictions=None):
    folder = root / row["path"]
    camera = calibration(folder)
    corners = json.loads(row["uv"])
    if predictions is None:
        images = [cv2.imread(str(folder / name), cv2.IMREAD_COLOR) for name in ("im0.png", "im1.png")]
        if any(im is None for im in images) or images[0].shape != images[1].shape:
            raise ValueError("缺少匹配的左右目图片")
        obs = measure(*images, camera, lambda _: [dict(polygon=corners, boundary="frame_outer")])
    else:
        obs = from_plane(predictions[int(row["i"]), row["tag"]], corners, camera)
    center, normal = reference(row, folder, camera)
    result = dict(frame=int(row["i"]), window=row["tag"], reference_plane_m=float(row["H"]),
                  incidence_deg=float(row["incidence"]), stage=obs["stage"])
    if obs["stage"] != "camera_only":
        return result
    c, n = np.asarray(obs["center_rect_m"]), np.asarray(obs["normal_rect"])
    # 用同一真值平面的切向和法向分解目标点偏差。无控制器、无里程计误差。
    error = (c + distance * n) - (center + distance * normal)
    along = float(error @ normal)
    result.update(center_error_m=float(np.linalg.norm(c - center)),
                  plane_error_m=abs(obs["plane_distance_m"] - float(row["H"])),
                  normal_deg=float(np.degrees(np.arccos(np.clip(n @ normal, -1., 1.)))),
                  goal_error_m=float(np.linalg.norm(error)), goal_signed_normal_m=along,
                  goal_lateral_m=float(np.linalg.norm(error - along * normal)))
    return result


def summarize(rows):
    valid = [r for r in rows if r["stage"] == "camera_only"]
    return dict(total=len(rows), estimated=len(valid),
                plane_and_angle_pass=sum(r["plane_error_m"] <= .10 and r["normal_deg"] <= 10 for r in valid),
                goal_within_10cm=sum(r["goal_error_m"] <= .10 for r in valid),
                median={k: float(np.median([r[k] for r in valid])) for k in (
                    "center_error_m", "plane_error_m", "normal_deg", "goal_error_m", "goal_lateral_m")
                        if valid})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--root", type=Path, default=Path.home() / "download/glass_stereo_eval")
    parser.add_argument("--window-plan", type=Path, default=ROOT / "tools/window_seed/window_plan.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-saved", action="store_true", help="同时复算历史框条拟合结果，不运行网络")
    args = parser.parse_args()
    plan = WindowPlan.load(args.window_plan)
    manifest = args.root / "results/multiview/frames.csv"
    cv2.setNumThreads(1)
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        observations = list(csv.DictReader(f))
    rows = [evaluate(args.root, r, plan.dock_dist) for r in observations]
    near = [r for r in rows if 3 <= r["reference_plane_m"] <= 5]
    report = dict(dataset="ETH3D Electro", input="manual corners, per-frame stereo",
                  opencv=cv2.__version__, numpy=np.__version__, dock_dist=plan.dock_dist,
                  manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  all=summarize(rows), near=summarize(near))
    if args.compare_saved:
        report["saved_frame_planes"] = {}
        for method in ("SGBM", "S2M2-XL-AMP", "StereoAnywhere"):
            predictions, digest = saved_predictions(args.root, method)
            alt = [evaluate(args.root, r, plan.dock_dist, predictions) for r in observations]
            report["saved_frame_planes"][method] = dict(
                sha256=digest, all=summarize(alt),
                near=summarize([r for r in alt if 3 <= r["reference_plane_m"] <= 5]))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    if args.output:
        args.output.write_text(json.dumps(dict(report, rows=rows), ensure_ascii=False, allow_nan=False,
                                          indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
