"""校正双目离线联调，输出校正左目坐标。无网络、ROS 或飞行依赖。"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "vb09").is_dir() else HERE.parents[1]))
from vb09.perception.window.config import WindowConfig
from vb09.perception.window.plugin import WindowDetector
from vb09.perception.window.wire import frame_from_msg, frame_to_msg


def example():
    left = np.zeros((540, 960, 3), np.uint8)
    left[200:341, 420:541] = 255
    return (left, np.roll(left, -4, axis=1),
            dict(fx=800., fy=800., cx=480., cy=270., baseline=.06),
            lambda im: [dict(mask=im[:, :, 0] > 0, boundary="glass")])


def measure(left, right, calib, provider):
    f, fy, cx, cy, B = (float(calib[k]) for k in ("fx", "fy", "cx", "cy", "baseline"))
    if (not np.isfinite([f, fy, cx, cy, B]).all() or f <= 0 or not 0 < B <= 1
            or abs(f - fy) > 1e-6 or float(calib.get("doffs", 0)) != 0):
        raise ValueError("需要水平校正、左右同主点、fx=fy 的图像，基线单位为米")
    rig = SimpleNamespace(size=left.shape[1::-1], f=f, cx=cx, cy=cy, B=B, R1=np.eye(3))
    det = WindowDetector(rig, WindowConfig(), provider)
    obs = det.process(left, right, 1.)
    fr = frame_from_msg(frame_to_msg(obs))
    det.loc.update(fr, None, fr.t)
    state = fr.dbg["window"]
    if fr.stage == "no_pose":
        state["stage"] = "camera_only"
    if obs.diag:
        state.update(obs.diag)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", required=True, action="store_true")
    for name in ("left", "right", "camera"):
        parser.add_argument("--" + name)
    provider = parser.add_mutually_exclusive_group()
    provider.add_argument("--window-provider", help="本地 provider.py 或 包名.模块名:函数名")
    provider.add_argument("--mask")
    parser.add_argument("--boundary", choices=("glass", "frame_outer"))
    args = parser.parse_args()
    if not any((args.left, args.right, args.camera, args.mask, args.boundary, args.window_provider)):
        result = dict(measure(*example()), synthetic=True)
    else:
        if not all((args.left, args.right, args.camera)) or bool(args.mask) != bool(args.boundary):
            parser.error("请给出 --left、--right、--camera。使用 --mask 还要指定 --boundary")
        left, right = (cv2.imread(path, cv2.IMREAD_COLOR) for path in (args.left, args.right))
        if left is None or right is None or left.shape != right.shape:
            parser.error("左右目须可读且尺寸相同")
        if args.mask:
            mask = cv2.imread(args.mask, cv2.IMREAD_UNCHANGED)
            if mask is None:
                parser.error("无法读取掩膜")

            def segment(_):
                return [dict(mask=mask, boundary=args.boundary)]
        else:
            segment = args.window_provider or str(HERE / "provider.py")
        calib = json.loads(Path(args.camera).read_text(encoding="utf-8"))
        result = dict(measure(left, right, calib, segment), synthetic=False)
    print(json.dumps(result, allow_nan=False, ensure_ascii=False))
    if result["stage"] in ("provider_error", "invalid_packet"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
