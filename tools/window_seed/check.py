"""远距选窗离线接口检查。只读本地文件，不连接相机、网络或飞控。"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


# 联调包只带观测插件，仓库内和独立解压后均可运行。
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "vb09").is_dir() else HERE.parents[1]))
from vb09.perception.window.contract import make_reply


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", required=True)
    p.add_argument("--left", help="已校正左目图片")
    p.add_argument("--mask", help="已有的同尺寸单实例二值 PNG，跳过模型")
    p.add_argument("--boundary", choices=["glass", "frame_outer"])
    args = p.parse_args()
    if bool(args.mask) != bool(args.boundary) or (args.mask and not args.left):
        p.error("测试现成掩膜需要同时传 --left、--mask 和 --boundary")
    if args.left:
        left = cv2.imread(args.left, cv2.IMREAD_COLOR)
        if left is None:
            p.error("无法读取左图")
        height, width = left.shape[:2]
        if args.mask:
            mask = cv2.imread(args.mask, cv2.IMREAD_UNCHANGED)
            if mask is None:
                p.error("无法读取掩膜")
            items = [dict(mask=mask, boundary=args.boundary)]
        else:
            from provider import segment
            items = segment(left)
    else:
        width, height = 960, 540
        mask = np.zeros((height, width), np.uint8)
        mask[180:321, 420:511] = 255
        items = [dict(mask=mask, boundary="glass", score=0.93)]
    # 联调时由我方桥生成，这里的标识仅供离线检查。
    meta = dict(v=1, task_id="demo-1", seq=42, t_cap=100.0, view="left_rect",
                calib_id="offline", size=[width, height])
    print(json.dumps(make_reply(meta, items), allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()
