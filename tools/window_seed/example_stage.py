"""仅供合成图联调。将白色连通区域当作候选窗，不使用模型或网络。"""
import cv2
import numpy as np


def start(context):
    """每次尝试只调用一次。可在此打开模型或使用唯一的 8098 客户端。"""
    cv2.setNumThreads(1)  # 小型合成图避免在多核机器上为每帧唤醒大量线程。


def observe(left_bgr, meta):
    """处理本次请求附带的校正左图。框只用于选窗，示例见下。"""
    # 对接检测器时还原到输入像素系，逐窗返回，禁止把相邻窗合成一个实例。
    # return [{"bbox": [u1, v1, u2, v2], "score": 0.9, "track_id": "w2"}]
    white = np.all(left_bgr >= 240, axis=2).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    ids = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 32]
    if len(ids) > 32:
        raise ValueError("白色连通区域过多，请换用合成图")
    ids.sort(key=lambda j: stats[j, cv2.CC_STAT_LEFT])
    if meta.get("four_corners"):
        # 仅用合成图里独立的白色四边形模拟巡检组输出。实际接入直接返回模型的四角。
        items = []
        for i in ids:
            contours, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            q = cv2.approxPolyDP(contours[0], 2., True).reshape(-1, 2)
            if len(q) != 4:
                continue
            if cv2.contourArea(q, oriented=True) < 0:
                q = q[::-1]
            q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
            items.append(dict(boundary="frame_outer", polygon=q.tolist()))
        return items
    return [dict(boundary="glass", mask=labels == i) for i in ids]


def cancel():
    """正常退出时释放资源。宿主有权终止卡死的子进程。"""
    pass
