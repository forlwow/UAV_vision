"""同格窗棂的近邻候选。只在首个有效量距前比较，整格选用，不拼接角点。"""
import numpy as np

from .guidance_boxes import _contains, _iou, projected_match, spans_grid
from .pane_competition import supported_divider


def _rail_error(image, corners):
    """两侧竖框朝外的窄条应像同一饰面。弱证据，仅在几何候选间决胜。"""
    import cv2
    q = np.asarray(corners, float)
    side = q[[3, 2]] - q[[0, 1]]
    normal = np.column_stack((side[:, 1], -side[:, 0])) / np.linalg.norm(side, axis=1)[:, None]
    normal[0] *= -1.
    points = q[:2, None] + side[:, None] * np.linspace(.12, .88, 32)[None, :, None]
    radius = np.clip(.04 * np.min(np.ptp(q, axis=0)), 2.25, 4.5)
    coords = points[:, :, None] + normal[:, None, None] * (radius*np.linspace(.7, 1.35, 4))[None, None, :, None]
    strip = cv2.remap(image, np.float32(coords.reshape(-1, 4, 2)), None, cv2.INTER_LINEAR)
    colors = np.median(strip.reshape(2, 32, 4, 3), axis=2)
    center = np.median(colors, axis=1)
    # 杂乱的窗内纹理即使中位色近似也不能支持换边。
    noise = np.percentile(abs(colors-center[:, None]).max(axis=2), 65, axis=1).max()
    return max(abs(center[0]-center[1]).max(), noise)


def _divider(image, inner, side):
    """只有合并框时，沿被跨过的原边检查持续的双侧反差，如两片玻璃间的亮棂。"""
    import cv2
    from .pane_edges import _strips
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 从原像素取样，防止亚像素插值抹掉单列窗棂。双侧反差需沿整条边持续，
    # 阈值与 pane_edges 的单边支持一致，单调的内沿亮暗变化不算分格。
    strip = _strips(gray, np.asarray(inner, float), np.linspace(.1, .9, 32), nearest=True)[0][3-2*side]
    sides = np.stack((strip[:, :2].mean(1), strip[:, -2:].mean(1)))
    core = strip[:, 3:8]
    return (np.mean(core.max(1) - sides.max(0) >= 8.) >= .65
            or np.mean(sides.min(0) - core.min(1) >= 8.) >= .65)


def consistent_rails(left, right, old, new, focal):
    """双目都要支持同一种框面，不能只依赖单眼的高反差或颜色。"""
    # 以两次实测中较远的景深保守估计换边引起的窗心横移。与交接同格
    # 复核使用相同的 15 cm 上限，即使分隔条在图像上完全消失也不允许大跳。
    shift = np.mean(np.asarray(new["raw_quad"]) - old["raw_quad"], axis=0)
    depth = max(old["stereo_depth_m"], new["stereo_depth_m"])
    if not np.linalg.norm(shift) * depth <= .15 * focal:
        return False
    side, sign = _changed_side(old["raw_quad"], new["raw_quad"])
    expand = (side == 0) == (sign < 0.)
    for image, key in ((left, "raw_quad"), (right, "right_quad")):
        if expand and _divider(image, old[key], side):
            return False
        error = _rail_error(image, new[key])
        if error > 24. or _rail_error(image, old[key]) - error < 24.:
            return False
    return True


def _changed_side(before, after):
    """一次只允许同侧竖框更换近邻平行边，两条横档和另一整根竖框需重合。"""
    q, r = np.asarray(before, float), np.asarray(after, float)
    # 将新角投影到老横档上，避免偏航时窗框越宽、端点高度差越大的影响。
    bars = q[[1, 2]] - q[[0, 3]]
    shift = (r-q)[[0, 3, 1, 2]].reshape(2, 2, 2)
    along = shift[:, :, 0]
    if (np.any(bars[:, 0] <= 0.) or np.max(abs(shift[:, :, 1]-along*bars[:, 1]/bars[:, 0])) > 2.
            or np.max(abs(along)/bars[:, 0]) > .20 or np.max(np.ptp(along, axis=1)) > 2.):
        return None
    i = int(np.argmax(abs(along.mean(axis=1))))
    if np.max(abs(along[1-i])) > 2. or np.min(abs(along[i])) < 3.:
        return None
    return i, np.sign(along[i].mean())


def inner_margin(before, after):
    """仅当换边扩大整窗时，记住舍弃的同侧内沿在单位窗宽上的位置。"""
    side, sign = _changed_side(before, after)
    if (side == 0) == (sign < 0.):
        indices = [0, 3] if side == 0 else [1, 2]
        q = np.asarray(after)
        width = q[[1, 2], 0] - q[[0, 3], 0]
        return 2*side, abs(q[indices, 0]-np.asarray(before)[indices, 0])/width
    return None


def _crosses_pane(boxes, old, new, side):
    """即使子格窄于整框的分格门限，也不能换边跨过一个独立检测的贯穿条带。"""
    if not len(boxes):
        return False
    x, y, u, v = np.asarray(boxes, float).T
    lo, hi = sorted((old[2*side], new[2*side]))
    top, bottom = max(old[1], new[1]), min(old[3], new[3])
    width = np.maximum(old[2]-old[0], new[2]-new[0])
    cover = np.minimum(u, hi)-np.maximum(x, lo)
    return np.any(((u-x) <= .5*width) & (cover >= .5*np.minimum(hi-lo, u-x))
                  & (np.minimum(v, bottom)-np.maximum(y, top) >= .65*(bottom-top)))


def nearby_rims(left, right, ranked, boxes, click, focal):
    """保留在同一检测框、同一点选内的最多两个双目候选。分格与竞争否决在调用处执行。"""
    score, box, best = ranked[0]
    result = []
    for other, extent, pane in ranked[1:]:
        if score-other > .40:
            break
        if (pane["index"] != best["index"] or _iou(extent, box) < .80 or spans_grid(boxes, extent)
                or not _contains(pane["raw_quad"], click)):
            continue
        side = _changed_side(best["raw_quad"], pane["raw_quad"])
        if (side is None or side != _changed_side(best["right_quad"], pane["right_quad"])
                or _crosses_pane(boxes, box, extent, side[0])
                or not consistent_rails(left, right, best, pane, focal)):
            continue
        q = np.asarray(pane["raw_quad"], float)
        if any(np.max(abs(q-a)) < 2. for a in result):
            continue
        result.append(q)
        if len(result) == 2:
            break
    return result


def same_hypothesis(left, right, old, new, seed, alternative, projected, detections, cfg, focal):
    """下一曝光独立跟踪两条候选链，要求换边关系、重投影和当前语义支持同时成立。"""
    if ("disputed_index" in old or "disputed_index" in new or min(new["edge_confidence"]) < .50
            or abs(new["stereo_depth_m"] - old["stereo_depth_m"]) > .10 * old["stereo_depth_m"]):
        return False
    direction = _changed_side(seed, alternative)
    if direction is None or any(direction != _changed_side(old[key], new[key])
                                for key in ("raw_quad", "right_quad")):
        return False
    boxes = np.asarray(detections["boxes"], float)
    b, a = np.asarray(new["box"]), np.asarray(old["box"])
    index, _ = projected_match(boxes, detections["scores"], b)
    if (index is None or projected_match(boxes, detections["scores"], a)[0] != index
            or min(_iou(boxes[index], r) for r in (b, a)) < max(.60, detections.get("box_iou", .30))
            or _iou(b, a) < .80 or spans_grid(boxes, b) or _crosses_pane(boxes, a, b, direction[0])
            or supported_divider(dict(detections, items=detections.get("items", ())), left.shape[1::-1], index)):
        return False
    motion = np.asarray(new["raw_quad"]) - projected
    if (np.max(np.linalg.norm(motion - np.median(motion, axis=0), axis=1)) > cfg.max_reprojection_px
            or np.max(np.linalg.norm(motion, axis=1)) > 12.):
        return False
    return consistent_rails(left, right, old, new, focal)
