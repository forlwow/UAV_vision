"""原格边界检查。历史只判别是否换棱，所有交点和明暗方向都在当前双目图上实测。"""
import numpy as np

from .guidance_boxes import _iou, projected_match, spans_grid, spans_row
from .pane_competition import _divider as interior_divider
from .pane_competition import inner_outline, supported_divider
from .pane_edges import _strips, _support
from .pane_hypotheses import _changed_side, _crosses_pane, _divider


def same_shape(q, projected, cfg):
    """曝光位姿误差可使四角一起移动，不能解释单独一根窗棂的跳变。"""
    shift = np.asarray(q) - projected
    return (np.linalg.norm(shift, axis=1).max() <= min(12., .10*np.min(np.ptp(projected, axis=0)))
            and np.linalg.norm(shift-shift.mean(0), axis=1).max() <= cfg.max_reprojection_px)


def single_support(detections, projected, box, size):
    """原投影和实测四角须由同一个独立框支持。分格与竞争框仍有否决权。"""
    if "items" not in detections:
        detections = dict(detections, items=[])
    boxes = np.asarray(detections["boxes"], float)
    scores = detections["scores"]
    i, _ = projected_match(boxes, scores, projected)
    if (i is None or projected_match(boxes, scores, box)[0] != i
            or min(_iou(boxes[i], b) for b in (projected, box)) < max(.60, detections.get("box_iou", .30))
            or any(spans_row(boxes, b[:2], b[2:]) or spans_grid(boxes, b) for b in (projected, box))
            or supported_divider(detections, size, i) or inner_outline(detections, projected, size)):
        return None
    return i


def signed_edges(left, right, pane):
    import cv2
    t = np.linspace(.06, .94, 96)
    samples = [_strips(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), np.asarray(q), t)[0]
               for image, q in ((left, pane["raw_quad"]), (right, pane["right_quad"]))]
    return _support(np.asarray(samples))


def check_boundary(left, right, best, alternatives, *, projected, prior, cfg, recent):
    """双目重搜已测到候选后才比较。过期的边界可否决换边，不能给新来源授予身份。"""
    if best.get("hint_remeasured"):
        if (not recent or not same_shape(best["raw_quad"], projected, cfg)
                or np.min(abs(prior)) < .70 or np.min(np.sign(prior)*signed_edges(left, right, best)) < .70
                or interior_divider(left, best["raw_quad"]) or interior_divider(right, best["right_quad"])):
            return None
        return best
    # 只处理已能在两眼区分内外沿的竖棱。横档和单角反证仍走原来的三维复核。
    dx = np.asarray(best["raw_quad"])[:, 0] - projected[:, 0]
    displaced = np.abs(dx[[1, 3]] + dx[[2, 0]])*.5 > cfg.max_reprojection_px
    if not displaced.any():
        return best
    signed = signed_edges(left, right, best)
    # 确认同一边的两次强极性都与本拍双目相反，才否决原排序。反光或缺边不算反证。
    reversed_edges = displaced & (abs(prior[1::2]) >= .70) & (np.sign(prior[1::2])*signed[1::2] <= -.70)
    if not reversed_edges.any():
        return best
    if not recent:
        return None
    choices = []
    for candidate in alternatives:
        side = _changed_side(best["raw_quad"], candidate["raw_quad"])
        if (side is None or not reversed_edges[1-side[0]]
                or not same_shape(candidate["raw_quad"], projected, cfg)
                or np.min(abs(prior)) < .70
                or np.min(np.sign(prior)*signed_edges(left, right, candidate)) < .70):
            continue
        expands = (side[0] == 0) == (side[1] < 0.)
        if expands and (_divider(left, best["raw_quad"], side[0])
                        or _divider(right, best["right_quad"], side[0])):
            continue
        if not any(np.max(np.abs(np.subtract(candidate["raw_quad"], old["raw_quad"]))) < 2.
                   for old in choices):
            choices.append(candidate)
    return dict(choices[0], boundary_restored=True) if len(choices) == 1 else None


def same_box_alternatives(results, detections, ref, size):
    """从已通过双目复核的同框候选中找同一根竖棱的另一侧。不跨窗，不拼角。"""
    score, box, best = results[0]
    if single_support(detections, ref, box, size) != best["index"]:
        return
    for value, other, pane in results[1:]:
        if score-value > .40:
            break
        if (best["index"] != pane["index"] or _iou(box, other) < .80
                or abs(best["stereo_depth_m"]-pane["stereo_depth_m"]) > .10*best["stereo_depth_m"]):
            continue
        direction = _changed_side(best["raw_quad"], pane["raw_quad"])
        if (direction is not None and _changed_side(best["right_quad"], pane["right_quad"]) == direction
                and not _crosses_pane(detections["boxes"], box, other, direction[0])
                and single_support(detections, ref, other, size) == best["index"]):
            yield pane
