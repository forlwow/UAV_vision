"""在单格的同一根窗棂上复测方向。只向临时拟合提供斜率，不移动跟踪角点。"""
from dataclasses import dataclass, replace

import numpy as np


_SIDES = ((0, 3), (1, 2), (0, 1), (3, 2))  # 左、右竖棂及上、下横棂


@dataclass(frozen=True)
class _Bar:
    delta: float     # 采用另一侧边方向时，两端横向坐标差的改变量，px
    width: float     # 同棂中部厚度，px
    sign: float      # 从窗心向外看，外侧梯度的极性
    inner: float     # 本侧实测方向与输入方向之差，px
    noise: float     # 另一侧边方向的不确定度，折算到全长的端点差，px


def _ridge(t, offsets, gradient, peak):
    """按行定位梯度峰。剔除离群点后两端仍须有实测，不能把一小段延长到整边。"""
    ix = np.arange(len(t))
    lo, mid, hi = (gradient[ix, peak+i] for i in (-1, 0, 1))
    valid = (mid >= 12.) & (mid > lo) & (mid >= hi)
    pos = offsets[ix, peak] + .5*(hi-lo) / np.maximum(2.*mid-lo-hi, 1.e-6)
    design = np.column_stack((np.ones_like(t), t))
    for radius in (1.2, .75, .55, None):
        if (valid.sum() < .60*len(t) or t[valid].min() > -.30 or t[valid].max() < .30):
            return None
        center, delta = np.linalg.lstsq(design[valid], pos[valid], rcond=None)[0]
        residual = pos - center - t*delta
        if radius is not None:
            valid &= abs(residual) <= radius
    # 相邻像素有相关性。按每两行一次独立采样估算，并给量化误差留底。
    spread = np.linalg.norm(t[valid]-t[valid].mean())
    noise = np.sqrt(2.) * max(.10, float(residual[valid].std())) / spread
    return center, delta, noise, valid


def _measure(image, q, side, radius):
    """横棂转置后和竖棂共用采样器。所有位置都相对原四角连线，从玻璃指向框外。"""
    if side >= 2:
        image, q = image.T, q[:, ::-1]
    a, b = q[list(_SIDES[side])]
    c, d = q[list(_SIDES[side ^ 1])]
    length = b[1]-a[1]
    if min(length, d[1]-c[1]) < 20. or radius < 6:
        return None
    mid = .5*(a+b)
    sign = 2*(side % 2)-1
    y = np.arange(round(a[1]+.08*length), round(b[1]-.08*length))
    t = (y-a[1])/length - .5
    predicted = mid[0] + (b[0]-a[0])*t
    x = np.rint(predicted).astype(int)[:, None] + sign*np.arange(-7, radius+3)
    if y.min() < 0 or y.max() >= image.shape[0] or x.min() < 0 or x.max() >= image.shape[1]:
        return None
    values = image[y[:, None], x].astype(float)
    gradient = values[:, 2:] - values[:, :-2]
    offsets = sign*(x[:, 1:-1]-predicted[:, None])
    # 两个梯度必须极性相反。先找距离原边至少 4 px 的外侧，再独立回测内侧。
    peak = 10 + np.abs(gradient[:, 10:-1]).argmax(axis=1)
    strength = gradient[np.arange(len(y)), peak]
    polarity = np.sign(np.sign(strength[abs(strength) >= 12.]).sum())
    outer = _ridge(t, offsets, polarity*gradient, peak)
    if outer is None:
        return None
    near = 1 + (-polarity*gradient[:, 1:11]).argmax(axis=1)
    inner = _ridge(t, offsets, -polarity*gradient, near)
    if inner is None or abs(inner[0]) > 1.6 or (inner[3] & outer[3]).mean() < .50:
        return None
    width = outer[0]-inner[0]
    if width < 3.5 or abs(outer[1]-inner[1]) > .35*width:
        return None
    # 若中间还有长边，就不能证明内外两条线属于同一根窗棂。
    # 斜面倒角在同一跳变旁还可能产生一对相邻峰，只检查两侧过渡区之间。
    inset = max(2., min(3.5, .30*width))
    between = ((offsets > inner[0]+inner[1]*t[:, None]+inset)
               & (offsets < outer[0]+outer[1]*t[:, None]-inset))
    if np.mean(np.any(between & (abs(gradient) >= 15.), axis=1)) > .35:
        return None
    # 平行实边在透视图里指向同一消失点。在过原中点的横截面上，按截距
    # 线性插值斜率。斜视时直接照搬外沿斜率会引入与窗棂厚度相关的偏角。
    opposite_slope = (d[0]-c[0]) / (d[1]-c[1])
    span = sign*(mid[0]-c[0]-opposite_slope*(mid[1]-c[1]))
    if span < 4.*width:
        return None
    outer_step = b[0]-a[0] + sign*outer[1]
    step = opposite_slope*length + (outer_step-opposite_slope*length)*span/(span+outer[0])
    return _Bar(step-(b[0]-a[0]), width, polarity, sign*inner[1], outer[2])


def _gravity_error(q, down, camera):
    f, cx, cy = camera[2:5]
    edges = q[[3, 2]]-q[:2]
    mid = q[:2]+.5*edges-[cx, cy]
    along = f*down[:2] - mid*down[2]
    if np.min(along[:, 1]) <= .2*f:
        return np.full(2, np.inf)
    return edges[:, 0]-edges[:, 1]*along[:, 0]/along[:, 1]


def measure_bars(view, right, gray, peer, camera, cfg):
    """逐棂复测两目。没有通过双目互检的角不得由另一侧梯度恢复视差。"""
    if view.peer_dx is None or gray is None or peer is None:
        return None
    quads = (view.uv, np.asarray(right, float))
    radius = int(min(.25*np.ptp(view.uv, axis=0).min(), .05*camera[2]))
    gravity = np.array([_gravity_error(q, view.rotation[1], camera) for q in quads])
    bars = []
    for side, ends in enumerate(_SIDES):
        pair = [_measure(im, q, side, radius) for im, q in zip((gray, peer), quads)]
        bars.append(None)
        a, b = pair
        if (a is None or b is None or a.sign != b.sign
                or abs(a.width-b.width) > min(1., cfg.max_disp_residual_px)):
            continue
        axis = side // 2
        step = np.array([q[ends[1], axis]-q[ends[0], axis] for q in quads])
        delta = np.array([a.delta, b.delta])
        if (np.ptp(step+delta) > min(1., cfg.max_reprojection_px)
                or np.max(abs(delta)) > 2.*min(2.5, cfg.max_reprojection_px)):
            continue
        # 方向传回内沿后，原来支持立体测量的交点仍须满足行差与视差互检。
        shift = np.array([-.5, .5])*(a.delta-b.delta)
        if axis == 0:
            dx = view.peer_dx.copy()
            dx[list(ends)] += shift
            if (np.nanmin(dx) < cfg.min_disp_px
                    or np.nanmax(abs(dx-view.disp)) > min(.8, cfg.max_disp_residual_px)):
                continue
        else:
            dy = (view.uv-quads[1])[list(ends), 1] + shift
            if np.max(abs(dy)) > min(1., cfg.max_y_px):
                continue
        # 竖棂只允许一边偏离重力。若另一边也偏离，可能是真倾斜或相机姿态有误。
        if axis == 0:
            residual = abs(gravity[:, side]+delta)
            if max(abs(gravity[:, side ^ 1]).max(), residual.max()) > min(.9, cfg.max_reprojection_px):
                continue
            better = abs(gravity[:, side])-residual
        else:
            # 横棂无竖直先验，要求内侧独立复测与外侧方向同时否定原斜率。
            inner = np.array([a.inner, b.inner])
            better = abs(inner)-abs(inner-delta)
        noise = max(a.noise, b.noise)
        vote = np.min(better) > max(.35, 2.*noise) and delta[0]*delta[1] > 0.
        bars[-1] = (delta, vote, .5*(a.width+b.width)/np.ptp(view.uv, axis=0).min())
    return tuple(bars)


def bar_candidates(views, cfg, *, vertical):
    """两目多次看到同棂，且重复检出同方向的偏斜才试算。原始 View 始终保留。"""
    for side in ((0, 1) if vertical else (2, 3)):
        samples = [(i, v.bar_edges[side]) for i, v in enumerate(views)
                   if v.bar_edges and v.bar_edges[side] is not None]
        if (len(samples) < max(cfg.min_hits, .5*len(views)) or samples[-1][0] != len(views)-1
                or views[-1].stamp-views[samples[0][0]].stamp + 1.e-9 < cfg.min_fit_span_s):
            continue
        width = np.array([sample[2] for _, sample in samples])
        votes = [delta for _, (delta, vote, _) in samples if vote]
        needed = 2.*len(samples)/3. if vertical else .25*len(views)
        if (len(votes) < max(3, needed) or np.ptp(np.sign(votes)) != 0.
                or np.max(width) > 1.35*np.min(width)):
            continue
        trial = list(views)
        ends = list(_SIDES[side])
        for i, (delta, vote, _) in samples:
            if not vote and (not vertical or np.min(delta*votes[0]) <= 0.):
                continue
            v = views[i]
            uv, rows = v.uv.copy(), v.peer_y.copy()
            uv[ends, side//2] += np.array([-.5, .5])*delta[0]
            if not vertical:
                rows[ends] += np.array([-.5, .5])*delta[1]
            trial[i] = replace(v, uv=uv, peer_y=rows)
        yield trial, dict(edge=("left", "right", "top", "bottom")[side],
                          paired_frames=len(samples), direction_votes=len(votes),
                          slope_change_px=float(np.median(votes)))
