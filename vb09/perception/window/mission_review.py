"""单窗复核的时间限制及投票。所有时间沿用曝光和控制时钟，不引入墙钟。"""
from typing import NamedTuple

import numpy as np

from .guidance import _VOTE_SPAN_S, _number, _same_plane, _vec
from .guidance_link import _range_only, _stop, compensate
from .mission_state import (MissionState, _CONFLICTS, _REJECT_FIT, _VALID_FIT,
                            _limited_evidence, plane_distance)


class ReviewLimits(NamedTuple):
    budget: float
    deadline: float
    extended: bool
    extra_wait: bool


def brake_window(host: MissionState, pose):
    """已有两次到位证据才可延长原地等待。原锁、位姿和近端几何逐拍重查。"""
    cfg, t = host.cfg, pose["t"]
    if host.stage != "APPROACH" or cfg.brake_recovery_s <= cfg.lost_timeout:
        return True
    lm = host.landmark
    if lm.corners_world is None or not lm.trusted() or not host._near_locked(pose):
        if host.brake_waiting:
            return False
        host._brake_until = None
        return True
    if not host.control.rechecking:
        until = host.last_seen + cfg.brake_recovery_s
        if host.control.control.settled >= 2 and lm.trusted(cfg.lost_timeout):
            host._brake_until = until
        elif host._brake_until is not None and until > host._brake_until:
            # 较新的普通观测替代了此前的到位证据，不能套用旧的等待期限。
            host._brake_until = None
    if host._brake_until is None:
        return True
    if t > host._brake_until + 1.e-9:
        if host.brake_waiting:
            return False
        host._brake_until = None
    elif not host.control.rechecking and t > host.last_seen + cfg.lost_timeout + 1.e-9:
        # 连续空拍也只能原地等，恢复时需要两张新图。
        return host.control.suspend()
    return True


def review_limits(host: MissionState, t, partial_first):
    """本拍的等待期限。需要刹停却无法暂停控制器时返回 None。"""
    cfg = host.cfg
    budget = host._evidence_timeout()
    deadline = host.last_seen + budget
    extended = (host.stage in ("PENDING", "APPROACH") and not host.brake_waiting
                and budget > cfg.lost_timeout and t > host.last_seen + cfg.lost_timeout + 1.e-8)
    if host.stage == "APPROACH":
        # 只延长冻结参照的比对时间。运动锁仍按原期限过期，复行必须有两张新图。
        host.control.review_deadline = deadline if extended else None
        if extended and not host.control.rechecking and not host.control.suspend():
            return None
    if host.control and host.control.rechecking:
        first = host.control.first_match_at
        if first is not None and not partial_first and first <= deadline + 1.e-8:
            # 即使下一拍无包也给首票一次完整复核窗口。原有几何参照仍须有效。
            deadline = max(deadline, first + _VOTE_SPAN_S)
        if host.review_until is not None:
            deadline = max(deadline, host.review_until)
    extra_wait = host.brake_waiting and t > deadline + 1.e-8
    if host.brake_waiting:
        # 首票不延长本轮刹停的固定截止时间。
        deadline = host._brake_until
    return ReviewLimits(budget, deadline, extended, extra_wait)


def approach_in_flight(host: MissionState, pose, frame, requests):
    """已刹停且仍在原锁内，仅等已提交的、上次歧义后且截止前的曝光。"""
    deadline = host.last_seen + host.cfg.lost_timeout
    if (host.stage != "APPROACH" or not host.control.rechecking or host.review_until is not None
            or host.control.first_match is not None or not host.control.control.lock_valid(pose["t"])
            or host.conflict_at is None or host.conflict_at <= host.last_seen
            or np.linalg.norm(pose["v"]) > .14 or pose["t"] > deadline + host.cfg.max_age_s + 1.e-9):
        return False
    # 只允许空拍或已经在屏幕上否决过的旧歧义继续原地等。旧歧义仍计失败。
    waiting = frame is None or (frame["via"] == "ambiguous" and frame["t"] <= host.conflict_at
                                and frame.get("fit_reason") not in _CONFLICTS + _REJECT_FIT)
    for seq, stamp in requests:
        if (host.conflict_at < stamp <= deadline + 1.e-9
                and 0. <= pose["t"] - stamp <= host.cfg.max_age_s + 1.e-9):
            if waiting and seq > host.last_packet[0] and stamp > host.last_packet[1]:
                return True
            if frame and frame["via"] == "yolo" and (seq, stamp) == (frame["seq"], frame["t"]):
                return True
    return False


def late_first(host: MissionState, pose, frame, in_flight):
    """截止前曝光的首张精解可在传输后原地验票，抵近还需有对应在途请求。"""
    deadline = host.last_seen + host._evidence_timeout()
    return ((host.stage == "DOCKED" or in_flight) and host.control.rechecking
            and host.control.first_match is None and host.review_until is None
            and host.control.control.lock_valid(pose["t"])
            and pose["t"] < deadline + _VOTE_SPAN_S
            and host.last_seen < frame["t"] <= deadline + 1.e-9
            and (host.conflict_at is None or frame["t"] > host.conflict_at)
            and host._boxed_fit(frame) and host.control.matches_identity(frame["obs"]))


def identity_pair(host: MissionState, pose, frame):
    """过期后两张新精解可证明曾见到同格。遇到更新的框歧义时只记身份，禁止重锁。"""
    link = host.control
    if (host.stage != "DOCKED" or not link.rechecking or not link.control.relocking
            or link.first_match is None or host.last_supported != link.first_capture
            or host.identity_capture != link.first_capture or not host._pair_support(frame)
            or not 0. < frame["t"] - link.first_capture <= _VOTE_SPAN_S
            or not 0. < pose["t"] - link.first_match_at <= _VOTE_SPAN_S
            or not host.last_seen < frame["t"] < pose["t"]
            or link.control.before_expiry(pose["t"], link.first_capture)):
        return False
    obs = frame["obs"]
    if not link.matches_identity(obs) or host.unsafe(obs):
        return False
    current = compensate(obs, pose)
    if not link.matches_identity(current):
        return False
    verified = link.control.verify_reference(current, link.first_match)
    if verified is None:
        return False
    fixed = host.landmark.fixed[1:]
    return all(_same_plane(*fixed, *ref) for ref in (link.first_match, verified))


def approach_second(host: MissionState, pose, previous, auxiliary, frame):
    """迟到首票后，同拍较旧实测只可否决，不替最新曝光投票或修改原锁。"""
    t = pose["t"]
    if np.linalg.norm(pose["v"]) > .14 or not host.control.control.lock_valid(t):
        return False
    if frame is None:
        return not auxiliary
    if frame["t"] <= host.last_seen + host.cfg.lost_timeout + 1.e-9 or not host._boxed_fit(frame):
        return False
    # 各自贴合首票仍可能落在相反的容差边界，同批新曝光也须彼此相容。
    center, normal = _vec(frame["obs"].get("center")), _vec(frame["obs"].get("normal"), True)
    if center is None or normal is None:
        return False
    peers = [(center, normal)]
    for item in auxiliary:
        if (not host._boxed_fit(item) or not previous[0] < item["seq"] < frame["seq"]
                or not previous[1] < item["t"] < frame["t"]
                or not 0. <= t - item["t"] <= host.cfg.max_age_s + 1.e-9
                or _number(item["obs"].get("t")) != item["t"]):
            return False
        obs = item["obs"]
        unsafe = host.unsafe(obs)
        if unsafe:
            raise ValueError(unsafe)
        if not host.control.matches_identity(obs):
            return False
        current = compensate(obs, pose)
        if not host.control.matches_identity(current):
            return False
        plane = host.control.control.verify_reference(current, host.control.first_match)
        if plane is None or not all(_same_plane(*peer, *plane) for peer in peers):
            return False
        peers.append(plane)
        previous = (item["seq"], item["t"])
    return True


def delayed_pair(host: MissionState, pose, previous, auxiliary, frame, deadline):
    """仅到位后，一批两张截止前曝光的双目证据可触发原地重锁，不投票。"""
    if (host.stage != "DOCKED" or not auxiliary or not frame or host.control.rechecking
            or not host.control.control.lock_valid(pose["t"])
            or pose["t"] > deadline + host.cfg.max_age_s + 1.e-9
            or any(f.get("via") in ("ambiguous", "tentative")
                   or f.get("fit_reason") in _CONFLICTS + _REJECT_FIT for f in auxiliary)):
        return False
    ref = host.control.control.identity[1]
    last = None
    for item in (auxiliary[-1], frame):
        obs = item.get("obs") or {}
        if (_limited_evidence(item) or item.get("via") != "yolo" or item.get("corner_source") != "stereo_lines"
                or item.get("fit_reason") != "collect" or not obs.get("seen")
                or obs.get("precise") or obs.get("center") is not None or obs.get("normal") is not None
                or type(item.get("seq")) is not int or _number(item.get("t")) is None
                or item["seq"] <= previous[0] or item["t"] <= max(host.last_seen, previous[1])
                or item["t"] > deadline + 1.e-9 or _number(obs.get("t")) != item["t"]
                or not 0. <= pose["t"] - item["t"] <= host.cfg.max_age_s + 1.e-9
                or not host._stereo_measurement(item) or not host.control.matches_identity(obs)
                or host.unsafe(obs)):
            return False
        point = host._stereo_point(obs)
        if np.linalg.norm(point - ref) > .15 or last is not None and np.linalg.norm(point - last) > .15:
            return False
        previous, last = (item["seq"], item["t"]), point
    return True


def auxiliary_seen(host: MissionState, pose, frame, auxiliary):
    """同拍中较早的同格实测只能补丢失时钟，不能覆盖新帧、复核、授权或驱动。"""
    pending = host.stage == "PENDING"
    if host.stage not in ("APPROACH", "PENDING", "DOCKED") or frame["via"] not in ("flow", "lost"):
        return
    if pending:
        if host.ready_point is None or host.conflict_at is not None:
            return
    elif host.control.rechecking or (host.stage == "DOCKED" and host.control.control.lock is None):
        return
    for other in reversed(auxiliary):
        if (not host._fresh(other, pose["t"]) or other["seq"] >= frame["seq"]
                or other["t"] >= frame["t"] or other["t"] <= host.confirmed
                or other["t"] - host.last_seen > host.cfg.lost_timeout + 1.e-8):
            continue
        if (other["via"] in ("ambiguous", "tentative") or other.get("partial_review")
                or (other.get("obs") or {}).get("identity_only")
                or other.get("fit_reason") in _CONFLICTS + _REJECT_FIT):
            return
        obs = other.get("obs")
        if (other["via"] != "yolo" or other.get("raw_quad") is None
                or not obs or not obs.get("seen") or _number(obs.get("z")) is None):
            continue
        unsafe = host.unsafe(obs)
        if unsafe:
            raise ValueError(unsafe)
        if obs.get("far_guide") or _range_only(obs):
            # 被新曝光覆盖的粗解没有延长原窗身份的权限。
            continue
        if pending:
            # 未启动时没有精解锁。只核对按 K 前的最后就绪位置，不把该包
            # 加入测距队列，也不延长 K 的硬时限。仍需更新的独立曝光启动。
            distance = plane_distance(obs)
            consistent = (other.get("fit_reason") in _VALID_FIT and host._matches_ready(obs)
                          and distance is not None and host.cfg.handoff_min_m <= distance <= host.cfg.handoff_max_m)
        else:
            if other.get("fit_reason") not in _VALID_FIT + ("few_matches",):
                return
            if host.stage == "DOCKED" and (other.get("fit_reason") != "fit" or not obs.get("precise")):
                return
            consistent = host.control.corroborates(obs, pose)
        if consistent:
            host.last_seen = max(host.last_seen, other["t"])
            host.last_identity = host.last_seen
        return


def can_vote(host: MissionState, frame, t, *, visible_pane, pending, limits):
    """只核对已有完整测量的投票资格，不改变交接或运动状态。"""
    obs, via = frame["obs"], frame["via"]
    identifiable = True
    if obs.get("far_guide"):
        identifiable = (visible_pane and host.stage == "APPROACH" and not host.brake_waiting
                        and frame["t"] > host.motion_after and frame["fit_reason"] == "fit"
                        and via == "yolo" and not frame.get("partial_review")
                        and not frame.get("weak_ambiguity") and not frame.get("stereo_only")
                        and host._matches_ready(obs, strict=False) and host._stereo_measurement(frame))
    if pending and identifiable and (limits.extended or host.control.coarse is None
                                     and host.control.confirmed_review is not None):
        # 超过基础期限或首步只获得方向时，不能靠过期位置自行运动。
        # 两次独立的完整双目还必须与当前画面一致。
        identifiable = (visible_pane and frame["t"] > host.motion_after and via == "yolo"
                        and not _limited_evidence(frame) and not frame.get("weak_ambiguity")
                        and host._stereo_measurement(frame))
    if host.brake_waiting and identifiable:
        identifiable = host._brake_evidence(frame, t)
        if limits.extra_wait or via == "stereo":
            # 仅在延时段或借用首票做双目跟踪时增加当前画面核验。常规时限内
            # 的两张带框精解仍按原规则核对，最新反证始终否决旧帧运动。
            identifiable = identifiable and visible_pane and frame["t"] > host.motion_after
    if (pending and host.stage == "DOCKED" and identifiable
            and host.control.first_match_at is not None
            and host.control.first_match_at > host.last_seen + host._evidence_timeout() + 1.e-8
            and (not visible_pane or frame["t"] <= host.last_seen + host._evidence_timeout() + 1.e-8)):
        # 迟到首票后，两个截止前的包不能共同恢复旧锁。还要当前屏幕可见，
        # 且第二张照片确实来自截止后。明确的几何冲突仍交给控制器否决。
        identifiable = False
    return identifiable


def wait_for_vote(host: MissionState, frame, t, *, via, identifiable, conflict, visible_conflict, budget):
    """复核中只返回停车命令。首票不能改写末次确认时间。"""
    cfg = host.cfg
    if frame:
        obs = frame["obs"]
        if host.reason == "recheck_once" and frame.get("partial_review"):
            host._partial_vote = host.control.first_capture
        # 仅近端刹停和到位悬停允许用零速等到固定截止，明确几何矛盾仍累计。
        # 稳定原窗只缺双目解时，允许零速等至固定期限。多格或几何反证仍计入失败。
        missing_range = (budget > cfg.lost_timeout and not visible_conflict
                         and via in ("yolo", "lost", "flow", "stereo")
                         and frame.get("fit_reason") in ("disparity_conflict", "no_quad", "few_matches"))
        count = (host.stage != "DOCKED" and not host.brake_waiting and not missing_range) or conflict
        host.failures = host.failures + 1 if count and host.reason != "recheck_once" else 0
        boxed_vote = (host.reason == "recheck_once" and via == "yolo" and identifiable
                      and not _limited_evidence(frame)
                      and obs.get("precise") and host.control.first_match_at == t)
        if (host.stage == "DOCKED" and boxed_vote and frame.get("corner_source") == "stereo_lines"
                and frame.get("stereo_only") is not True and host._stereo_measurement(frame)):
            # 首张 YOLO 支持的双目实测已通过冻结窗位核对，可证明下一张
            # 独立跟边的来源。只记曝光时刻，既不续锁也不延长身份时限。
            host.last_supported = frame["t"]
            host.identity_capture = frame["t"] if host._pair_support(frame) else None
        if boxed_vote and not host.brake_waiting and host.control.control.lock_valid(t):
            # 新歧义清空票数。保留已核实精解争取的原地等待时间，不能
            # 改写 last_seen 或续锁。再获首票也受原截止加一轮复核的硬上限。
            host.review_until = min(t, host.last_seen + host._evidence_timeout()) + _VOTE_SPAN_S
    if host.failures >= 3:
        return host.hold("ambiguous_target")
    host.reason = "recheck_once" if host.control.first_match is not None else "ambiguous_wait"
    return _stop(host.reason)
