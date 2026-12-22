# -*- coding: utf-8 -*-
"""TFmini 诊断记录 → flight 目录 tfmini_diag.jsonl（issue #39）。

2026-12-21 初版；2026-12-22 按 #40 评审重构：

1. **控制 / ROS 回调只做非阻塞入队**（`queue.Queue.put_nowait`，有界队列，满了计 `dropped`）。
   单一写线程（daemon）负责状态机统计与落盘（每行 flush）；慢写、写失败、退出收尾都不在
   控制 / 发布线程上做。遥测线程也会读 `snapshot()` → 同一观测被重复送入，本模块按
   `(stamp, valid, reason)` 去重（`deduped` 计数），并按时刻单调丢弃倒序样本（`out_of_order`）。

2. 两种“时长”分开记（别混）：
   * `sample_gap` / `sample_gap_max_s` = **相邻两个不同测距时间戳的间隔**（同一帧被反复读
     不算新样本；日志里只单写间隔 ≥ `SAMPLE_GAP_LOG_S` 的那些）；
   * `obs_end.invalid_duration_s` = **首次判无效 → 恢复** 的观测无效时长。
   * 未恢复就 close：不伪造 `obs_end`；summary 保留 `open_invalid=true`，并用同一时钟域里
     最后一条观测时刻结算下界 `open_invalid_lower_bound_s = 最后观测 t − 首次无效 t`。

记录（jsonl，每行一条，`kind` 区分）：
  header      表头
  diag        /diagnostics 快照（1 Hz）：t, stamp, status, raw_distance_cm, strength, age_s,
              frames, valid_frames, checksum_errors, discarded_backlogs, mode
  sample_gap  新的测距时间戳且间隔 ≥ SAMPLE_GAP_LOG_S：t, stamp, gap_s, valid, reason
  obs_begin   观测 有效→无效（或第一条就是无效）：t, valid, reason, age_s, stamp, slant_m, clearance_m
  obs_reason  无效期内 reason 变化（如 stale_range → stale_attitude）
  obs_end     无效→恢复：同上 + invalid_duration_s（首次无效 → 恢复）
  summary     收尾汇总：status_counts / obs_state_counts / invalid_episodes /
              invalid_total_s / longest_invalid_s（只算已结束的段）/ open_invalid /
              open_invalid_lower_bound_s / sample_stamps / sample_gap_max_s /
              sample_gaps_ge_threshold / last_sample_age_s / deduped / out_of_order / dropped

写入失败不影响飞行：入队不抛异常；打不开文件时所有接口为 no-op；close() 有上限等待，
写线程没写完的话由它自己在后台收尾，不卡控制。
"""

import json
import os
import queue
import threading
import time

DEFAULT_QUEUE_MAX = 512
SAMPLE_GAP_LOG_S = 0.10       # 新测距时间戳间隔 ≥ 这个值才单写一条 sample_gap（单位 s）


class _Writer(object):
    def __init__(self, path, maxsize=DEFAULT_QUEUE_MAX):
        self.path = path
        self.q = queue.Queue(maxsize=maxsize)
        self.closed = False                 # 入队端：不再接受
        self.closing = threading.Event()    # 告诉写线程：收尾
        self.fsync_req = threading.Event()
        self.lock = threading.Lock()
        self.dropped = 0
        self.err = None
        self.fh = None
        self.done = False
        self.summary_written = False
        # 统计（只在写线程里改）
        self.diag_records = 0
        self.status_counts = {}
        self.obs_state_counts = {}
        self.invalid_episodes = 0
        self.invalid_total_s = 0.0
        self.longest_invalid_s = 0.0
        self.invalid_since = None
        self.last_obs_t = None
        self.last_state = None
        self.last_dedup_key = None
        self.last_stamp = None
        self.sample_stamps = 0
        self.sample_gap_max_s = 0.0
        self.sample_gaps_logged = 0
        self.deduped = 0
        self.out_of_order = 0
        try:
            self.fh = open(path, "w", encoding="utf-8")
        except Exception as exc:
            self.err = str(exc)
            self.fh = None
            return
        self._write({"kind": "header", "t": round(time.time(), 3),
                     "file": os.path.basename(path),
                     "note": "diag=/diagnostics 1Hz; sample_gap=不同测距时间戳的间隔; "
                             "obs_*=观测有效/无效(首次无效->恢复); 全部由单一写线程落盘"})
        self.thread = threading.Thread(target=self._run, name="tfmini-diag-writer", daemon=True)
        self.thread.start()

    # ---------------- 入队（任何线程，非阻塞） ----------------
    def put(self, item):
        if self.closed:
            return
        try:
            self.q.put_nowait(item)
        except queue.Full:
            with self.lock:
                self.dropped += 1
        except Exception:
            pass

    def request_fsync(self):
        try:
            self.fsync_req.set()
        except Exception:
            pass

    # ---------------- 写线程 ----------------
    def _write(self, obj):
        fh = self.fh
        if fh is None:
            return
        try:
            if fh.closed:
                return
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
            fh.flush()
        except Exception:
            pass

    def _run(self):
        try:
            while True:
                try:
                    item = self.q.get(timeout=0.05)
                except queue.Empty:
                    if self.closing.is_set():
                        break
                    if self.fsync_req.is_set():
                        self._fsync_now()
                    continue
                try:
                    kind = item[0]
                    if kind == "diag":
                        self._process_diag(item[1])
                    elif kind == "obs":
                        self._process_obs(item[1])
                except Exception:
                    pass
                if self.closing.is_set() and self.q.empty():
                    break
            self._write_summary()
        finally:
            self._fsync_now()
            try:
                if self.fh is not None and not self.fh.closed:
                    self.fh.close()
            except Exception:
                pass
            self.done = True

    def _fsync_now(self):
        self.fsync_req.clear()
        try:
            if self.fh is not None and not self.fh.closed:
                self.fh.flush()
                os.fsync(self.fh.fileno())
        except Exception:
            pass

    def _process_diag(self, rec):
        self._write(dict(rec, kind="diag"))
        self.diag_records += 1
        status = rec.get("status")
        if status is not None:
            key = str(status)
            self.status_counts[key] = self.status_counts.get(key, 0) + 1

    def _process_obs(self, rec):
        t = float(rec["t"])
        valid = bool(rec["valid"])
        reason = rec.get("reason")
        stamp = rec.get("stamp")
        # 1) 同一时钟域 + 单调：倒序样本（并发读取拿到旧时刻）丢弃
        if self.last_obs_t is not None and t < self.last_obs_t - 1e-6:
            self.out_of_order += 1
            return
        if self.last_obs_t is None or t > self.last_obs_t:
            self.last_obs_t = t
        # 2) 去重：遥测线程 / 控制线程读同一帧 → 同样的 (stamp, valid, reason) 只算一次
        key = (stamp, valid, reason)
        if key == self.last_dedup_key:
            self.deduped += 1
            return
        self.last_dedup_key = key
        self.obs_state_counts[str(reason)] = self.obs_state_counts.get(str(reason), 0) + 1

        # 3) 「测距样本间隔」：只认**不同**的测距时间戳；同一帧重复读不算新样本
        if stamp is not None and (self.last_stamp is None or stamp > self.last_stamp):
            if self.last_stamp is not None:
                gap = stamp - self.last_stamp
                if gap > self.sample_gap_max_s:
                    self.sample_gap_max_s = gap
                if gap >= SAMPLE_GAP_LOG_S:
                    self.sample_gaps_logged += 1
                    self._write({"kind": "sample_gap", "t": round(t, 4),
                                 "stamp": round(float(stamp), 4), "gap_s": round(gap, 4),
                                 "valid": valid, "reason": reason})
            self.last_stamp = stamp
            self.sample_stamps += 1

        # 4) 「观测无效时长」：首次无效 → 恢复
        state = (valid, reason)
        prev = self.last_state
        self.last_state = state
        base = {"t": round(t, 4), "valid": valid, "reason": reason,
                "age_s": rec.get("age_s"), "stamp": stamp,
                "slant_m": rec.get("slant_m"), "clearance_m": rec.get("clearance_m")}
        if prev is None:
            if not valid:
                self.invalid_since = t
                self.invalid_episodes += 1
                self._write(dict(base, kind="obs_begin"))
        elif state != prev:
            if not valid:
                if prev[0]:                       # 有效 → 无效：新的一次失效段
                    self.invalid_since = t
                    self.invalid_episodes += 1
                    self._write(dict(base, kind="obs_begin"))
                else:                             # 无效期内 reason 变化
                    self._write(dict(base, kind="obs_reason"))
            else:                                 # 无效 → 恢复
                if self.invalid_since is not None:
                    duration = max(0.0, t - self.invalid_since)
                    self.invalid_total_s += duration
                    self.longest_invalid_s = max(self.longest_invalid_s, duration)
                    self.invalid_since = None
                    self._write(dict(base, kind="obs_end", invalid_duration_s=round(duration, 4)))

    def _write_summary(self):
        if self.summary_written:
            return
        self.summary_written = True
        last_t = self.last_obs_t
        open_ = self.invalid_since is not None
        lower = None
        if open_ and last_t is not None:
            # 未结束段：用同一时钟域里的最后观测时刻结算「下界」（不是恢复，不写 obs_end）
            lower = round(max(0.0, last_t - self.invalid_since), 4)
        rec = {
            "kind": "summary", "t": round(time.time(), 3),
            "diag_records": self.diag_records,
            "status_counts": dict(self.status_counts),
            "obs_state_counts": dict(self.obs_state_counts),
            "invalid_episodes": self.invalid_episodes,
            "invalid_total_s": round(self.invalid_total_s, 4),
            "longest_invalid_s": round(self.longest_invalid_s, 4),
            "open_invalid": open_,
            "open_invalid_lower_bound_s": lower,
            "sample_stamps": self.sample_stamps,
            "sample_gap_max_s": round(self.sample_gap_max_s, 4),
            "sample_gaps_ge_%.2fs" % SAMPLE_GAP_LOG_S: self.sample_gaps_logged,
            "last_sample_age_s": (round(last_t - self.last_stamp, 4)
                                  if (last_t is not None and self.last_stamp is not None) else None),
            "deduped": self.deduped,
            "out_of_order": self.out_of_order,
            "dropped": self.dropped,
        }
        self._write(rec)

    def close(self, timeout=2.0):
        self.closed = True
        self.closing.set()
        th = getattr(self, "thread", None)
        if th is not None and th.is_alive() and timeout and timeout > 0:
            th.join(timeout)          # 有上限：写线程卡住也不会把控制/收尾拖死


_W = None


def error():
    """最近一次打开失败的原因；正常为 None。"""
    return None if _W is None else _W.err


def init(path, maxsize=DEFAULT_QUEUE_MAX):
    """打开文件并起写线程（daemon）。失败只记 err、不抛异常，返回是否成功。"""
    global _W
    try:
        if _W is not None:
            _W.close(0.2)
    except Exception:
        pass
    try:
        w = _Writer(path, maxsize=maxsize)
    except Exception as exc:                 # 极端情况：构造都失败 → no-op
        w = _Writer.__new__(_Writer)
        w.err = str(exc)
        w.fh = None
    _W = w
    return w.fh is not None


def diag(record):
    """一条 /diagnostics 快照 → 非阻塞入队（写线程落盘）。"""
    w = _W
    if w is None or w.fh is None:
        return
    try:
        w.put(("diag", dict(record)))
    except Exception:
        pass


def observe(now, obs):
    """一条离地观测 → 非阻塞入队（写线程做状态机、去重、统计）。

    只做字段拷贝 + put_nowait：不写盘、不 flush、不拿锁（除满队列时递增 dropped）。
    """
    w = _W
    if w is None or w.fh is None:
        return
    try:
        w.put(("obs", {
            "t": float(now),
            "valid": bool(getattr(obs, "valid", False)),
            "reason": getattr(obs, "reason", None),
            "age_s": getattr(obs, "age_s", None),
            "stamp": getattr(obs, "stamp_s", None),
            "slant_m": getattr(obs, "slant_m", None),
            "clearance_m": getattr(obs, "clearance_m", None),
        }))
    except Exception:
        pass


def fsync():
    """随 fsync_all_logs 一起落盘（交给写线程做，不抢它的文件句柄）。"""
    w = _W
    if w is None or w.fh is None:
        return
    try:
        w.request_fsync()
    except Exception:
        pass


def close(timeout=2.0):
    """通知写线程写 summary + 收尾。最多等 timeout 秒（写线程慢就让它后台自己写完）。"""
    w = _W
    if w is None:
        return
    try:
        w.close(timeout)
    except Exception:
        pass
