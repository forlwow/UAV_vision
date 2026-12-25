"""远距交接的离线示例。由回放提供本机跟踪质量和距离判定，不输出运动指令。"""


class Handoff:
    """一次请求只选一扇窗。回到远距重选时新建任务，禁止沿用上一任务编号。"""

    def __init__(self, meta, ttl=1.0, max_gap=0.25, required=5):
        self.meta = meta.copy()
        self.stage = "WAIT_SEED"
        self.ttl, self.max_gap, self.required = ttl, max_gap, required
        self.last_frame = meta["t_cap"]
        self.last_update = meta["t_cap"]
        self.seed = None
        self.track_id = None
        self.hits = 0
        self.reason = ""

    def _stop(self, reason):
        self.stage, self.reason = "HOLD", reason

    def tick(self, now, far_ok):
        """不依赖回包的看门狗。far_ok 由我方独立判断是否仍在远距交接区。"""
        if self.stage == "HOLD":
            return
        if now < self.last_update:
            self._stop("clock_reset")
        elif self.stage != "LOCAL" and not far_ok:
            self._stop("handoff_incomplete")
        elif self.stage == "WAIT_SEED" and now - self.last_update > self.ttl:
            self._stop("seed_timeout")
        elif self.stage != "WAIT_SEED" and now - self.last_update > self.max_gap:
            self._stop("local_timeout")

    def select(self, reply, idx, now, far_ok, cached):
        """idx 由任务侧针对本次回包明确选定。收到列表不自动选最高分。"""
        if self.stage != "WAIT_SEED":
            return False
        self.tick(now, far_ok)
        if self.stage != "WAIT_SEED" or reply.get("meta") != self.meta:
            return False
        if not cached:
            self._stop("frame_evicted")
            return False
        items = reply["candidates"]  # 已通过 check.make_reply 的本地示例
        if type(idx) is not int or not 0 <= idx < len(items) or items[idx]["idx"] != idx:
            return False
        self.seed = items[idx]
        self.stage = "VERIFY"
        # 回放旧帧可用于把种子追到现在，交接计数从选定之后开始。
        self.last_frame = self.last_update = now
        return True

    def local(self, t_cap, now, track_id, ok, far_ok):
        """只计追到当前时刻后的独立新帧。ok 包含同窗关联、位姿与双目质量。"""
        self.tick(now, far_ok)
        if self.stage not in ("VERIFY", "LOCAL") or t_cap <= self.last_frame:
            return
        if not 0 <= now - t_cap <= self.max_gap:
            self._stop("bad_frame_time")
        elif not ok or track_id is None or (self.hits and track_id != self.track_id):
            self._stop("local_lost")
        else:
            self.track_id = track_id
            self.last_update, self.last_frame = now, t_cap
            self.hits += 1
            if self.hits >= self.required:
                self.stage = "LOCAL"
