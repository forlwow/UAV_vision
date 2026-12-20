"""仅供 run_sim 的下视回波故障注入。按任务遥测触发，保留实际按键和红点处理链。"""
import os
import time
from itertools import groupby


class Dropouts:
    def __init__(self, timeout=False):
        self.timeout = timeout
        self.durations = ({"patrol_transit": 5.} if timeout else
                          {"manual": 1., "patrol_transit": 2., "patrol_scan": 1.,
                           "patrol_review": 1.3, "hold": 2.})
        self.starts = {}
        self.until = 0.
        self.false_until = 0.
        self.stale_yes = False

    def operator(self, data, scene, veh):
        now = time.monotonic()
        latest = (data.get("height_protection") or {}).get("latest") or {}
        laser = latest.get("laser_hold") or {}
        seg = latest.get("segment")
        sector = (data.get("patrol") or {}).get("sector_index")
        if (seg in self.durations and laser.get("reason") == "正常"
                and (seg not in ("patrol_scan", "patrol_review") or sector == 2)):
            start = self.starts.setdefault(seg, now)
            delay = .50 if seg in ("patrol_transit", "hold") else .12
            if now - start >= delay:
                self.until = now + self.durations.pop(seg)
                # 手动段断流后先给出持续时间长于稳定窗口的错误平台，不能仅凭读数稳定放行。
                if seg == "manual":
                    self.false_until = self.until + .8
                print("模拟回波中断", seg, "扇区", sector)
        if now < self.until or laser.get("paused"):
            # 等恢复并重新得到授权提示再输入。中途故意发送旧确认，必须失效。
            if seg == "patrol_review" and laser.get("paused") and not self.stale_yes:
                os.write(scene.tty, b"y\n")
                self.stale_yes = True
            scene.last_state = None
            return
        scene.operator(data, veh)

    def verify(self, frames):
        assert not self.durations, self.durations
        waits = []
        for paused, group in groupby(frames, key=lambda r: r["effective"]["mode"] == "LASER_WAIT"):
            if not paused:
                continue
            rows = list(group)
            hold = [r["effective"] for r in rows]
            assert len({(m["px"], m["py"], m["pz"], m["yaw"]) for m in hold}) == 1
            assert all(m["pz"] is not None and m["vx"] is m["vy"] is m["vz"] is None for m in hold)
            waits.append((rows[0]["segment"], round(rows[-1]["stamp"] - rows[0]["stamp"], 2)))
        print("断流局部位置接管时长", waits)
        if self.timeout:
            assert len(waits) == 1 and waits[0][0] == "patrol_transit" and 2.8 < waits[0][1] < 3.2
            assert any(r["decision"]["state"] == "fault" and r["decision"]["reason"] == "range_stale_range"
                       for r in frames)
            assert all(r["laser_hold"]["resumes"] == 0 for r in frames)
            return
        assert [seg for seg, _ in waits] == ["manual", "patrol_transit", "patrol_scan", "patrol_review", "hold"]
        assert all(delay >= low for (_, delay), low in zip(waits, (2.2, 2.4, 1.4, 1.7, 2.4)))
        assert any(r["laser_hold"]["reason"] == "激光与局部高度变化不一致" for r in frames)
        assert self.stale_yes and frames[-1]["laser_hold"]["resumes"] == 5
        assert any(r["decision"]["state"] == "range_wait" for r in frames)
        review = [r for r in frames if r["segment"] == "patrol_review" and r["laser_hold"]["resumes"] == 4]
        assert review and review[-1]["stamp"] - review[0]["stamp"] > .4, "旧确认未作废"
        dock = [r for r in frames if r["segment"] == "hold"]
        assert dock[-1]["stamp"] - dock[0]["stamp"] > 6.3 + waits[-1][1], "停靠暂停计入作业时间"
