"""仅供 run_sim 的下视回波故障注入。按任务遥测触发，保留实际按键和红点处理链。"""
import math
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


class DriftDropout(Dropouts):
    """在巡航中把局部估计与真值分开。相机、原始 VINS 和斜距仍取真实运动。"""

    def __init__(self):
        super().__init__()
        self.durations = {"patrol_transit": 2.}
        self.peak_tilt = self.max_bias = self.projection_error = 0.
        self.gap_tilt = self.recovery_tilt = 0.
        self.pending = None
        self.samples = 0
        from vb09.common.geom import quat_from_euler
        from vb09.perception.ground_clearance import GroundClearance, GroundClearanceConfig
        self.sensor = GroundClearance(GroundClearanceConfig(
            (0., 0., -.04), quat_from_euler(0., math.pi / 2, 0.)))

    def disturbance(self):
        if not self.until:
            return 0., 0., 0., 0.
        t = time.monotonic() - self.until + 2.
        # 有效局部 Z 在缺测时平滑漂高 50 cm。速度估计也受同一偏差的导数影响。
        phase = math.pi * min(1., max(0., (t - .15) / 1.45))
        bias = .25 * (1. - math.cos(phase))
        self.max_bias = max(self.max_bias, bias)
        # 模拟抵消阵风所需的额外倾斜。净平移仍由位置环决定。
        scale = min(1., t * 3., max(0., (7. - t) / 2.))
        return (bias, .25 * math.pi / 1.45 * math.sin(phase),
                scale * .14 * math.sin(3. * t), scale * .16 * math.sin(4. * t))

    def sense(self, k, stamp, q, clearance):
        down_cos = 1. - 2. * (q[0] ** 2 + q[1] ** 2)
        tilt = math.degrees(math.acos(down_cos))
        self.peak_tilt = max(self.peak_tilt, tilt)
        now = time.monotonic()
        if now < self.until:
            self.gap_tilt = max(self.gap_tilt, tilt)
        elif now < self.until + 4.:
            self.recovery_tilt = max(self.recovery_tilt, tilt)
        if k % 2 == 0:
            self.sensor.add_attitude(stamp, q)
        elif k % 4 == 1 and now >= self.until:
            # 50 Hz 斜距错开 100 Hz 姿态帧。量测延迟一拍送入观察器。
            self.pending = (stamp, clearance / down_cos - .04, clearance)
        if k % 4 == 2 and self.pending:
            ts, slant, truth = self.pending
            self.pending = None
            self.sensor.add_range(ts, slant)
            obs = self.sensor.snapshot(stamp)
            if obs.valid and self.until and time.monotonic() >= self.until:
                self.samples += 1
                self.projection_error = max(self.projection_error, abs(obs.clearance_m - truth))

    def verify(self, frames):
        wait = [r for r in frames if r["effective"]["mode"] == "LASER_WAIT"]
        fix = [r for r in frames if r["effective"]["mode"] == "LASER_RESTORE"]
        assert not self.durations and self.max_bias == .50 and wait and fix
        assert min(self.gap_tilt, self.recovery_tilt) > 9. and self.samples > 100 and self.projection_error < .015
        assert all(r["segment"] == "patrol_transit" and r["laser_hold"]["paused"] for r in wait + fix)
        assert len({tuple(r["effective"][k] for k in ("px", "py", "yaw")) for r in wait + fix}) == 1
        assert len({r["effective"]["pz"] for r in wait}) == 1
        assert all(all(r["effective"][k] is None for k in ("vx", "vy", "vz")) for r in wait)
        assert all(all(r["effective"][k] is None for k in ("vx", "vy", "pz")) for r in fix)
        assert len({r["laser_hold"]["target_m"] for r in wait + fix}) == 1
        start, end = [r["laser_hold"] for r in (fix[0], fix[-1])]
        assert -.56 < start["laser_minus_local_m"] < -.44 and abs(start["laser_minus_vins_m"]) < .10
        assert start["error_m"] > .40 and abs(end["error_m"]) <= .05 and end["ready"]
        assert abs(fix[-1]["ground_clearance"]["clearance_m"] - end["target_m"]) <= .05
        assert start["vz"] == 0. and all(abs(r["effective"]["vz"]) <= .15 for r in fix)
        assert frames[-1]["laser_hold"]["resumes"] == 1
        assert any(r["segment"] == "patrol_transit" and r["laser_hold"]["resumes"] == 1
                   and r["effective"]["mode"] == "LASER_VZ" for r in frames)
        print("断流 2 s · 局部 Z 偏差 +0.50 m · 峰值倾角 %.2f° · 最大投影误差 %.4f m · "
              "修正 %.2f s · 高度误差 %.3f → %.3f m" % (
                  self.peak_tilt, self.projection_error, fix[-1]["stamp"] - fix[0]["stamp"],
                  start["error_m"], end["error_m"]))
