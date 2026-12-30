"""独立窗户停靠步骤。主线程不等待相机、推理、网络或磁盘。"""
import math
import time

import rospy

from vb09.flight import config as C
from vb09.flight.ctx import F
from vb09.flight.window_link import target
from .base import Step, StepFail


class WindowStep(Step):
    name = "window"
    vel_lim = "pre"

    def run(self, ctx, lock):
        link = F.window
        ctx.back_ok = True
        ctx.set_seg("window", "搜索中。画面点选后等 READY；M、空格、移动键随时回手动")
        link.reset(start=True)
        point = ctx.pos()
        ctx.yaw_sp = F.tele.yaw_measured()
        ctx.hold(point)
        deadline = link.task_deadline or time.monotonic() + C.WINDOW_TASK_TIMEOUT
        link.task_deadline = None
        lost = arrived = None
        stage = None
        moving = False
        try:
            while True:
                dt = ctx.tick()
                clock = time.monotonic()
                now = rospy.Time.now().to_sec()
                link.heartbeat(now)
                row = link.fresh(now)
                if clock >= deadline:
                    raise StepFail("窗户任务超时")
                if row is None:
                    arrived = None
                    link.key_at = None
                    lost = lost or clock
                    if clock - lost > 1.2:
                        raise StepFail("窗户图传、位姿或授权超时")
                else:
                    lost = None
                    if stage != row["stage"]:
                        link.key_at = None
                        stage = row["stage"]
                        rospy.logwarn("[窗户] %s %s 垂距 %s %s", stage, row["reason"], row.get("plane_m"),
                                      "确认目标后 K 回车" if stage == "READY" else "")
                    elif stage == "READY":
                        link.operator(now, ctx.flags, ctx.nkeys)
                        if link.grant:
                            link.heartbeat(now)
                            row = None
                    if stage in ("HOLD", "MANUAL"):
                        raise StepFail("窗户退出 " + row["reason"])
                    if stage == "DOCKED" and row.get("lock_valid") is True and link.grant:
                        arrived = arrived or clock
                        if clock - arrived >= C.GATE_DOCK_HOLD_S:
                            ctx.again("窗户保持结束")
                            return
                    else:
                        arrived = None
                if row and row.get("plane_m") is not None and row["plane_m"] <= 3.:
                    raise StepFail("窗面进入保护距离")
                if (row and link.grant and row.get("plane_m") is not None and stage in ("APPROACH", "DOCKED")
                        and (any(row["v"]) or row["yaw_rate"])):
                    current = ctx.pos()
                    try:
                        point, ctx.yaw_sp = target(point, ctx.yaw_sp, row, dt, current, F.tele.yaw_measured())
                    except ValueError as exc:
                        raise StepFail(str(exc))
                    for x, y, z in (point, current):
                        if (not C.GATE_Z_MIN_DZ <= z - ctx.origin[2] <= C.GATE_Z_MAX_DZ
                                or math.hypot(x-ctx.origin[0], y-ctx.origin[1]) > C.GATE_XY_MAX):
                            raise StepFail("超出窗户抵近范围")
                    moving = True
                elif moving:
                    point = ctx.pos()
                    ctx.yaw_sp = F.tele.yaw_measured()
                    moving = False
                ctx.hold(point)
        finally:
            ctx.yaw_sp = F.tele.yaw_measured()
            ctx.hold(ctx.pos())
            link.reset()
            link.heartbeat(rospy.Time.now().to_sec())
