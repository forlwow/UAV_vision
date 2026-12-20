# -*- coding: utf-8 -*-
"""巡逻预览与原档案的隔离检查。python3 tools/patrol_preview_check.py"""
import copy
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flight_monitor import Handler
from sim.patrol_rehearsal import TERRAINS, load_route, rehearse

SCRIPT = str(ROOT / "stage14_mission.py")
REHEARSAL = str(ROOT / "sim" / "patrol_rehearsal.py")
KNOBS = {"target": "红点", "mode": "停靠"}
PLAN = {
    "version": 1,
    "site_yaw_enu_deg": 90,
    "waypoints": [
        {"id": "P#1", "x_m": 3, "y_m": 4, "z_m": 1.5},
        {"id": "P2", "x_m": 3, "y_m": 4, "z_m": 2, "scan_step_deg": 90},
    ],
}


class PatrolPreviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="patrol preview ")
        cls.addClassCleanup(tmp.cleanup)
        cls.sites = Path(tmp.name)
        cls.launcher = cls.sites / "fly.sh"
        args = SimpleNamespace(sites_dir=str(cls.sites), task="gate", script=SCRIPT, launcher_max_age=60,
                               scripts={"gate": SCRIPT}, launcher=str(cls.launcher))
        handler = type("PreviewHandler", (Handler,), {"args": args})
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.addClassCleanup(server.server_close)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        cls.addClassCleanup(server.shutdown)
        cls.url = f"http://127.0.0.1:{server.server_port}"

    def setUp(self):
        self.launcher.unlink(missing_ok=True)
        temp_dir = self.sites / "临时档案"
        patcher = patch("vb09.monitor.launcher.TEMP_DIR", str(temp_dir))
        patcher.start()
        self.addCleanup(patcher.stop)

    def request(self, path, body=None):
        request = Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=10) as response:
                return response.status, json.load(response)
        except HTTPError as response:
            with response:
                return response.status, json.load(response)

    def terminal(self, name, *args):
        command = [sys.executable, SCRIPT, "--sites-dir", str(self.sites), "--site", name, "--json", *args]
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        self.assertTrue(result.stdout, result.stderr)
        return result.returncode, json.loads(result.stdout)

    def test_off_ignores_unused_plan(self):
        original = "target = 红点\nmode = 停靠\ndash_v = 9.9\n"
        path = self.sites / "off.conf"
        path.write_text(original, encoding="utf-8")
        before = self.terminal("off", "--dry-run")
        path.write_text(original + "patrol_enabled = false\npatrol_plan = {invalid\n", encoding="utf-8")
        self.assertEqual(self.terminal("off", "--dry-run"), before)
        _, site = self.request("/api/site?name=off")
        self.assertEqual(site["knobs"]["patrol_plan"], "{invalid")
        _, result = self.request("/api/preview", {"knobs": site["knobs"]})
        self.assertTrue(result["ok"], result)
        self.assertNotIn("patrol", result["derived"])
        code, copied = self.request("/api/save", {"name": "off_copy", "knobs": site["knobs"]})
        self.assertEqual(code, 200, copied)
        self.assertIn("command", copied)
        _, reloaded = self.request("/api/site?name=off_copy")
        self.assertEqual(reloaded["knobs"], site["knobs"])

    def test_preview_save_and_reload_share_profile(self):
        body = {"name": "route", "knobs": KNOBS, "patrol": {"enabled": True, "plan": PLAN}}
        _, preview = self.request("/api/preview", body)
        self.assertTrue(preview["ok"], preview)
        route = preview["derived"]["patrol"]
        self.assertEqual(route["heading_reference"], "site")
        self.assertEqual(route["site_yaw_enu_deg"], 90)
        self.assertEqual([p["id"] for p in route["outbound"]], ["A", "P#1", "P2"])
        self.assertEqual(route["return_route"], [])
        self.assertEqual(route["landing_policy"], "land_in_place")
        self.assertEqual(route["distance_m"], 5.5)
        self.assertEqual(route["max_radius_m"], 5)
        self.assertIs(route["terrain_clearance_checked"], False)
        self.assertEqual([p["scan_step_deg"] for p in route["waypoints"]], [45, 90])
        code, saved = self.request("/api/save", body)
        self.assertEqual(code, 200, saved)
        self.assertTrue(saved["patrol_enabled"])
        self.assertNotIn("command", saved)
        checked = subprocess.run(saved["dry_run_command"], shell=True, capture_output=True, text=True, timeout=10)
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertIn("总航程 5.50 m", checked.stdout)
        self.assertIn("终点原地降落", checked.stdout)
        self.assertIn("离地净空待评估", checked.stdout)
        _, listing = self.request("/api/sites")
        self.assertTrue(next(x for x in listing["sites"] if x["name"] == "route")["patrol_enabled"])
        _, saved_site = self.request("/api/site?name=route")
        self.assertEqual(json.loads(saved_site["knobs"]["patrol_plan"]), PLAN)
        _, from_loaded = self.request("/api/preview", {"knobs": saved_site["knobs"]})
        self.assertEqual(from_loaded["derived"]["patrol"], route)
        rc, from_terminal = self.terminal("route", "--dry-run")
        self.assertEqual(rc, 0)
        self.assertEqual(from_terminal["derived"]["patrol"], route)

    def test_independent_laser_stages_round_trip_to_live_dry_run(self):
        _, schema = self.request("/api/schema")
        fields = {k["key"]: k for k in schema["knobs"]}
        stages = dict(agl_takeoff="局部 Z", agl_manual="局部 Z", agl_patrol="激光定高",
                      agl_dock="局部 Z", agl_landing="激光辅助")
        for k, setting in stages.items():
            self.assertEqual(fields[k]["default"], "沿用预设")
            self.assertIn(setting, fields[k]["choices"])
        knobs = dict(KNOBS, **stages, agl_primary="全局", agl_recovery="自动续飞",
                     agl_wait_s="4.5", agl_reacquire_s="0.7", agl_loss="转手动")
        plan = dict(PLAN, heading_reference="takeoff_heading")
        body = {"name": "laser_split", "knobs": knobs, "patrol": {"enabled": True, "plan": plan}}
        _, preview = self.request("/api/preview", body)
        self.assertTrue(preview["launcher_ok"], preview)
        effective = preview["derived"]["height_protection"]
        self.assertEqual({k: effective[k] for k in stages}, stages)
        self.assertEqual((effective["agl_wait_s"], effective["agl_reacquire_s"]), (4.5, .7))
        code, saved = self.request("/api/save", dict(body, launcher=True))
        self.assertEqual(code, 200, saved)
        _, site = self.request("/api/site?name=laser_split")
        self.assertEqual(site["knobs"]["agl_loss"], "转手动")
        code, checked = self.terminal("laser_split", "--patrol-live", "--dry-run")
        self.assertEqual(code, 0, checked)
        self.assertEqual(checked["derived"]["height_protection"], effective)

    def test_takeoff_heading_preview_and_rehearsal_need_no_enu_bearing(self):
        plan = dict(PLAN, heading_reference="takeoff_heading")
        del plan["site_yaw_enu_deg"]
        body = {"name": "relative_route", "knobs": KNOBS, "patrol": {"enabled": True, "plan": plan}}
        _, preview = self.request("/api/preview", body)
        self.assertTrue(preview["ok"], preview)
        route = preview["derived"]["patrol"]
        self.assertEqual(route["heading_reference"], "takeoff_heading")
        self.assertIsNone(route["site_yaw_enu_deg"])
        self.assertEqual(route["distance_m"], 5.5)

        self.assertTrue(preview["launcher_ok"], preview)
        code, saved = self.request("/api/save", body)
        self.assertEqual(code, 200, saved)
        self.assertTrue(saved["patrol_enabled"])
        _, site = self.request("/api/site?name=relative_route")
        self.assertEqual(json.loads(site["knobs"]["patrol_plan"]), plan)
        self.assertEqual(load_route("relative_route", self.sites), route)
        self.assertEqual(rehearse(route, TERRAINS["flat"])["result"], "landed")

    def test_multileg_profiles_preserve_waypoint_heights(self):
        # 构造相对起飞点的高度剖面，分别检查水平折线和有升降的连续航段。
        for label, second_height, expected_distance in [("level", 1.5, 7), ("changing", 2.0, 7.0413812651)]:
            with self.subTest(profile=label):
                plan = copy.deepcopy(PLAN)
                plan["waypoints"][0].update(x_m=3, y_m=0, z_m=second_height)
                plan["waypoints"][1].update(x_m=3, y_m=4, z_m=second_height)
                _, result = self.request("/api/preview", {
                    "knobs": KNOBS, "patrol": {"enabled": True, "plan": plan},
                })
                self.assertTrue(result["ok"], result)
                route = result["derived"]["patrol"]
                self.assertEqual([p["z_m"] for p in route["outbound"]], [1.5, second_height, second_height])
                self.assertEqual(route["return_route"], [])
                self.assertAlmostEqual(route["distance_m"], expected_distance, places=6)
                self.assertIs(route["terrain_clearance_checked"], False)

    def test_field_heading_profile_cannot_enter_launch_paths(self):
        body = {"name": "blocked", "knobs": KNOBS, "patrol": {"enabled": True, "plan": PLAN}}
        _, preview = self.request("/api/preview", body)
        self.assertTrue(preview["ok"])
        self.assertFalse(preview["launcher_ok"])
        self.assertIn("机头方向", " ".join(preview["launcher_errors"]))
        code, _ = self.request("/api/save", dict(body, launcher=True))
        self.assertEqual(code, 422)
        self.assertFalse((self.sites / "blocked.conf").exists())
        self.assertEqual(self.request("/api/launcher_temp", body)[0], 422)
        self.assertEqual(self.request("/api/save", body)[0], 200)
        self.assertEqual(self.request("/api/launcher", {"name": "blocked"})[0], 422)
        self.assertFalse(self.launcher.exists())
        code, result = self.terminal("blocked")
        self.assertEqual(code, 1)
        self.assertIn("--dry-run", " ".join(result["errors"]))

    def test_launcher_passes_checked_patrol_mode_through_all_entry_points(self):
        plan = {**PLAN, "heading_reference": "takeoff_heading"}
        body = {"name": "巡逻验证", "knobs": KNOBS, "patrol": {"enabled": True, "plan": plan}}
        cases = (
            ("/api/save", dict(body, launcher=True), "巡逻验证", True),
            ("/api/launcher", {"name": body["name"]}, "巡逻验证", True),
            ("/api/launcher_temp", body, "临时配置", True),
            ("/api/launcher", {"name": "临时配置", "temp": True}, "临时配置", True),
            ("/api/launcher_temp", {"knobs": KNOBS}, "临时配置", False),
        )
        # Substitute the interpreter so running the generated shell script only captures argv.
        with tempfile.TemporaryDirectory() as directory:
            interpreter = Path(directory) / "python3"
            interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
            interpreter.chmod(0o755)
            for endpoint, payload, site, patrol_live in cases:
                with self.subTest(endpoint=endpoint, site=site, patrol_live=patrol_live):
                    code, result = self.request(endpoint, payload)
                    self.assertEqual(code, 200, result)
                    self.assertIs(result["launcher"]["patrol_live"], patrol_live)
                    _, status = self.request("/api/launcher")
                    self.assertIs(status["patrol_live"], patrol_live)
                    process = subprocess.run(
                        ["bash", str(self.launcher)], capture_output=True, text=True, timeout=10,
                        env={**os.environ, "PATH": directory + os.pathsep + os.environ["PATH"]},
                    )
                    self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                    argv = process.stdout.splitlines()
                    self.assertEqual(argv[argv.index("--site") + 1], site)
                    self.assertEqual("--patrol-live" in argv, patrol_live)

    def test_live_flag_validates_enabled_route_without_reaching_ros(self):
        plan = {**PLAN, "heading_reference": "takeoff_heading"}
        body = {"name": "live_route", "knobs": KNOBS, "patrol": {"enabled": True, "plan": plan}}
        code, saved = self.request("/api/save", body)
        self.assertEqual(code, 200)
        checked = subprocess.run(saved["patrol_check_command"], shell=True, capture_output=True, text=True, timeout=10)
        self.assertEqual(checked.returncode, 0, checked.stdout)
        self.assertIn("原位等待终端确认", checked.stdout)
        self.assertIn("确认后直接进入停靠模式", checked.stdout)
        code, result = self.terminal("live_route", "--patrol-live", "--dry-run", "--set", "VISION_LOST_ENABLE=False")
        self.assertEqual(code, 1)
        self.assertIn("VISION_LOST_ENABLE", " ".join(result["errors"]))
        process = subprocess.run([sys.executable, SCRIPT, "--sites-dir", str(self.sites),
                                  "--site", "live_route", "--patrol-live"],
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
        self.assertEqual(process.returncode, 1)
        self.assertIn("stdin 不是终端", process.stdout)

    def test_patrol_supports_dash_and_shadow_modes_and_launchers(self):
        plan = {**PLAN, "heading_reference": "takeoff_heading"}
        del plan["site_yaw_enu_deg"]
        for mode_label, expected_mode in (("冲刺", "dash"), ("影子", "shadow"), ("停靠", "dock")):
            with self.subTest(mode=mode_label):
                knobs = {"target": "红点", "mode": mode_label, "d_back": 4.0}
                body = {"name": f"patrol_{expected_mode}", "knobs": knobs,
                        "patrol": {"enabled": True, "plan": plan}}
                _, preview = self.request("/api/preview", body)
                self.assertTrue(preview["ok"], preview)
                self.assertTrue(preview["launcher_ok"], preview)
                self.assertEqual(preview["derived"]["patrol"]["next_mode"], expected_mode)
                code, saved = self.request("/api/save", dict(body, launcher=True))
                self.assertEqual(code, 200, saved)
                self.assertIs(saved["launcher"]["patrol_live"], True)
        # 目标为环时仍不允许巡逻
        _, bad = self.request("/api/preview", {
            "knobs": {"target": "环", "mode": "冲刺", "d_back": 4.0},
            "patrol": {"enabled": True, "plan": plan},
        })
        self.assertFalse(bad["ok"])
        self.assertIn("红点", " ".join(bad["errors"]))

    def test_live_flag_requires_supported_reference_and_enabled_route(self):
        cases = (
            ("live_site", {"enabled": True, "plan": PLAN}, "机头方向"),
            ("live_disabled", {"enabled": False, "plan": PLAN}, "需要现场档案启用巡逻"),
        )
        for name, data, expected_error in cases:
            with self.subTest(name=name):
                self.assertEqual(self.request("/api/save", {"name": name, "knobs": KNOBS, "patrol": data})[0], 200)
                code, result = self.terminal(name, "--patrol-live", "--dry-run")
                self.assertEqual(code, 1)
                self.assertIn(expected_error, " ".join(result["errors"]))

    def test_invalid_plan_reports_field(self):
        for key, value in [("x_m", 12), ("id", "P#1"), ("z_m", 0.1), ("scan_step_deg", 60)]:
            with self.subTest(key=key):
                plan = copy.deepcopy(PLAN)
                plan["waypoints"][1][key] = value
                _, result = self.request("/api/preview", {
                    "knobs": KNOBS, "patrol": {"enabled": True, "plan": plan},
                })
                self.assertFalse(result["ok"])
                self.assertIn("waypoints[2]", " ".join(result["errors"]))

    def test_enabled_draft_requires_bearing_and_waypoint(self):
        plan = {"version": 1, "site_yaw_enu_deg": None, "waypoints": []}
        body = {"knobs": KNOBS, "patrol": {"enabled": True, "plan": plan}}
        _, result = self.request("/api/preview", body)
        self.assertFalse(result["ok"])
        self.assertIn("起飞点指向地面参考点的角度", " ".join(result["errors"]))
        self.assertIn("patrol_plan.site_yaw_enu_deg", " ".join(result["errors"]))

        plan["site_yaw_enu_deg"] = 0
        _, result = self.request("/api/preview", body)
        self.assertFalse(result["ok"])
        self.assertIn("至少一个航点", " ".join(result["errors"]))

    def save_rehearsal(self, name, coords, **fields):
        waypoints = [dict(id=f"P{i + 1}", x_m=x, y_m=y, z_m=z,
                          look_yaw_deg=170 if i == 0 else 0,
                          scan_step_deg=45 if i == 0 else 90)
                     for i, (x, y, z) in enumerate(coords)]
        plan = dict(version=1, site_yaw_enu_deg=0, waypoints=waypoints, **fields)
        body = {"name": name, "knobs": KNOBS, "patrol": {"enabled": True, "plan": plan}}
        code, saved = self.request("/api/save", body)
        self.assertEqual(code, 200, saved)
        return load_route(name, self.sites)

    def test_saved_profiles_rehearse_takeoff_observations_and_landing(self):
        cases = [
            ("rehearse_flat", "flat", [(3, 0, 1.5), (3, 4, 1.5)], 1.5),
            ("rehearse_ramp", "ramp", [(3, 0, 1.7), (6, 0, 2.3)], 1.34),
            ("rehearse_step", "step", [(2, 0, 2.2), (4, 0, 2.2), (6, 0, 1.8)], 0.60),
        ]
        for name, terrain, coords, minimum in cases:
            with self.subTest(terrain=terrain):
                route = self.save_rehearsal(name, coords)
                result = rehearse(route, TERRAINS[terrain])
                self.assertEqual(result["result"], "landed")
                legs = result["legs"]
                self.assertEqual({leg["phase"] for leg in legs}, {"outbound"})
                self.assertAlmostEqual(min(leg["min_clearance_m"] for leg in legs), minimum, places=6)
                events = result["events"]
                self.assertEqual([events[0]["phase"], events[-2]["phase"], events[-1]["phase"]],
                                 ["takeoff", "land", "landed"])
                last_pt = route["waypoints"][-1]
                self.assertEqual(events[-2]["waypoint"], last_pt["id"])
                self.assertEqual(events[-1]["position_m"][:2], (last_pt["x_m"], last_pt["y_m"]))
                self.assertEqual([e["waypoint"] for e in events if e["phase"] == "outbound"],
                                 [point["id"] for point in route["waypoints"]])
                self.assertEqual([e["waypoint"] for e in events if e["phase"] == "return"], [])
                first_scan = [e["yaw_deg"] for e in events if e["phase"] == "observe" and e["waypoint"] == "P1"]
                self.assertEqual(first_scan, [170, 215, 260, 305, 350, 35, 80, 125])
                self.assertEqual(len([e for e in events if e["phase"] == "observe" and e["waypoint"] == "P2"]), 4)
                self.assertFalse(any(e["phase"] == "review" for e in events))

    def test_obstructions_and_missing_terrain_stop_rehearsal_before_takeoff(self):
        route = self.save_rehearsal("blocked_terrain", [(6, 0, 1.5)])
        for terrain, expected in [("ridge", -0.20), ("step", -0.10), ("gap", None)]:
            with self.subTest(terrain=terrain):
                result = rehearse(route, TERRAINS[terrain])
                self.assertEqual(result["result"], "route_rejected")
                self.assertEqual(result["events"], [])
                self.assertEqual([leg["phase"] for leg in result["legs"]], ["outbound"])
                for leg in result["legs"]:
                    self.assertAlmostEqual(leg["min_clearance_m"], expected)

    def test_terminal_rehearsal_accepts_scripted_return(self):
        self.save_rehearsal("return_at_first", [(3, 0, 1.6), (5, 0, 1.8)])
        command = [sys.executable, REHEARSAL, "--sites-dir", str(self.sites), "--site", "return_at_first",
                   "--terrain", "ramp", "--review", "P1=return"]
        process = subprocess.run(command, capture_output=True, text=True, timeout=10)
        self.assertEqual(process.returncode, 0, process.stderr)
        result = json.loads(process.stdout)
        self.assertEqual(result["result"], "landed")
        events = result["events"]
        self.assertEqual([e["waypoint"] for e in events if e["phase"] == "outbound"], ["P1"])
        self.assertEqual([e["waypoint"] for e in events if e["phase"] == "return"], ["A"])
        self.assertEqual([e["decision"] for e in events if e["phase"] == "review"], ["return"])

    def test_scan_parameters_round_trip_and_rehearse_operator_confirmation(self):
        route = self.save_rehearsal("confirmed_handoff", [(2, 0, 1.5), (3, 0, 1.6)],
                                    turn_rate_deg_s=30, dwell_s=0.4, confirm_hover_s=4.0)
        self.assertEqual(route["turn_rate_deg_s"], 30)
        self.assertEqual(route["waypoints"][0]["dwell_s"], 0.4)
        self.assertEqual(route["review_timeout_s"], 30)
        self.assertEqual(route["next_mode"], "dock")
        result = rehearse(route, TERRAINS["flat"], {"P1": "confirm"})
        self.assertEqual(result["result"], "handoff")
        self.assertEqual((result["waypoint"], result["mode"]), ("P1", "dock"))
        events = result["events"]
        handoff = next(e for e in events if e["phase"] == "handoff")
        self.assertEqual((handoff["waypoint"], handoff["mode"]), ("P1", "dock"))
        self.assertFalse(any(e.get("waypoint") == "P2" for e in events))

        # 建议范围外仅警告，不阻止预览/生成脚本
        soft_plan = {**PLAN, "heading_reference": "takeoff_heading",
                     "dwell_s": 0.3, "turn_rate_deg_s": 35, "speed_mps": 2.0, "confirm_hover_s": 3.0}
        del soft_plan["site_yaw_enu_deg"]
        _, soft = self.request("/api/preview", {"knobs": KNOBS, "patrol": {"enabled": True, "plan": soft_plan}})
        self.assertTrue(soft["ok"], soft)
        self.assertTrue(soft["launcher_ok"], soft)
        warn_text = " ".join(soft["warnings"])
        self.assertIn("dwell_s", warn_text)
        self.assertIn("turn_rate_deg_s", warn_text)
        self.assertIn("speed_mps", warn_text)
        self.assertIn("confirm_hover_s", warn_text)

        # 非法负数或超出硬极限仍拒绝
        for bad_field, bad_val in (("dwell_s", -0.1), ("turn_rate_deg_s", 120), ("speed_mps", 0)):
            with self.subTest(bad_field=bad_field, bad_val=bad_val):
                bad_plan = {**PLAN, bad_field: bad_val}
                _, bad = self.request("/api/preview", {"knobs": KNOBS, "patrol": {"enabled": True, "plan": bad_plan}})
                self.assertFalse(bad["ok"])
                self.assertIn(bad_field, " ".join(bad["errors"]))

    def test_rehearsal_respects_review_wait(self):
        route = self.save_rehearsal("review_timing", [(2, 0, 1.5), (3, 0, 1.6)])
        result = rehearse(route, TERRAINS["flat"], {"P1": "timeout", "P2": "skip"})
        self.assertEqual(result["result"], "landed")
        reviews = [(e["decision"], e["duration_s"]) for e in result["events"] if e["phase"] == "review"]
        self.assertEqual(reviews, [("timeout", 30.0), ("skip", 0.0)])
        manual = self.save_rehearsal("manual_review", [(2, 0, 1.5)], select_timeout_s=None)
        result = rehearse(manual, TERRAINS["flat"], {"P1": "timeout"})
        self.assertEqual(result["result"], "waiting_for_review")
        self.assertEqual(result["events"][-1]["decision"], "waiting")


if __name__ == "__main__":
    unittest.main(verbosity=2)
