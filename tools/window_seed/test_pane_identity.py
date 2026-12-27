"""离线单格选择与身份保护。所有几何都由这组用例合成，不读取场景标签。"""
from pathlib import Path
import sys
import unittest

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vb09.perception.window.association import Association
from vb09.perception.window.guidance_boxes import pane_candidates, pick_pane


BOX = [120., 70., 220., 230.]
CAMERA = (400, 300, 200., 200., 150., .06)


def corners(b):
    a, t, r, z = b
    return [[a, t], [r, t], [r, z], [a, z]]


def pane(box=BOX, key="W1"):
    return dict(polygon=corners(box), track_id=key, boundary="frame_outer")


def detected(boxes, items=(), **extra):
    d = dict(boxes=boxes, items=items, scores=[.8] * len(boxes), size=CAMERA[:2], min_box_px=24.)
    return dict(d, **extra)


class PickTest(unittest.TestCase):
    def test_single_quad_over_merged_and_stronger_parts(self):
        d = detected([[20, 70, 320, 230], [120, 70, 171, 230], BOX, [171, 70, 220, 230]],
                     [pane()], scores=[.99, .96, .04, .97])
        for x in (133., 169., 212.):
            result = pick_pane(d, (x, 105.))
            self.assertEqual(result, dict(box=BOX, raw_quad=corners(BOX), index=2, track="W1"))
        # 框的另一端不属于这格窗。
        self.assertIsNone(pick_pane(d, (38., 100.)))

    def test_shared_yolo_two_separate_quads(self):
        neighbor = [220., 70., 320., 230.]
        d = detected([[120., 70., 320., 230.]], [pane(), pane(neighbor, "W2")])
        self.assertEqual(pick_pane(d, (200., 150.))["track"], "W1")
        self.assertEqual(pick_pane(d, (230., 150.))["track"], "W2")
        self.assertIsNone(pick_pane(d, (220., 150.)))
        self.assertEqual(len(pane_candidates(d)), 2)
        self.assertFalse(pane_candidates(dict(d, box_iou=.65)))

    def test_continuous_outer_four_corners_cannot_authorize_a_row(self):
        # 连排三格，巡检插件给整个窗洞出了清晰四角，单格只有 YOLO 框。
        outer = [55., 40., 325., 230.]
        left = [62., 46., 145., 222.]
        middle = [148., 55., 236., 225.]
        right = [244., 98., 304., 232.]
        d = detected([outer, right, left, middle], [pane(outer)])
        self.assertFalse(pane_candidates(d))
        self.assertIsNone(pick_pane(d, (174., 140.)))
        self.assertIsNone(pick_pane(d, (146., 140.)))  # 两格间隙只与整排大框相交。
        self.assertIsNone(pick_pane(d, (277., 77.)))
        selected = Association(CAMERA)
        pose = dict(t=1., p=[0., 0., 0.], R=np.diag([1., -1., 1.]), pose_ok=True)
        selected.bind(outer, pose, raw_quad=corners(outer))
        for t in (1.2, 1.4):
            match = selected.match(np.zeros((300, 400, 3), np.uint8), d, dict(pose, t=t))
            self.assertEqual(match["via"], "ambiguous")
            self.assertIsNone(match["box"])
        d["items"].append(pane(middle, "middle"))
        self.assertEqual(pick_pane(d, (174., 140.))["track"], "middle")
        d = detected([outer, middle, middle, middle], [pane(outer)])
        self.assertEqual(len(pane_candidates(d)), 1)

    def test_polygon_edges_and_competition(self):
        q = [[140., 90.], [220., 70.], [220., 210.], [120., 230.]]
        d = detected([BOX], [dict(pane(), polygon=q)])
        self.assertIsNone(pick_pane(d, (123., 75.)))  # 在外接框内、轮廓外。
        self.assertEqual(pick_pane(d, (180., 110.))["raw_quad"], q)
        d["items"].append(pane(BOX, "W2"))
        self.assertIsNone(pick_pane(d, (180., 110.)))

    def test_filtered_boxes_and_bad_quads_are_not_support(self):
        for d in (detected([], [pane()]), detected([BOX], [pane()], scores=[0.]),
                  detected([BOX], [pane()], min_box_px=101.),
                  detected([BOX], [dict(pane(), boundary="glass")]),
                  detected([BOX], [dict(pane(), polygon=corners(BOX)[::-1])]),
                  detected([BOX], [dict(pane(), polygon=corners(BOX)[:3])])):
            self.assertFalse(pane_candidates(d))
            self.assertIsNone((pick_pane(d, (160., 100.)) or {}).get("raw_quad"))

    def test_adjacent_split_reflection_and_slim_strip_require_review(self):
        # 上排反光轮廓旁有一整格更大的下窗，单独出现时不能凭长宽比拒绝。
        reflection = [120., 30., 174., 67.]
        self.assertTrue(pane_candidates(detected([reflection], [pane(reflection)])))
        self.assertFalse(pane_candidates(detected([reflection, BOX], [pane(reflection)])))
        strip = [84., 70., 112., 230.]
        self.assertTrue(pane_candidates(detected([strip], [pane(strip)])))
        self.assertFalse(pane_candidates(detected([strip, BOX], [pane(strip)])))
        # 与大框相隔较远时，取景中同时出现不构成冲突。
        other = [10., 30., 64., 67.]
        self.assertTrue(pane_candidates(detected([other, BOX], [pane(other)])))

    def test_small_nested_reflection_is_not_a_pane(self):
        small = [145., 80., 175., 115.]
        self.assertFalse(pane_candidates(detected([BOX, small], [pane(small)])))
        self.assertIsNone(pick_pane(detected([BOX, small], [pane(small)]), (150., 95.)))

    def test_small_transom_needs_direct_support_and_an_aligned_peer(self):
        outer = [25., 45., 360., 260.]
        upper, peer = [130., 50., 210., 90.], [217., 52., 297., 92.]
        for boxes in ([outer, upper], [outer, upper, [215., 65., 295., 105.]],
                      [outer, upper, [217., 50., 259., 90.]],
                      [outer, peer, [130., 50., 192., 90.]]):
            self.assertFalse(pane_candidates(detected(boxes, [pane(upper)])))
        d = detected([outer, upper, peer], [pane(upper)], scores=[.98, .05, .08])
        self.assertEqual(pick_pane(d, (160., 75.))["raw_quad"], corners(upper))
        self.assertIsNone(pick_pane(d, (160., 120.)))
        self.assertFalse(pane_candidates(dict(d, scores=[.98, .05, 0.])))


class AssociationTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((300, 400, 3), np.uint8)
        self.pose = dict(t=1., p=[0., 0., 0.], R=np.diag([1., -1., 1.]), pose_ok=True)
        self.obj = Association(CAMERA)
        self.obj.bind(BOX, self.pose, raw_quad=corners(BOX))
        rays = np.column_stack(((np.asarray(corners(BOX)) - [200., 150.]) / 200., np.ones(4)))
        self.world = rays @ self.pose["R"].T * 4.

    def step(self, d, t, **pose):
        return self.obj.match(self.image, d, dict(self.pose, t=t, **pose))

    def test_box_click_waits_for_actual_same_pane_covering_original_click(self):
        p = pick_pane(detected([BOX]), (124., 100.))
        self.assertIsNone(p["raw_quad"])
        self.obj.bind(p["box"], self.pose, click_px=(124., 100.))
        for t in (1.1, 1.2):
            self.assertEqual(self.step(detected([BOX]), t)["via"], "tentative")
        shift = [132., 70., 232., 230.]
        self.assertEqual(self.step(detected([shift], [pane(shift)]), 1.3)["via"], "ambiguous")
        self.assertEqual(self.step(detected([BOX], [pane()]), 1.4)["raw_quad"], corners(BOX))

    def test_partial_strips_do_not_overrule_stable_pane_but_real_row_does(self):
        strips = [[120., 70., 156., 230.], [156., 70., 191., 191.], [191., 70., 220., 178.]]
        d = detected([BOX] + strips, [pane()])
        self.assertIsNone(pick_pane(d, (160., 95.)))
        self.assertEqual(self.step(d, 1.1)["via"], "ambiguous")
        self.obj.depth(4.)
        for t in (1.2, 1.4):
            self.step(detected([BOX], [pane()]), t)
            self.obj.depth(4.)
        self.assertEqual(self.step(d, 1.6)["raw_quad"], corners(BOX))
        # 两个贯通的子格与另一个较短的子格是强冲突，重复框不能算两格。
        duplicate = detected([BOX] + strips + [strips[0]], [pane()])
        self.assertEqual(self.step(duplicate, 1.8)["raw_quad"], corners(BOX))
        strips[1][-1] = 225.
        self.assertEqual(self.step(d, 2.)["via"], "ambiguous")
        self.assertIsNone(self.step(d, 2.2)["box"])

    @staticmethod
    def local_result(b=BOX):
        right = (np.asarray(corners(b)) - [3., 0.]).tolist()
        return dict(box=b, raw_quad=corners(b), right_quad=right, track=None, index=0,
                    corner_source="stereo_lines", stereo_depth_m=4.)

    def test_local_measurement_only_fills_missing_or_tentative_quad(self):
        def local(predicted):
            np.testing.assert_allclose(predicted, BOX)
            return self.local_result()

        def unexpected(_):
            self.fail("不允许以局部补角覆盖插件实测或硬歧义")

        for t, det in ((1.2, detected([BOX])), (1.4, detected([[20., 30., 360., 240.]]))):
            result = self.obj.match(self.image, det, dict(self.pose, t=t), local_pane=local)
            self.assertEqual(result["via"], "yolo")
            for key in ("raw_quad", "right_quad", "corner_source", "stereo_depth_m"):
                self.assertEqual(result[key], self.local_result()[key])
        for count, via in ((1, "yolo"), (2, "ambiguous")):
            result = self.obj.match(self.image, detected([BOX], [pane()] * count),
                                    dict(self.pose, t=1.4 + .2 * count), local_pane=unexpected)
            self.assertEqual(result["via"], via)
            self.assertNotIn("corner_source", result)

    def test_local_measurement_cannot_change_click_or_original_reference(self):
        self.obj.bind(BOX, self.pose, click_px=(123., 100.))
        shifted = [130., 70., 230., 230.]
        for b in (shifted, [226., 70., 326., 230.]):
            result = self.obj.match(self.image, detected([BOX]), dict(self.pose, t=1.1),
                                    local_pane=lambda _: self.local_result(b))
            self.assertEqual(result["via"], "ambiguous")
            self.assertIsNone(result["raw_quad"])
        self.obj.bind(BOX, self.pose, raw_quad=corners(BOX))
        for i in range(1, 5):
            b = [120. + 9*i, 70., 220. + 9*i, 230.]
            result = self.obj.match(self.image, detected([b]), dict(self.pose, t=1.1 + i/10.),
                                    local_pane=lambda _: self.local_result(b))
            if i > 2:
                self.assertEqual(result["via"], "ambiguous")
                self.assertIsNone(result["box"])

    def test_invalid_local_pair_does_not_refresh_history(self):
        for bad in (dict(stereo_depth_m=np.nan), dict(index=1), dict(box=[120., 70., 217., 230.]),
                    dict(right_quad=corners(BOX)[:3]), dict(corner_source="predicted")):
            result = self.obj.match(self.image, detected([BOX]), dict(self.pose, t=1.2),
                                    local_pane=lambda _: dict(self.local_result(), **bad))
            self.assertEqual(result["via"], "ambiguous")
            self.assertIsNone(result["box"])
            self.assertEqual(self.obj.stamp, 1.)

    def test_reordered_yolo_or_new_id_cannot_switch_panes(self):
        neighbor = [226., 70., 326., 230.]
        a, b = [98., 70., 198., 230.], [142., 70., 242., 230.]
        d = detected([neighbor, a, b], [pane(neighbor, "W1"), pane(BOX, "W2")])
        r = self.step(d, 1.1)
        self.assertEqual((r["via"], r["track"], r["box"]), ("yolo", "W2", BOX))
        self.assertNotEqual(self.step(detected([neighbor], [pane(neighbor)]), 1.2)["via"], "yolo")
        conflict = self.step(detected([a, b], [pane(a), pane(b, "W2")]), 1.3)
        self.assertEqual(conflict["via"], "ambiguous")
        self.assertIsNone(conflict["raw_quad"])
        self.assertIsNone(conflict["box"])
        self.assertEqual(self.step(d, 1.4)["box"], BOX)

    def test_full_box_without_quad_expires_and_does_not_modify_projection(self):
        b = [125., 70., 215., 230.]
        self.obj.depth(4.)
        self.assertEqual([self.step(detected([b]), t)["via"] for t in (1.2, 1.4, 1.5)],
                         ["yolo", "yolo", "tentative"])
        self.obj.depth(9.)
        np.testing.assert_allclose(self.obj.project(dict(self.pose, p=[1., 0., 0.])),
                                   [70., 70., 170., 230.])
        self.step(detected([BOX], [pane()]), 1.6)
        self.assertEqual(self.step(detected([BOX]), 2.21)["via"], "tentative")

    def test_coarse_support_requires_full_extent_on_both_axes(self):
        for clipped in ([120., 70., 202., 230.], [120., 70., 220., 200.],
                        [120., 70., 241., 230.], [120., 70., 220., 270.]):
            self.obj.bind(BOX, self.pose, raw_quad=corners(BOX))
            self.assertNotEqual(self.step(detected([clipped]), 1.1)["via"], "yolo")

    def test_chain_of_small_scale_or_position_changes_cannot_steal_target(self):
        for scale in (False, True):
            self.obj.bind(BOX, self.pose, raw_quad=corners(BOX))
            for k in range(1, 13):
                b = ([120., 70., 120. + 100. * .93**k, 230.] if scale
                     else [120. + 9*k, 70., 220. + 9*k, 230.])
                r = self.step(detected([b], [pane(b)]), 1 + k / 10.)
                if k > 3:
                    self.assertNotEqual(r["via"], "yolo")
            self.assertEqual(self.step(detected([BOX], [pane()]), 2.3)["raw_quad"], corners(BOX))

    def test_moving_camera_cannot_walk_to_neighbor_by_small_errors(self):
        for shift in (4., 13.):
            self.obj.bind(BOX, self.pose, raw_quad=corners(BOX))
            self.obj.depth(8.)
            for k in range(1, 13):
                # 横移 16 cm 在 8 m 处仅产生 4 px 视差。另加 9 px 逐帧
                # 错配时局部 IoU 仍高，不能在 12 帧后误锁 108 px 外的邻窗。
                b = [120. + shift*k, 70., 220. + shift*k, 230.]
                r = self.step(detected([b], [pane(b)]), 1 + .2*k, p=[-.16*k, 0., 0.])
                self.obj.depth(8.)
                if shift == 4.:
                    self.assertEqual(r["raw_quad"], corners(b))
                elif k >= 3:
                    self.assertNotEqual(r["via"], "yolo")
            valid = [168., 70., 268., 230.]
            r = self.step(detected([valid], [pane(valid)]), 3.6, p=[-1.92, 0., 0.])
            self.assertEqual(r["raw_quad"], corners(valid))

    def test_delayed_depth_keeps_original_ray_and_bad_depth_cannot_replace_it(self):
        for k in range(1, 13):
            b = [120. + 4*k, 70., 220. + 4*k, 230.]
            r = self.step(detected([b], [pane(b)]), 1 + .2*k, p=[-.16*k, 0., 0.])
            self.assertEqual(r["raw_quad"], corners(b))
            self.obj.depth(2. if k == 10 else 8.)
            self.assertEqual(self.obj.seed_z, 8.)

    def test_real_translation_can_follow_past_the_original_image(self):
        self.obj.depth(4.)
        for k in range(1, 13):
            b = [120. + 9*k, 70., 220. + 9*k, 230.]
            r = self.step(detected([b], [pane(b)]), 1 + k / 10., p=[-.18*k, 0., 0.])
            self.obj.depth(4.)
            self.assertEqual(r["raw_quad"], corners(b))

    def test_fresh_anchor_vetoes_incompatible_pane_no_renewal_on_ambiguity(self):
        self.assertFalse(self.obj.anchor(self.world + [1., 0., 0.], 1.))
        self.assertFalse(self.obj.anchor(self.world, 1.1))
        self.assertTrue(self.obj.anchor(self.world, 1.))
        shifted = dict(self.pose, t=1.6, p=[1.2, 0., 0.])
        np.testing.assert_allclose(self.obj.project(shifted), [60., 70., 160., 230.])
        np.testing.assert_allclose(self.obj.project(dict(shifted, t=1.61)), [90., 70., 190., 230.])
        self.assertIsNone(self.obj.project(dict(shifted, world_id="different")))
        wrong = [90., 70., 190., 230.]
        r = self.obj.match(self.image, detected([wrong], [pane(wrong)]), shifted)
        self.assertEqual(r["via"], "ambiguous")
        self.assertFalse(self.obj.anchor(self.world, 1.6))
        self.assertEqual(self.obj.world_stamp, 1.)
