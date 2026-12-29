"""打包可独立运行的巡检组联调工具。只加入明确列出的文件。"""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def build(out):
    out.parent.mkdir(exist_ok=True)
    files = ["vb09/__init__.py", "vb09/perception/__init__.py",
             "vb09/perception/ring/__init__.py", "vb09/perception/ring/frame.py"]
    files.extend("vb09/perception/window/%s.py" % module
                 for module in ("__init__", "config", "contract", "edges", "edge_review", "multiview", "locate", "plugin", "wire",
                                "session", "tracker", "plan", "temporal", "stereo", "pose", "recovery",
                                "guidance", "guidance_fit", "fit_evidence", "guidance_image", "edge_alignment",
                                "guidance_boxes",
                                "guidance_link", "guidance_blind", "pane_rim", "coarse_fit", "coarse_direction", "rim_edges"))
    with ZipFile(out, "w", ZIP_DEFLATED) as z:
        for name in ("check.py", "pair.py", "provider.py", "handoff.py", "test_handoff.py",
                     "stage.py", "example_stage.py", "test_stage.py", "desk.py", "desk.html",
                     "test_desk.py", "run_session.py", "test_session.py", "test_position.py", "test_temporal.py",
                     "test_stereo.py", "test_supplement.py", "test_reacquire.py", "test_pose.py",
                     "test_plugin_corners.py", "guidance_replay.py", "test_guidance.py", "test_guidance_image.py",
                     "test_guidance_boxes.py", "near_replay.py", "test_guidance_blind.py", "test_guidance_link.py",
                     "window_plan.json", "window_params.json",
                     "window_plan_near.json", "APPROACH.md", "README.md"):
            z.write(HERE / name, "window_observation/" + name)
        for name in files:
            z.write(ROOT / name, "window_observation/" + name)


def main():
    out = ROOT / "rec_view/window_observation_kit.zip"
    build(out)
    print(out)


if __name__ == "__main__":
    main()
