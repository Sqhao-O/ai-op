"""End-to-end headless CLI dry-run + real FFmpeg slice/QA-grid/assemble/upscale-dry-run integration test."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from op_agent.cli import main as cli_main
from op_agent.config import ProjectPaths, RuntimeConfig
from op_agent.ffmpeg_utils import build_qa_comparison_grid, probe_video, run_cmd
from op_agent.models import AttemptRecord
from op_agent.utils import read_json, sha256_file, utc_now_iso, write_json


class TestCLIDryRunEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.projects_dir = self.tmp_path / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)

        self._prev_projects_env = os.environ.get("OP_PROJECTS_DIR")
        os.environ["OP_PROJECTS_DIR"] = str(self.projects_dir)

        self.cfg = RuntimeConfig.load()
        self.source_video = self.tmp_path / "synthetic_op.mp4"
        self._build_synthetic_two_scene_video(self.source_video)

    def tearDown(self) -> None:
        if self._prev_projects_env is None:
            os.environ.pop("OP_PROJECTS_DIR", None)
        else:
            os.environ["OP_PROJECTS_DIR"] = self._prev_projects_env
        self.tmpdir.cleanup()

    def _build_synthetic_two_scene_video(self, out_path: Path) -> None:
        """Create a real 2-scene 60-frame (30 red + 30 blue) 24000/1001 fps MP4 with AAC audio."""
        fps = "24000/1001"
        run_cmd(
            [
                self.cfg.ffmpeg_bin,
                "-v", "error",
                "-y",
                "-f", "lavfi", "-i", f"testsrc2=s=640x360:r={fps}:d=1.5",
                "-f", "lavfi", "-i", f"color=c=0xf5f5f5:s=640x360:r={fps}:d=1.5",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.5025",
                "-filter_complex",
                "[0:v]trim=start_frame=0:end_frame=30,setpts=PTS-STARTPTS[v0];"
                "[1:v]trim=start_frame=0:end_frame=30,setpts=PTS-STARTPTS[v1];"
                "[v0][v1]concat=n=2:v=1:a=0[v]",
                "-map", "[v]",
                "-map", "2:a:0",
                "-frames:v", "60",
                "-r", fps,
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest",
                out_path,
            ]
        )

    def _run_cli_json(self, argv: list[str], expect_ok: bool = True) -> dict:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            rc = cli_main(argv)
        raw_stdout = buf_out.getvalue().strip()
        self.assertTrue(raw_stdout, f"Empty stdout for {argv}; stderr={buf_err.getvalue()}")
        payload = json.loads(raw_stdout)
        if expect_ok:
            self.assertEqual(rc, 0, f"CLI failed for {argv}: {payload}")
            self.assertTrue(payload["ok"], f"Expected ok=True: {payload}")
        else:
            self.assertNotEqual(rc, 0)
            self.assertFalse(payload["ok"])
        return payload

    def test_full_agent_cli_pipeline(self) -> None:
        # 1. Global flag --json works BOTH before and after subcommand
        r_list_before = self._run_cli_json(["--json", "char", "list"])
        self.assertEqual(r_list_before["data"]["count"], 18)

        r_show_after = self._run_cli_json(["char", "show", "deepseek@school", "--json"])
        self.assertEqual(r_show_after["data"]["ref"], "deepseek@school")

        # 2. Generate new variant dry-run
        r_var = self._run_cli_json([
            "char", "generate-variant", "gemini@idol",
            "--outfit-desc", "pastel blue-violet idol dress",
            "--dry-run", "--json",
        ])
        self.assertTrue(r_var["data"]["dry_run"])

        # 3. Init project with CLI --map
        r_init = self._run_cli_json([
            "init",
            "--project", "e2e_demo",
            "--source", str(self.source_video),
            "--map", "red_girl|red-haired heroine=claude@school",
            "--map", "blue_girl|blue-haired heroine=deepseek@school",
            "--width", "512",
            "--height", "288",
            "--json",
        ])
        self.assertEqual(r_init["data"]["source_info"]["frames"], 60)
        self.assertTrue(Path(r_init["data"]["audio_master"]).is_file())

        # 4. Slice synthetic 2-scene video -> detects exact cut at frame 30 + builds 3-frame contact sheets
        r_slice = self._run_cli_json(["slice", "--project", "e2e_demo", "--threshold", "0.2", "--json"])
        self.assertEqual(r_slice["data"]["shot_count"], 2)
        self.assertEqual(r_slice["data"]["cuts"], [0, 30, 60])
        self.assertEqual(r_slice["data"]["contact_sheets_count"], 2)
        self.assertTrue(Path(r_slice["data"]["overview_sheets"][0]).is_file())

        # 5. Auto-cast dry-run (shot 001 -> ref2va, shot 002 -> passthrough) + set-shot override
        r_cast = self._run_cli_json(["auto-cast", "--project", "e2e_demo", "--dry-run", "--json"])
        self.assertEqual(r_cast["data"]["mode_counts"].get("ref2va"), 1)
        self.assertEqual(r_cast["data"]["mode_counts"].get("passthrough"), 1)

        self._run_cli_json([
            "set-shot", "--project", "e2e_demo",
            "--shots", "001",
            "--cast", "claude@school,deepseek@school",
            "--description", "Two girls smile together in a bright school hallway.",
            "--json",
        ])

        # 6. Compile & validate H3 Ref2VA prompt
        r_comp = self._run_cli_json(["compile-prompts", "--project", "e2e_demo", "--json"])
        self.assertEqual(r_comp["data"]["compiled_count"], 1)
        prompt_path = r_comp["data"]["compiled"][0]["prompt_path"]
        r_val = self._run_cli_json([
            "validate-prompt", "--file", prompt_path,
            "--mode", "ref2va", "--expected-pictures", "2", "--json",
        ])
        self.assertTrue(r_val["data"]["valid"])

        # 7. Render dry-run (Ref2VA) -> verifies workflow JSON & 56-frame stretched reference clip
        r_ren_dry = self._run_cli_json(["render", "--project", "e2e_demo", "--dry-run", "--json"])
        self.assertTrue(r_ren_dry["data"]["dry_run"])
        self.assertEqual(r_ren_dry["data"]["processed_count"], 2)
        shot1_dry = next(s for s in r_ren_dry["data"]["shots"] if s["shot_id"] == "001")
        self.assertTrue(Path(shot1_dry["workflow_path"]).is_file())
        self.assertEqual(shot1_dry["model_frames"], 56)

        # 8. Simulate rendered clip + real 3-row QA comparison grid, then exercise Host-Agent QA -> I2V fallback -> dry-run -> approve
        paths = ProjectPaths.for_project(self.cfg, "e2e_demo")
        plan = read_json(paths.shot_plan_json)
        shot001 = plan["shots"][0]
        sim_clip = paths.renders_dir / "shot_001" / "attempt_01_ref2va" / "aligned.mp4"
        sim_clip.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(shot001["raw_clip_path"], sim_clip)
        qa_grid = paths.qa_grids_dir / "shot_001_attempt_01.jpg"
        build_qa_comparison_grid(
            self.cfg,
            shot_id="001",
            attempt_no=1,
            mode="ref2va",
            source_clip=Path(shot001["raw_clip_path"]),
            rendered_clip=sim_clip,
            ref_images=[],
            out_path=qa_grid,
        )
        self.assertTrue(qa_grid.is_file())

        shot001["attempts"].append(
            AttemptRecord(
                attempt_no=1,
                mode="ref2va",
                seed=shot001["current_seed"],
                prompt_path=prompt_path,
                aligned_video_path=str(sim_clip),
                aligned_video_sha256=sha256_file(sim_clip),
                qa_grid_path=str(qa_grid),
                created_at=utc_now_iso(),
            ).to_dict()
        )
        shot001["status"] = "rendered"
        write_json(paths.shot_plan_json, plan)

        r_pend = self._run_cli_json(["auto-qa", "--project", "e2e_demo", "--export-pending", "--json"])
        self.assertEqual(r_pend["data"]["pending_count"], 1)

        # Fail #1 -> retry_ref2va
        rev_file = self.tmp_path / "rev1.json"
        write_json(rev_file, [{"shot_id": "001", "passed": False, "identity_replaced": False, "failure_type": "identity_not_replaced", "feedback_en": "Original character still visible."}])
        r_qa1 = self._run_cli_json(["auto-qa", "--project", "e2e_demo", "--apply-review", str(rev_file), "--json"])
        self.assertEqual(r_qa1["data"]["transitions"][0]["action"], "retry_ref2va")

        # Simulate attempt #2 & fail #2 -> auto-downgrade to i2v_fallback!
        plan = read_json(paths.shot_plan_json)
        plan["shots"][0]["attempts"].append(
            AttemptRecord(
                attempt_no=2, mode="ref2va", seed=plan["shots"][0]["current_seed"],
                aligned_video_path=str(sim_clip), aligned_video_sha256=sha256_file(sim_clip),
                qa_grid_path=str(qa_grid), created_at=utc_now_iso(),
            ).to_dict()
        )
        plan["shots"][0]["status"] = "rendered"
        write_json(paths.shot_plan_json, plan)

        r_qa2 = self._run_cli_json(["auto-qa", "--project", "e2e_demo", "--apply-review", str(rev_file), "--json"])
        self.assertEqual(r_qa2["data"]["transitions"][0]["action"], "downgraded_to_i2v_fallback")

        # Run render --dry-run now that shot 001 is in `i2v_fallback` mode -> verifies redraw + I2VA workflow generation!
        r_i2v_dry = self._run_cli_json(["render", "--project", "e2e_demo", "--shots", "001", "--dry-run", "--json"])
        i2v_item = r_i2v_dry["data"]["shots"][0]
        self.assertEqual(i2v_item["mode"], "i2v_fallback")
        self.assertTrue(Path(i2v_item["source_keyframe"]).is_file())
        self.assertTrue(Path(i2v_item["redraw_workflow_path"]).is_file())
        self.assertTrue(Path(i2v_item["workflow_path"]).is_file())
        self.assertTrue(i2v_item["prompt_validation"]["valid"])

        # Approve shot 001 cleanly
        rev_pass = self.tmp_path / "rev_pass.json"
        write_json(rev_pass, [{"shot_id": "001", "passed": True, "overall_score": 9.3, "identity_replaced": True, "feedback_en": "Great replacement."}])
        r_qa3 = self._run_cli_json(["auto-qa", "--project", "e2e_demo", "--apply-review", str(rev_pass), "--json"])
        self.assertEqual(r_qa3["data"]["approved_total"], 2)

        # 9. Assemble with real FFmpeg concat + audio hash check + comparison + static HTML QA report
        r_asm = self._run_cli_json(["assemble", "--project", "e2e_demo", "--comparison", "--json"])
        self.assertEqual(r_asm["data"]["assembled"]["frames"], 60)
        self.assertTrue(r_asm["data"]["assembled"]["audio_verified"])
        self.assertTrue(Path(r_asm["data"]["assembled"]["video_path"]).is_file())
        self.assertTrue(Path(r_asm["data"]["comparison_video"]).is_file())
        self.assertTrue(Path(r_asm["data"]["qa_report_html"]).is_file())
        html_content = Path(r_asm["data"]["qa_report_html"]).read_text(encoding="utf-8")
        self.assertIn("OP Agent QA Report", html_content)
        self.assertIn("Shot 001", html_content)

        # Verify actual assembled video via ffprobe
        assembled_info = probe_video(self.cfg, r_asm["data"]["assembled"]["video_path"], count_frames=True)
        self.assertEqual(assembled_info.frames, 60)
        self.assertTrue(assembled_info.has_audio)

        # 10. Upscale dry-run (SeedVR2 1080p, SeedVR2 4K, Real-CUGAN 1080p)
        r_up1080 = self._run_cli_json(["upscale", "--project", "e2e_demo", "--target", "1080p", "--backend", "seedvr2", "--dry-run", "--json"])
        self.assertEqual(r_up1080["data"]["resolution"], "1920x1080")
        shot1_up = next(s for s in r_up1080["data"]["shots"] if s["shot_id"] == "001")
        self.assertEqual(shot1_up["unet_name"], self.cfg.comfy.seedvr2_unet_1080p)

        r_up4k = self._run_cli_json(["upscale", "--project", "e2e_demo", "--target", "4k", "--backend", "seedvr2", "--dry-run", "--json"])
        shot1_up4k = next(s for s in r_up4k["data"]["shots"] if s["shot_id"] == "001")
        self.assertEqual(shot1_up4k["unet_name"], self.cfg.comfy.seedvr2_unet_4k)

        r_rc = self._run_cli_json(["upscale", "--project", "e2e_demo", "--target", "1080p", "--backend", "realcugan", "--dry-run", "--json"])
        self.assertEqual(r_rc["data"]["backend"], "realcugan")

        # 11. Status check & structured error envelope check
        r_st = self._run_cli_json(["status", "--project", "e2e_demo", "--json"])
        self.assertEqual(r_st["data"]["project"]["status_counts"]["approved"], 2)

        r_err = self._run_cli_json(["char", "show", "nonexistent_ai@school", "--json"], expect_ok=False)
        self.assertEqual(r_err["error"]["code"], "NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
