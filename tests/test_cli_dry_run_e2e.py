"""End-to-end headless CLI dry-run + real FFmpeg slice/edit-cuts/QA/overlay-credits/assemble/upscale/compare test."""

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
from op_agent.ffmpeg_utils import build_qa_comparison_grid, compute_clip_ssim, probe_video, run_cmd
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
        """Create a real 2-scene 60-frame 24000/1001 fps MP4 with AAC audio."""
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

        # 3. Init project with CLI --map and --text-policy replace_overlay
        r_init = self._run_cli_json([
            "init",
            "--project", "e2e_demo",
            "--source", str(self.source_video),
            "--map", "red_girl|red-haired heroine=claude@school",
            "--map", "blue_girl|blue-haired heroine=deepseek@school",
            "--text-policy", "replace_overlay",
            "--width", "512",
            "--height", "288",
            "--json",
        ])
        self.assertEqual(r_init["data"]["source_info"]["frames"], 60)
        self.assertEqual(r_init["data"]["text_policy"], "replace_overlay")
        self.assertTrue(Path(r_init["data"]["audio_master"]).is_file())

        # 3b. Single-GPU pre-render profiler `tune --no-comfy --apply`
        r_tune = self._run_cli_json(["tune", "--project", "e2e_demo", "--no-comfy", "--apply", "--json"])
        self.assertTrue(Path(r_tune["data"]["tuning_path"]).is_file())
        self.assertIn("seedvr2_4k_chunk_frames", r_tune["data"]["recommended_upscale"])

        # 4. Slice synthetic 2-scene video -> detects exact cut at frame 30 + contact sheets + boundary strips
        r_slice = self._run_cli_json(["slice", "--project", "e2e_demo", "--threshold", "0.2", "--json"])
        self.assertEqual(r_slice["data"]["shot_count"], 2)
        self.assertEqual(r_slice["data"]["cuts"], [0, 30, 60])
        self.assertEqual(r_slice["data"]["contact_sheets_count"], 2)
        self.assertTrue(Path(r_slice["data"]["overview_sheets"][0]).is_file())
        self.assertTrue(Path(r_slice["data"]["cut_boundary_sheets"][0]).is_file())

        # 4b. Non-destructive `edit-cuts`: split shot 001 at frame 15 then delete cut 15 back to exact 2 shots
        r_sp = self._run_cli_json(["edit-cuts", "--project", "e2e_demo", "--split-shot", "001:15", "--json"])
        self.assertEqual(r_sp["data"]["shot_count"], 3)
        self.assertEqual(r_sp["data"]["cuts"], [0, 15, 30, 60])
        r_dc = self._run_cli_json(["edit-cuts", "--project", "e2e_demo", "--delete-cut", "15", "--json"])
        self.assertEqual(r_dc["data"]["shot_count"], 2)
        self.assertEqual(r_dc["data"]["cuts"], [0, 30, 60])

        # Re-normalize shot IDs cleanly via fresh slice so shot 001 / 002 are predictable
        self._run_cli_json(["slice", "--project", "e2e_demo", "--cuts", "30", "--json"])

        # 5. Auto-cast dry-run (shot 001 -> ref2va, shot 002 -> passthrough) + set-shot with overlay credit
        r_cast = self._run_cli_json(["auto-cast", "--project", "e2e_demo", "--dry-run", "--json"])
        self.assertEqual(r_cast["data"]["mode_counts"].get("ref2va"), 1)
        self.assertEqual(r_cast["data"]["mode_counts"].get("passthrough"), 1)

        overlay_credit = json.dumps([
            {
                "role": "Director",
                "original_text": "監督",
                "replacement_text": "AI Director",
                "orientation": "horizontal",
                "position_hint": "bottom-right",
                "mode": "overlay",
                "fade_frames": 3,
            }
        ])
        self._run_cli_json([
            "set-shot", "--project", "e2e_demo",
            "--shots", "001",
            "--cast", "claude@school,deepseek@school",
            "--description", "Two girls smile together in a bright school hallway.",
            "--credits-json", overlay_credit,
            "--json",
        ])

        # 5b. Export Host-Agent prompt context bundle
        r_epc = self._run_cli_json(["export-prompt-context", "--project", "e2e_demo", "--json"])
        self.assertEqual(r_epc["data"]["shot_count"], 1)
        self.assertTrue(Path(r_epc["data"]["context_path"]).is_file())

        # 6. Compile & validate H3 Ref2VA prompt (overlay credit must be erased in H3, NOT diffused as quoted text!)
        r_comp = self._run_cli_json(["compile-prompts", "--project", "e2e_demo", "--json"])
        self.assertEqual(r_comp["data"]["compiled_count"], 1)
        prompt_path = r_comp["data"]["compiled"][0]["prompt_path"]
        prompt_text = Path(prompt_path).read_text(encoding="utf-8")
        self.assertNotIn('"AI Director"', prompt_text)
        self.assertIn("cleanly erased", prompt_text.lower())

        r_val = self._run_cli_json([
            "validate-prompt", "--file", prompt_path,
            "--mode", "ref2va", "--expected-pictures", "2", "--json",
        ])
        self.assertTrue(r_val["data"]["valid"])

        # 7. Render dry-run (Ref2VA) -> verifies Prompt SSoT & workflow JSON
        r_ren_dry = self._run_cli_json(["render", "--project", "e2e_demo", "--dry-run", "--json"])
        self.assertTrue(r_ren_dry["data"]["dry_run"])
        self.assertEqual(r_ren_dry["data"]["processed_count"], 2)
        shot1_dry = next(s for s in r_ren_dry["data"]["shots"] if s["shot_id"] == "001")
        self.assertTrue(Path(shot1_dry["workflow_path"]).is_file())
        self.assertEqual(shot1_dry["model_frames"], 56)

        # 8. Simulate rendered clip + real SSIM metrics + 3-row QA grid, then test QA state machine + FL2VA + I2V + approve
        paths = ProjectPaths.for_project(self.cfg, "e2e_demo")
        plan = read_json(paths.shot_plan_json)
        shot001 = plan["shots"][0]
        sim_clip = paths.renders_dir / "shot_001" / "attempt_01_ref2va" / "aligned.mp4"
        sim_clip.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(shot001["raw_clip_path"], sim_clip)
        ssim_metrics = compute_clip_ssim(self.cfg, Path(shot001["raw_clip_path"]), sim_clip)
        self.assertTrue(ssim_metrics["copy_risk"])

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
            metrics=ssim_metrics,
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
                metrics=ssim_metrics,
                created_at=utc_now_iso(),
            ).to_dict()
        )
        shot001["status"] = "rendered"
        write_json(paths.shot_plan_json, plan)

        r_pend = self._run_cli_json(["auto-qa", "--project", "e2e_demo", "--export-pending", "--json"])
        self.assertEqual(r_pend["data"]["pending_count"], 1)
        self.assertTrue(r_pend["data"]["shots"][0]["copy_risk"])

        # Fail #1 -> retry_ref2va (in-place prompt patch)
        rev_file = self.tmp_path / "rev1.json"
        write_json(rev_file, [{"shot_id": "001", "passed": False, "identity_replaced": False, "failure_type": "identity_not_replaced", "feedback_en": "Original character still visible."}])
        r_qa1 = self._run_cli_json(["auto-qa", "--project", "e2e_demo", "--apply-review", str(rev_file), "--json"])
        self.assertEqual(r_qa1["data"]["transitions"][0]["action"], "retry_ref2va")
        self.assertTrue(r_qa1["data"]["transitions"][0]["patched_in_place"])

        # Fail #2 with default `recommend` policy -> `fallback_recommended`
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

        r_qa2_rec = self._run_cli_json(["auto-qa", "--project", "e2e_demo", "--apply-review", str(rev_file), "--json"])
        self.assertEqual(r_qa2_rec["data"]["transitions"][0]["action"], "fallback_recommended")
        self.assertIn("001", r_qa2_rec["data"]["fallback_recommended"])

        # Now pick FL2VA via --fallback-policy auto_fl2va -> verifies FL2VA prompt + first/last frame dry-run!
        r_qa2_fl = self._run_cli_json([
            "auto-qa", "--project", "e2e_demo", "--apply-review", str(rev_file),
            "--fallback-policy", "auto_fl2va", "--json",
        ])
        self.assertEqual(r_qa2_fl["data"]["transitions"][0]["action"], "downgraded_to_fl2va")
        r_fl_dry = self._run_cli_json(["render", "--project", "e2e_demo", "--shots", "001", "--dry-run", "--json"])
        fl_item = r_fl_dry["data"]["shots"][0]
        self.assertEqual(fl_item["mode"], "fl2va")
        self.assertTrue(Path(fl_item["source_first_frame"]).is_file())
        self.assertTrue(Path(fl_item["source_last_frame"]).is_file())
        self.assertTrue(Path(fl_item["workflow_path"]).is_file())
        self.assertTrue(fl_item["prompt_validation"]["valid"])

        # Also test switching to `i2v_fallback` dry-run -> verifies single-keyframe redraw + I2VA workflow!
        self._run_cli_json(["set-shot", "--project", "e2e_demo", "--shots", "001", "--mode", "i2v_fallback", "--json"])
        r_i2v_dry = self._run_cli_json(["render", "--project", "e2e_demo", "--shots", "001", "--dry-run", "--json"])
        i2v_item = r_i2v_dry["data"]["shots"][0]
        self.assertEqual(i2v_item["mode"], "i2v_fallback")
        self.assertTrue(Path(i2v_item["source_keyframe"]).is_file())
        self.assertTrue(Path(i2v_item["redraw_workflow_path"]).is_file())
        self.assertTrue(Path(i2v_item["workflow_path"]).is_file())
        self.assertTrue(i2v_item["prompt_validation"]["valid"])

        # Approve historical attempt #1 directly via `op-agent approve`!
        r_app = self._run_cli_json(["approve", "--project", "e2e_demo", "--shot", "001", "--attempt", "1", "--json"])
        self.assertEqual(r_app["data"]["approved_attempt"], 1)
        self.assertEqual(r_app["data"]["status"], "approved")

        # 9. Assemble with real FFmpeg concat + audio hash check + comparison + static HTML QA report
        r_asm = self._run_cli_json(["assemble", "--project", "e2e_demo", "--comparison", "--json"])
        self.assertEqual(r_asm["data"]["assembled"]["frames"], 60)
        self.assertTrue(r_asm["data"]["assembled"]["audio_verified"])
        self.assertTrue(Path(r_asm["data"]["assembled"]["video_path"]).is_file())
        self.assertTrue(Path(r_asm["data"]["comparison_video"]).is_file())
        self.assertTrue(Path(r_asm["data"]["qa_report_html"]).is_file())
        html_content = Path(r_asm["data"]["qa_report_html"]).read_text(encoding="utf-8")
        self.assertIn("OP Agent QA Report", html_content)
        self.assertIn("COPY RISK", html_content)
        self.assertIn("Attempt History", html_content)

        # 9b. Post-upscale vector staff credits overlay (real FFmpeg RGBA composite, exact frames + audio_verified!)
        r_ov = self._run_cli_json(["overlay-credits", "--project", "e2e_demo", "--json"])
        self.assertEqual(r_ov["data"]["applied_count"], 1)
        self.assertEqual(r_ov["data"]["frames"], 60)
        self.assertTrue(r_ov["data"]["audio_verified"])
        self.assertTrue(Path(r_ov["data"]["output_video"]).is_file())

        # 10. Upscale dry-runs (SeedVR2 1080p & 4K, ComfyUI Anime Model, Real-CUGAN) + external master export/import/patch
        r_up1080 = self._run_cli_json(["upscale", "--project", "e2e_demo", "--target", "1080p", "--backend", "seedvr2", "--dry-run", "--json"])
        self.assertEqual(r_up1080["data"]["resolution"], "1920x1080")
        shot1_up = next(s for s in r_up1080["data"]["shots"] if s["shot_id"] == "001")
        self.assertEqual(shot1_up["unet_name"], self.cfg.comfy.seedvr2_unet_1080p)

        r_up4k = self._run_cli_json(["upscale", "--project", "e2e_demo", "--target", "4k", "--backend", "seedvr2", "--dry-run", "--json"])
        shot1_up4k = next(s for s in r_up4k["data"]["shots"] if s["shot_id"] == "001")
        self.assertEqual(shot1_up4k["unet_name"], self.cfg.comfy.seedvr2_unet_4k)

        r_cm = self._run_cli_json(["upscale", "--project", "e2e_demo", "--target", "1080p", "--backend", "comfy_model", "--dry-run", "--json"])
        shot1_cm = next(s for s in r_cm["data"]["shots"] if s["shot_id"] == "001")
        self.assertEqual(shot1_cm["backend"], "comfy_model")
        self.assertEqual(shot1_cm["model_name"], self.cfg.comfy.anime_upscale_model)

        r_rc = self._run_cli_json(["upscale", "--project", "e2e_demo", "--target", "1080p", "--backend", "realcugan", "--dry-run", "--json"])
        self.assertEqual(r_rc["data"]["backend"], "realcugan")

        # External upscaler roundtrip: export-master -> import-upscaled -> patch-shots (passthrough)
        r_exp = self._run_cli_json(["upscale", "--project", "e2e_demo", "--export-master", "--master-format", "h264_bt709", "--json"])
        self.assertEqual(r_exp["data"]["frames"], 60)
        r_imp = self._run_cli_json([
            "upscale", "--project", "e2e_demo",
            "--import-upscaled", r_exp["data"]["export_path"],
            "--import-label", "astra2", "--json",
        ])
        self.assertEqual(r_imp["data"]["output"]["frames"], 60)
        self.assertTrue(r_imp["data"]["output"]["audio_verified"])

        r_patch = self._run_cli_json([
            "upscale", "--project", "e2e_demo",
            "--patch-shots", "002",
            "--base-video", r_imp["data"]["output"]["video_path"],
            "--backend", "passthrough", "--json",
        ])
        self.assertEqual(r_patch["data"]["output"]["frames"], 60)
        self.assertTrue(r_patch["data"]["output"]["audio_verified"])

        # 10b. Standalone 4K dual-1080p comparison builder (`compare --layout 4k`)
        r_cmp = self._run_cli_json([
            "compare", "--project", "e2e_demo",
            "--input", r_asm["data"]["assembled"]["video_path"],
            "--layout", "4k", "--json",
        ])
        self.assertEqual(r_cmp["data"]["width"], 3840)
        self.assertEqual(r_cmp["data"]["height"], 2160)
        self.assertTrue(Path(r_cmp["data"]["comparison_video"]).is_file())
        cmp_info = probe_video(self.cfg, r_cmp["data"]["comparison_video"], count_frames=True)
        self.assertEqual((cmp_info.width, cmp_info.height), (3840, 2160))

        # 11. Status check & structured error envelope check
        r_st = self._run_cli_json(["status", "--project", "e2e_demo", "--json"])
        self.assertEqual(r_st["data"]["project"]["status_counts"]["approved"], 2)
        self.assertIn("gpu_tuning", r_st["data"])

        r_err = self._run_cli_json(["char", "show", "nonexistent_ai@school", "--json"], expect_ok=False)
        self.assertEqual(r_err["error"]["code"], "NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
