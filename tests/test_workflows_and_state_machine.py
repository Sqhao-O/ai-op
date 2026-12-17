"""Tests for ComfyUI workflows (Ref2VA/I2VA/FL2VA/Redraw/Qwen/SeedVR2/AnimeModel), GPU tuner, and QA state machine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from op_agent.auto_qa import apply_qa_state_transition
from op_agent.cast_library import CharacterLibrary
from op_agent.config import ProjectPaths, RuntimeConfig
from op_agent.gpu_guard import GPUTelemetry
from op_agent.gpu_tuner import analyze_tuning_profile, compute_safe_seedvr2_chunk
from op_agent.models import AttemptRecord, QAResult, ShotUnit
from op_agent.prompt_compiler import FewShotLibrary
from op_agent.prompt_validator import validate_fl2va_prompt, validate_i2va_prompt, validate_ref2va_prompt
from op_agent.workflows import (
    build_anime_upscale_workflow,
    build_h3_fl2va_workflow,
    build_h3_i2v_workflow,
    build_h3_ref2va_workflow,
    build_redraw_workflow,
    build_seedvr2_workflow,
)


class TestWorkflowsAndStateMachine(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = RuntimeConfig.load()
        self.lib = CharacterLibrary(self.cfg.library_dir)
        self.few_shot = FewShotLibrary(self.cfg.prompts_fewshot_dir)

    def test_ref2va_workflow_dynamic_ref_image_wiring_and_tuning(self) -> None:
        for count in (0, 1, 3, 6):
            refs = [f"char_{i}.png" for i in range(count)]
            wf = build_h3_ref2va_workflow(
                cfg=self.cfg,
                prompt="test prompt",
                video_name="ref_56f.mp4",
                ref_image_names=refs,
                filename_prefix="op_agent/test/shot_001",
                width=1024,
                height=576,
                length=56,
                seed=12345,
                steps=20,
                tuning={"use_sage_attention": True, "use_torch_compile": True},
            )
            cond = wf["104"]["inputs"]
            ref_keys = sorted(k for k in cond if k.startswith("ref_images."))
            self.assertEqual(len(ref_keys), count)
            for idx, name in enumerate(refs):
                node_id = str(200 + idx)
                self.assertEqual(cond[f"ref_images.ref_image_{idx}"], [node_id, 0])
                self.assertEqual(wf[node_id]["inputs"]["image"], name)
            self.assertEqual(wf["210"]["inputs"]["file"], "ref_56f.mp4")
            self.assertEqual(wf["301"]["class_type"], "PatchSageAttentionKJ")
            self.assertEqual(wf["302"]["class_type"], "TorchCompileModel")
            self.assertEqual(wf["9"]["inputs"]["model"], ["302", 0])
            self.assertEqual(wf["16"]["inputs"]["model"], ["302", 0])

        with self.assertRaises(ValueError):
            build_h3_ref2va_workflow(
                cfg=self.cfg, prompt="x", video_name="a.mp4", ref_image_names=[], filename_prefix="p", length=60
            )

    def test_i2v_fl2va_redraw_qwen_seedvr2_and_anime_upscale_workflows(self) -> None:
        wf_i2v = build_h3_i2v_workflow(
            cfg=self.cfg,
            prompt="i2v prompt",
            first_frame_image_name="redrawn.png",
            filename_prefix="op_agent/test/i2v",
            length=73,
            seed=999,
        )
        self.assertEqual(wf_i2v["200"]["inputs"]["image"], "redrawn.png")
        self.assertEqual(wf_i2v["104"]["inputs"]["length"], 73)
        self.assertNotIn("210", wf_i2v)

        wf_fl2va = build_h3_fl2va_workflow(
            cfg=self.cfg,
            prompt="fl2va prompt",
            first_frame_image_name="first.png",
            last_frame_image_name="last.png",
            filename_prefix="op_agent/test/fl2va",
            length=56,
            seed=1001,
        )
        self.assertEqual(wf_fl2va["200"]["inputs"]["image"], "first.png")
        self.assertEqual(wf_fl2va["201"]["inputs"]["image"], "last.png")
        self.assertEqual(wf_fl2va["104"]["inputs"]["first_frame"], ["200", 0])
        self.assertEqual(wf_fl2va["104"]["inputs"]["last_frame"], ["201", 0])

        # Multi-ref redraw MUST chain ImageStitch nodes so every extra ref reaches VAEEncode node "13"
        wf_redraw = build_redraw_workflow(
            cfg=self.cfg,
            source_image_name="frame0.png",
            ref_image_names=["deepseek.png", "claude.png"],
            prompt="redraw prompt",
            filename_prefix="op_agent/test/redraw",
        )
        self.assertEqual(wf_redraw["10"]["inputs"]["image"], "frame0.png")
        self.assertEqual(wf_redraw["11"]["inputs"]["image"], "deepseek.png")
        self.assertEqual(wf_redraw["100"]["inputs"]["image"], "claude.png")
        self.assertEqual(wf_redraw["120"]["inputs"]["image1"], ["12", 0])
        self.assertEqual(wf_redraw["120"]["inputs"]["image2"], ["100", 0])
        self.assertEqual(wf_redraw["13"]["inputs"]["pixels"], ["120", 0])

        # Single-image redraw (no distinct extra refs) MUST bypass ImageStitch directly into VAEEncode "13"
        wf_single = build_redraw_workflow(
            cfg=self.cfg,
            source_image_name="base.png",
            ref_image_names=["base.png"],
            prompt="single edit",
            filename_prefix="op_agent/test/single",
        )
        self.assertNotIn("11", wf_single)
        self.assertNotIn("12", wf_single)
        self.assertEqual(wf_single["13"]["inputs"]["pixels"], ["10", 0])

        # Qwen-Image-Edit switchable workflow template
        wf_qwen = build_redraw_workflow(
            cfg=self.cfg,
            source_image_name="frame0.png",
            ref_image_names=["deepseek.png"],
            prompt="qwen edit",
            filename_prefix="op_agent/test/qwen",
            workflow_name="qwen_image_edit.json",
        )
        self.assertEqual(wf_qwen["1"]["inputs"]["unet_name"], self.cfg.comfy.qwen_edit_unet)

        # SeedVR2 1080p vs 4K + AnimeJaNai ComfyUI UpscaleModelLoader
        wf_1080 = build_seedvr2_workflow(cfg=self.cfg, video_name="in.mp4", filename_prefix="up1080", width=1920, height=1080)
        wf_4k = build_seedvr2_workflow(cfg=self.cfg, video_name="in.mp4", filename_prefix="up4k", width=3840, height=2160)
        self.assertEqual(wf_1080["20"]["inputs"]["unet_name"], self.cfg.comfy.seedvr2_unet_1080p)
        self.assertEqual(wf_4k["20"]["inputs"]["unet_name"], self.cfg.comfy.seedvr2_unet_4k)

        wf_anime = build_anime_upscale_workflow(
            cfg=self.cfg, video_name="in.mp4", filename_prefix="anime1080", width=1920, height=1080
        )
        self.assertEqual(wf_anime["3"]["class_type"], "UpscaleModelLoader")
        self.assertEqual(wf_anime["3"]["inputs"]["model_name"], self.cfg.comfy.anime_upscale_model)
        self.assertEqual(wf_anime["4"]["class_type"], "ImageUpscaleWithModel")

    def test_gpu_tuner_vram_adaptive_seedvr2_and_profile(self) -> None:
        self.assertEqual(compute_safe_seedvr2_chunk(32768.0, "4k"), 13)
        self.assertEqual(compute_safe_seedvr2_chunk(49152.0, "4k"), 21)
        self.assertEqual(compute_safe_seedvr2_chunk(81920.0, "4k"), 33)
        self.assertEqual(compute_safe_seedvr2_chunk(24576.0, "1080p"), 33)
        self.assertEqual(compute_safe_seedvr2_chunk(16384.0, "1080p"), 21)

        tel = GPUTelemetry(
            gpu_index=0,
            temperature_c=55.0,
            vram_used_mb=2768.0,
            vram_total_mb=32768.0,
            vram_free_mb=30000.0,
            power_w=120.0,
            power_limit_w=575.0,
            fan_percent=40.0,
            thermal_slowdown=False,
            backend="pynvml",
            timestamp="2026-01-01T00:00:00Z",
            gpu_name="NVIDIA RTX 5090",
            persistence_mode=False,
        )
        profile = analyze_tuning_profile(
            tel,
            comfy_stats={"system": {"argv": ["main.py", "--lowvram"]}},
            comfy_nodes={"PatchSageAttentionKJ": {}, "MiniMaxH3ReferenceToVideo": {}, "MiniMaxH3ImageToVideo": {}},
        )
        self.assertEqual(profile["recommended_upscale"]["seedvr2_4k_chunk_frames"], 13)
        self.assertTrue(profile["recommended_render"]["use_sage_attention"])
        self.assertFalse(profile["recommended_render"]["unload_between_shots"])
        self.assertTrue(any("--lowvram" in b for b in profile["bottlenecks"]))

    def test_auto_qa_self_healing_state_machine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = RuntimeConfig.load()
            cfg.projects_dir = Path(tmp)
            paths = ProjectPaths.for_project(cfg, "sm_test")
            paths.ensure_dirs()

            shot = ShotUnit(
                id="041",
                index=41,
                start_frame=0,
                end_frame=56,
                frames=56,
                start_seconds=0.0,
                end_seconds=2.33,
                model_frames=56,
                mode="ref2va",
                status="rendered",
                cast=["gpt@school"],
                source_characters=["black-haired schoolboy"],
                seed_base=1000,
                current_seed=1000,
                fallback_threshold=2,
                max_total_attempts=5,
            )

            # Attempt 1 fails identity -> retry_ref2va with mutated seed + 1 surgical sentence
            shot.attempts.append(
                AttemptRecord(
                    attempt_no=1, mode="ref2va", seed=1000, aligned_video_path="a1.mp4",
                    metrics={"ssim_mean": 0.94, "copy_risk": True},
                ).to_dict()
            )
            fail_qa = QAResult(
                passed=False,
                overall_score=3.0,
                identity_replaced=False,
                hair_accessory_consistent=False,
                anatomy_clean=True,
                text_accurate=True,
                failure_type="identity_not_replaced",
                feedback_en="Boy was not replaced due to heavy occlusion.",
            )
            t1 = apply_qa_state_transition(
                cfg=cfg, paths=paths, shot=shot, qa=fail_qa, lib=self.lib, cmap={}, few_shot=self.few_shot
            )
            self.assertEqual(t1["action"], "retry_ref2va")
            self.assertEqual(shot.mode, "ref2va")
            self.assertEqual(shot.status, "retry_ref2va")
            self.assertEqual(shot.ref2va_failures, 1)
            self.assertEqual(shot.current_seed, 2009)
            self.assertEqual(len(shot.prompt_revisions), 1)
            p1 = Path(shot.prompt_path).read_text(encoding="utf-8")
            self.assertTrue(validate_ref2va_prompt(p1, expected_picture_count=1).valid)

            # Attempt 2 fails with default `recommend` policy -> `fallback_recommended` for Agent selection!
            shot.attempts.append(AttemptRecord(attempt_no=2, mode="ref2va", seed=2009, aligned_video_path="a2.mp4").to_dict())
            t2_rec = apply_qa_state_transition(
                cfg=cfg, paths=paths, shot=shot, qa=fail_qa, lib=self.lib, cmap={}, few_shot=self.few_shot,
                fallback_policy="recommend",
            )
            self.assertEqual(t2_rec["action"], "fallback_recommended")
            self.assertEqual(shot.status, "fallback_recommended")
            self.assertIsNotNone(shot.fallback_recommendation)
            self.assertEqual(len(shot.fallback_recommendation["options"]), 3)

            # Explicit FL2VA recommendation -> downgraded_to_fl2va + valid FL2VA prompt
            fl2va_qa = QAResult(
                passed=False,
                overall_score=3.0,
                identity_replaced=False,
                hair_accessory_consistent=False,
                anatomy_clean=True,
                text_accurate=True,
                failure_type="identity_not_replaced",
                feedback_en="Use FL2VA first+last frame lock.",
                recommended_fallback_mode="fl2va",
            )
            shot_fl = ShotUnit.from_dict(shot.to_dict())
            shot_fl.status = "rendered"
            t_fl = apply_qa_state_transition(
                cfg=cfg, paths=paths, shot=shot_fl, qa=fl2va_qa, lib=self.lib, cmap={}, few_shot=self.few_shot
            )
            self.assertEqual(t_fl["action"], "downgraded_to_fl2va")
            self.assertEqual(shot_fl.mode, "fl2va")
            self.assertEqual(shot_fl.status, "fallback_fl2va")
            self.assertTrue(validate_fl2va_prompt(Path(shot_fl.prompt_path).read_text(encoding="utf-8")).valid)

            # Auto-I2V policy -> downgraded_to_i2v_fallback + valid I2VA prompt
            t2_i2v = apply_qa_state_transition(
                cfg=cfg, paths=paths, shot=shot, qa=fail_qa, lib=self.lib, cmap={}, few_shot=self.few_shot,
                fallback_policy="auto_i2v",
            )
            self.assertEqual(t2_i2v["action"], "downgraded_to_i2v_fallback")
            self.assertEqual(shot.mode, "i2v_fallback")
            self.assertEqual(shot.status, "fallback_i2v")
            p2 = Path(shot.prompt_path).read_text(encoding="utf-8")
            self.assertTrue(validate_i2va_prompt(p2).valid)

            # Attempt 3 in i2v_fallback passes -> approved!
            shot.attempts.append(
                AttemptRecord(
                    attempt_no=3,
                    mode="i2v_fallback",
                    seed=shot.current_seed,
                    aligned_video_path="a3.mp4",
                    aligned_video_sha256="deadbeef",
                ).to_dict()
            )
            pass_qa = QAResult(
                passed=True,
                overall_score=9.2,
                identity_replaced=True,
                hair_accessory_consistent=True,
                anatomy_clean=True,
                text_accurate=True,
                failure_type="none",
                feedback_en="Clean GPT identity and smooth motion.",
            )
            t3 = apply_qa_state_transition(
                cfg=cfg, paths=paths, shot=shot, qa=pass_qa, lib=self.lib, cmap={}, few_shot=self.few_shot
            )
            self.assertEqual(t3["action"], "approved")
            self.assertEqual(shot.status, "approved")
            self.assertEqual(shot.approved_attempt, 3)
            self.assertEqual(shot.approved_video, "a3.mp4")

            # Max total attempts escalation -> needs_human
            shot_h = ShotUnit(
                id="099", index=99, start_frame=0, end_frame=56, frames=56,
                start_seconds=0.0, end_seconds=2.33, model_frames=56, mode="i2v_fallback",
                cast=["gpt@school"], max_total_attempts=2,
                attempts=[
                    AttemptRecord(attempt_no=1, mode="ref2va", seed=1).to_dict(),
                    AttemptRecord(attempt_no=2, mode="i2v_fallback", seed=2).to_dict(),
                ],
            )
            th = apply_qa_state_transition(
                cfg=cfg, paths=paths, shot=shot_h, qa=fail_qa, lib=self.lib, cmap={}, few_shot=self.few_shot
            )
            self.assertEqual(th["action"], "needs_human")
            self.assertEqual(shot_h.status, "needs_human")


if __name__ == "__main__":
    unittest.main()
