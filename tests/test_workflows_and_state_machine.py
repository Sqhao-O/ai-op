"""Tests for ComfyUI workflow parameterization and the Ref2VA -> retry -> I2V fallback self-healing state machine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from op_agent.auto_qa import apply_qa_state_transition
from op_agent.cast_library import CharacterLibrary
from op_agent.config import ProjectPaths, RuntimeConfig
from op_agent.models import AttemptRecord, QAResult, ShotUnit
from op_agent.prompt_compiler import FewShotLibrary
from op_agent.prompt_validator import validate_i2va_prompt, validate_ref2va_prompt
from op_agent.workflows import (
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

    def test_ref2va_workflow_dynamic_ref_image_wiring(self) -> None:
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
            )
            cond = wf["104"]["inputs"]
            ref_keys = sorted(k for k in cond if k.startswith("ref_images."))
            self.assertEqual(len(ref_keys), count)
            for idx, name in enumerate(refs):
                node_id = str(200 + idx)
                self.assertEqual(cond[f"ref_images.ref_image_{idx}"], [node_id, 0])
                self.assertEqual(wf[node_id]["inputs"]["image"], name)
            self.assertEqual(wf["210"]["inputs"]["file"], "ref_56f.mp4")

        # Invalid H3 frame count (not 17k+5) must fail
        with self.assertRaises(ValueError):
            build_h3_ref2va_workflow(
                cfg=self.cfg, prompt="x", video_name="a.mp4", ref_image_names=[], filename_prefix="p", length=60
            )

    def test_i2v_redraw_and_seedvr2_workflows(self) -> None:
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

        wf_redraw = build_redraw_workflow(
            cfg=self.cfg,
            source_image_name="frame0.png",
            ref_image_names=["deepseek.png", "claude.png"],
            prompt="redraw prompt",
            filename_prefix="op_agent/test/redraw",
        )
        self.assertEqual(wf_redraw["10"]["inputs"]["image"], "frame0.png")
        self.assertEqual(wf_redraw["11"]["inputs"]["image"], "deepseek.png")
        self.assertEqual(wf_redraw["102"]["inputs"]["image"], "claude.png")

        wf_1080 = build_seedvr2_workflow(cfg=self.cfg, video_name="in.mp4", filename_prefix="up1080", width=1920, height=1080)
        wf_4k = build_seedvr2_workflow(cfg=self.cfg, video_name="in.mp4", filename_prefix="up4k", width=3840, height=2160)
        self.assertEqual(wf_1080["20"]["inputs"]["unet_name"], self.cfg.comfy.seedvr2_unet_1080p)
        self.assertEqual(wf_4k["20"]["inputs"]["unet_name"], self.cfg.comfy.seedvr2_unet_4k)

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
                max_total_attempts=4,
            )

            # Attempt 1 fails identity -> retry_ref2va with mutated seed + 1 surgical sentence
            shot.attempts.append(AttemptRecord(attempt_no=1, mode="ref2va", seed=1000, aligned_video_path="a1.mp4").to_dict())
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

            # Attempt 2 fails identity again -> reaches fallback_threshold=2 -> auto-downgrade to i2v_fallback!
            shot.attempts.append(AttemptRecord(attempt_no=2, mode="ref2va", seed=2009, aligned_video_path="a2.mp4").to_dict())
            t2 = apply_qa_state_transition(
                cfg=cfg, paths=paths, shot=shot, qa=fail_qa, lib=self.lib, cmap={}, few_shot=self.few_shot
            )
            self.assertEqual(t2["action"], "downgraded_to_i2v_fallback")
            self.assertEqual(shot.mode, "i2v_fallback")
            self.assertEqual(shot.status, "fallback_i2v")
            self.assertEqual(shot.ref2va_failures, 2)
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

            # Also verify max_total_attempts escalation -> needs_human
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
