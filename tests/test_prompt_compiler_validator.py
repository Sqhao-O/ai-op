"""Tests for MiniMax H3 prompt compilation (Ref2VA/I2VA/FL2VA), SSoT in-place patching, and strict validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from op_agent.cast_library import CharacterLibrary
from op_agent.config import ProjectPaths, RuntimeConfig
from op_agent.models import QAResult, ShotUnit
from op_agent.prompt_compiler import (
    FewShotLibrary,
    apply_surgical_qa_revision,
    compile_shot_prompt,
    load_or_compile_prompt_ssot,
    patch_prompt_file_in_place,
)
from op_agent.prompt_validator import validate_fl2va_prompt, validate_i2va_prompt, validate_ref2va_prompt


class TestPromptCompilerAndValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = RuntimeConfig.load()
        self.lib = CharacterLibrary(self.cfg.library_dir)
        self.few_shot = FewShotLibrary(self.cfg.prompts_fewshot_dir)

    def test_few_shot_library_loads_59_golden_prompts(self) -> None:
        self.assertGreaterEqual(len(self.few_shot.examples), 59)
        retrieved = self.few_shot.retrieve(num_refs=2, has_credits=True, k=3)
        self.assertEqual(len(retrieved), 3)
        for ex in retrieved:
            self.assertNotIn("text_replacements:", ex.text)

    def test_compile_and_validate_ref2va_with_multi_cast_and_in_video_credits(self) -> None:
        shot = ShotUnit(
            id="017",
            index=17,
            start_frame=100,
            end_frame=150,
            frames=50,
            start_seconds=4.17,
            end_seconds=6.25,
            model_frames=56,
            mode="ref2va",
            cast=["deepseek@school", "claude@school"],
            source_characters=["blue-haired girl on the left", "red-haired girl on the right"],
            description_en="Both girls turn toward the sunlit classroom window and smile.",
            camera_motion_en="The camera pushes in smoothly from a medium two-shot.",
            credits=[
                {
                    "role": "Director",
                    "original_text": "監督 北村翔太郎",
                    "replacement_text": "导演 梁文锋",
                    "orientation": "vertical_upright",
                    "position_hint": "on the right margin",
                    "mode": "in_video",
                }
            ],
        )
        prompt, report, resolved = compile_shot_prompt(self.cfg, self.lib, shot, {}, self.few_shot)
        self.assertTrue(report.valid, f"Ref2VA validation failed: {report.errors}")
        self.assertEqual(len(resolved), 2)
        self.assertEqual(report.referenced_pictures, [1, 2])
        self.assertIn('"导演 梁文锋"', prompt)
        self.assertNotIn("text_replacements:", prompt)

    def test_anti_garble_overlay_credits_instruct_h3_to_erase_not_diffuse(self) -> None:
        shot = ShotUnit(
            id="018",
            index=18,
            start_frame=150,
            end_frame=200,
            frames=50,
            start_seconds=6.25,
            end_seconds=8.34,
            model_frames=56,
            mode="ref2va",
            cast=["deepseek@school"],
            description_en="DeepSeek walks along the river embankment.",
            credits=[
                {
                    "role": "Director",
                    "original_text": "監督 北村翔太郎",
                    "replacement_text": "导演 梁文锋",
                    "mode": "overlay",
                    "position_hint": "right margin",
                }
            ],
        )
        prompt, report, _ = compile_shot_prompt(
            self.cfg, self.lib, shot, {}, self.few_shot, text_policy="replace_overlay"
        )
        self.assertTrue(report.valid, f"Ref2VA erase-for-overlay prompt failed: {report.errors}")
        self.assertIn("cleanly erased", prompt.lower())
        # Must NOT ask H3 video diffusion to hallucinate small overlay credit letters
        self.assertNotIn('"导演 梁文锋"', prompt)

    def test_compile_and_validate_merged_multi_shot_ref2va(self) -> None:
        shot = ShotUnit(
            id="024-026",
            index=24,
            start_frame=200,
            end_frame=290,
            frames=90,
            start_seconds=8.34,
            end_seconds=12.09,
            model_frames=90,
            mode="ref2va",
            cast=["gemini@school"],
            internal_cuts=[30, 62],
            merged_from=["024", "025", "026"],
            description_en="Gemini runs across the rooftop track in rapid three-angle cuts.",
        )
        prompt, report, _ = compile_shot_prompt(self.cfg, self.lib, shot, {}, self.few_shot)
        self.assertTrue(report.valid, f"Merged Ref2VA validation failed: {report.errors}")
        self.assertIn("[Shot 1]", prompt)
        self.assertIn("[Shot 2] At ", prompt)
        self.assertIn("[Shot 3] At ", prompt)

    def test_ref2va_validator_rejects_non_official_structures(self) -> None:
        bad_legacy = """subject_definitions:
<Video 1>: Original clip.
<Subject 1>: Girl from <Picture 1>.

summary:
[video editing + reference generation] The target video is an edited version of <Video 1>.

retention_analysis:
<Video 1>: partially_preserved, keep camera.
<Subject 1>: fully_preserved, keep face.

detailed_description:
Flat anime style.
[Shot 1] <Subject 1> smiles.

text_replacements:
- replace title with "AI OP"

overall_soundscape:
Silent.

non_diegetic_music:
N/A"""
        rep1 = validate_ref2va_prompt(bad_legacy, expected_picture_count=1)
        self.assertFalse(rep1.valid)
        self.assertTrue(any("text_replacements:" in e for e in rep1.errors))

        bad_order = """subject_definitions:
<Video 1>: Original clip.
<Subject 1>: Girl from <Picture 1>.

summary:
[video editing + reference generation] The target video is an edited version of <Video 1>.

detailed_description:
Flat anime style.
[Shot 1] <Subject 1> smiles.

retention_analysis:
<Video 1>: partially_preserved, keep camera.
<Subject 1>: fully_preserved, keep face.

overall_soundscape:
Silent.

non_diegetic_music:
N/A"""
        rep2 = validate_ref2va_prompt(bad_order, expected_picture_count=1)
        self.assertFalse(rep2.valid)
        self.assertTrue(any("exact 6 sections in order" in e for e in rep2.errors))

        valid_no_quote = """subject_definitions:
<Video 1>: Original clip.
<Subject 1>: Girl from <Picture 1>.

summary:
[video editing + reference generation] The target video is an edited version of <Video 1>.

retention_analysis:
<Video 1>: partially_preserved, keep camera.
<Subject 1>: fully_preserved, keep face.

detailed_description:
Flat anime style.
[Shot 1] <Subject 1> smiles.

overall_soundscape:
Silent.

non_diegetic_music:
N/A"""
        rep3 = validate_ref2va_prompt(valid_no_quote, expected_picture_count=1, expected_quoted_texts=["AI OP"])
        self.assertFalse(rep3.valid)
        self.assertTrue(any('"AI OP"' in e for e in rep3.errors))

    def test_compile_and_validate_i2va_prompt(self) -> None:
        shot = ShotUnit(
            id="041",
            index=41,
            start_frame=400,
            end_frame=456,
            frames=56,
            start_seconds=16.68,
            end_seconds=19.02,
            model_frames=56,
            mode="i2v_fallback",
            cast=["gpt@school"],
            description_en="GPT stands in the doorway looking toward the bright corridor.",
            camera_motion_en="The camera slowly pushes forward while breeze moves her silver hair.",
        )
        prompt, report, _ = compile_shot_prompt(self.cfg, self.lib, shot, {}, self.few_shot)
        self.assertTrue(report.valid, f"I2VA validation failed: {report.errors}")
        self.assertNotIn("<Video 1>", prompt)
        self.assertIn("integrated_multimodal_description:", prompt)
        self.assertIn("overall_soundscape:", prompt)
        self.assertIn("non_diegetic_music:", prompt)

    def test_compile_and_validate_fl2va_prompt(self) -> None:
        shot = ShotUnit(
            id="042",
            index=42,
            start_frame=456,
            end_frame=512,
            frames=56,
            start_seconds=19.02,
            end_seconds=21.35,
            model_frames=56,
            mode="fl2va",
            cast=["gemini@school"],
            description_en="Gemini turns from the window and raises her hand toward the sunlight.",
            camera_motion_en="The camera arcs smoothly around her as wind blows through her hair.",
        )
        prompt, report, _ = compile_shot_prompt(self.cfg, self.lib, shot, {}, self.few_shot)
        self.assertTrue(report.valid, f"FL2VA validation failed: {report.errors}")
        self.assertTrue(
            prompt.startswith(
                "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the "
            )
        )
        self.assertNotIn("<Video 1>", prompt)

        # Warn on FL2VA duration mismatch, and hard-reject <Video 1>
        bad_dur = validate_fl2va_prompt(prompt, expected_duration_sec=8.50)
        self.assertTrue(any("differs from expected" in w for w in bad_dur.warnings))
        bad_vid = validate_fl2va_prompt(prompt.replace("Picture 1:", "<Video 1> and Picture 1:"))
        self.assertFalse(bad_vid.valid)
        self.assertTrue(any("<Video 1>" in e for e in bad_vid.errors))

    def test_i2va_validator_rejects_static_poster_or_video_ref(self) -> None:
        static_bad = (
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
            "integrated_multimodal_description:\n"
            "[Shot 1] Anime illustration of <Picture 1> in a bright classroom with blue sky.\n\n"
            "overall_soundscape:\nN/A\n\n"
            "non_diegetic_music:\nN/A\n"
        )
        rep = validate_i2va_prompt(static_bad)
        self.assertFalse(rep.valid)
        self.assertTrue(any("static poster" in e.lower() for e in rep.errors))

    def test_prompt_ssot_preserves_crafted_prompt_and_patches_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = RuntimeConfig.load()
            cfg.projects_dir = Path(tmp)
            paths = ProjectPaths.for_project(cfg, "ssot_demo")
            paths.ensure_dirs()

            shot = ShotUnit(
                id="003",
                index=3,
                start_frame=0,
                end_frame=50,
                frames=50,
                start_seconds=0.0,
                end_seconds=2.08,
                model_frames=56,
                mode="ref2va",
                cast=["deepseek@school"],
                prompt_source="host_agent",
            )
            crafted = (
                "subject_definitions:\n"
                "<Video 1> is the original anime clip.\n"
                "<Subject 1> is DeepSeek from <Picture 1> replacing the original heroine.\n\n"
                "summary:\n"
                "[video editing + reference generation] The target video is an edited version of <Video 1>. "
                "<Subject 1> takes the place of the original girl with bespoke sunlit classroom bokeh.\n\n"
                "retention_analysis:\n"
                "<Video 1> (whole shot): partially_preserved - camera and classroom stay intact.\n"
                "<Subject 1> (appears in [Shot 1]): fully_preserved - whale hairclip and gradient hair kept.\n\n"
                "detailed_description:\n"
                "Clean 2D television anime cel shading.\n"
                "[Shot 1] 2D-animated, <Subject 1> glances out the sunlit window with bespoke Host-Agent detail.\n\n"
                "overall_soundscape:\nN/A\n\n"
                "non_diegetic_music:\nN/A\n"
            )
            pfile = paths.prompts_dir / "shot_003_ref2va.txt"
            pfile.write_text(crafted, encoding="utf-8")
            shot.prompt_path = str(pfile)

            loaded, report, _, loaded_path, src_tag = load_or_compile_prompt_ssot(
                cfg, paths, self.lib, shot, {}, self.few_shot
            )
            self.assertTrue(report.valid)
            self.assertEqual(loaded_path, pfile)
            self.assertEqual(src_tag, "host_agent")
            self.assertIn("bespoke Host-Agent detail", loaded)

            # In-place surgical patch appends 1 sentence without losing bespoke Host-Agent wording
            patched = patch_prompt_file_in_place(
                pfile,
                "ref2va",
                "Ensure the glowing blue whale hairclip stays clearly visible on her left bangs.",
            )
            self.assertIn("bespoke Host-Agent detail", patched)
            self.assertIn("glowing blue whale hairclip", patched)
            self.assertTrue(validate_ref2va_prompt(patched, expected_picture_count=1).valid)

    def test_surgical_one_sentence_qa_revision(self) -> None:
        shot = ShotUnit(
            id="005", index=5, start_frame=0, end_frame=50, frames=50,
            start_seconds=0.0, end_seconds=2.08, model_frames=56, cast=["deepseek@school"],
        )
        qa = QAResult(
            passed=False,
            overall_score=3.5,
            identity_replaced=False,
            hair_accessory_consistent=False,
            anatomy_clean=True,
            text_accurate=True,
            failure_type="identity_not_replaced",
            feedback_en="Original blue ribbon girl remained.",
            suggested_fix_sentence_en="",
        )
        resolved = [self.lib.resolve("deepseek@school")]
        sentence = apply_surgical_qa_revision(shot, qa, resolved, ["original blue-haired heroine"])
        self.assertEqual(len(shot.prompt_revisions), 1)
        self.assertIn("original blue-haired heroine", sentence)
        self.assertIn("<Subject 1>", sentence)
        self.assertIn("zero remaining original", sentence)


if __name__ == "__main__":
    unittest.main()
