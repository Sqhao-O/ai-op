"""Tests for the dual-layer `char_id@variant` library, staging pack QA, extra angle refs, and image backends."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from op_agent.cast_library import CharacterLibrary, parse_char_angle_ref, parse_char_ref
from op_agent.config import RuntimeConfig
from op_agent.image_backends import normalize_image_aspect_ratio, resolve_image_backend


class TestCharacterLibrary(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = RuntimeConfig.load()
        self.lib = CharacterLibrary(self.cfg.library_dir)

    def test_all_18_migrated_school_characters_present(self) -> None:
        chars = self.lib.list_characters()
        self.assertEqual(len(chars), 18)
        expected_ids = {
            "gpt", "deepseek", "gemini", "claude", "minimax", "kimi",
            "grok", "qwen", "mistral", "perplexity", "glm", "doubao",
            "copilot", "llama", "ernie", "hunyuan", "cohere", "spark",
        }
        self.assertEqual({c.char_id for c in chars}, expected_ids)
        for c in chars:
            resolved = self.lib.resolve(f"{c.char_id}@school")
            self.assertTrue(resolved.image_path.is_file(), f"Missing image for {resolved.ref}")
            self.assertEqual(len(resolved.variant.image_sha256), 64)
            self.assertNotIn("pleated school skirt", resolved.profile.core_appearance_en.lower())
            self.assertIn("school", resolved.variant.outfit_en.lower())

    def test_alias_and_default_variant_resolution(self) -> None:
        r1 = self.lib.resolve("deepseek")
        r2 = self.lib.resolve("深度求索@school")
        r3 = self.lib.resolve("chatgpt@school")
        self.assertEqual(r1.ref, "deepseek@school")
        self.assertEqual(r2.ref, "deepseek@school")
        self.assertEqual(r3.ref, "gpt@school")

    def test_parse_char_ref_and_angle_ref(self) -> None:
        self.assertEqual(parse_char_ref("Gemini@Idol"), ("gemini", "idol"))
        self.assertEqual(parse_char_ref("claude"), ("claude", "school"))
        self.assertEqual(parse_char_angle_ref("DeepSeek@School:Side"), ("deepseek", "school", "side"))
        self.assertEqual(parse_char_angle_ref("claude:back"), ("claude", "school", "back"))
        with self.assertRaises(ValueError):
            parse_char_ref("   ")
        with self.assertRaises(ValueError):
            parse_char_ref("claude@")
        with self.assertRaises(ValueError):
            parse_char_angle_ref("claude@school:")

    def test_missing_variant_gives_actionable_hint(self) -> None:
        with self.assertRaises(KeyError) as ctx:
            self.lib.resolve("gemini@cyberpunk_mecha")
        self.assertIn("op-agent char generate-variant gemini@cyberpunk_mecha", str(ctx.exception))

    def test_generate_variant_dry_run(self) -> None:
        res = self.lib.generate_variant(
            self.cfg,
            "gemini@idol",
            "sparkling pastel blue-violet idol stage dress with four-point star ribbons and white stage boots",
            outfit_zh="蓝紫星芒偶像演出服",
            dry_run=True,
        )
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["target_ref"], "gemini@idol")
        self.assertEqual(res["base_ref"], "gemini@school")
        self.assertIn("purple cat ears", res["prompt"])
        self.assertIn("idol stage dress", res["prompt"])
        self.assertIn("40", res["workflow_preview"])
        self.assertEqual(res["workflow_preview"]["30"]["inputs"]["height"], 1536)
        # Single-portrait variant redraw must NOT duplicate-stitch the base portrait
        self.assertEqual(res["workflow_preview"]["13"]["inputs"]["pixels"], ["10", 0])

    def test_pack_staging_approve_reject_and_extra_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_lib_dir = Path(tmp) / "characters"
            for cid in ("deepseek", "claude"):
                shutil.copytree(self.cfg.library_dir / cid, tmp_lib_dir / cid)
            iso_lib = CharacterLibrary(tmp_lib_dir)

            # 1. Batch generate-pack in host_agent mode writes staging task manifests without touching character.json
            pack_res = iso_lib.generate_pack(
                self.cfg,
                "idol",
                "pastel stage idol dress with glowing ribbon accents",
                char_ids=["deepseek", "claude"],
                backend="host_agent",
            )
            self.assertEqual(pack_res["count"], 2)
            self.assertEqual(pack_res["pending_host_agent"], 2)
            self.assertTrue(Path(pack_res["pack_manifest_path"]).is_file())
            with self.assertRaises(KeyError):
                iso_lib.resolve("deepseek@idol")

            # 2. Drop a synthetic portrait into staging and approve with aspect normalization
            staged_ds = iso_lib.staging_dir("idol") / "deepseek.png"
            Image.new("RGB", (800, 800), (40, 120, 220)).save(staged_ds)
            app_res = iso_lib.approve_variant("deepseek@idol", normalize_portrait=True)
            self.assertEqual(app_res["status"], "approved")
            resolved_idol = iso_lib.resolve("deepseek@idol")
            self.assertTrue(resolved_idol.image_path.is_file())
            with Image.open(resolved_idol.image_path) as im:
                self.assertEqual(im.size, (1024, 1536))

            # 3. Reject claude@idol leaves character.json untouched
            rej_res = iso_lib.reject_variant("claude@idol", reason="hair accessory drift")
            self.assertEqual(rej_res["status"], "rejected")
            with self.assertRaises(KeyError):
                iso_lib.resolve("claude@idol")

            # 4. Attach auxiliary angle ref (`deepseek@idol:side`) and resolve it
            side_src = Path(tmp) / "side_view.png"
            Image.new("RGB", (512, 768), (50, 130, 210)).save(side_src)
            iso_lib.add_extra_ref("deepseek@idol", "side", side_src)
            rc, img_path, angle = iso_lib.resolve_image_ref("deepseek@idol:side")
            self.assertEqual(rc.ref, "deepseek@idol")
            self.assertEqual(angle, "side")
            self.assertTrue(img_path.is_file())
            self.assertEqual(img_path.name, "idol_side.png")

    def test_image_backend_priority_and_aspect_normalization(self) -> None:
        cfg = RuntimeConfig.load()
        cfg.llm.gemini_api_key = ""
        cfg.llm.image_api_key = ""
        self.assertEqual(resolve_image_backend(cfg, "auto", allow_host_agent=True), "host_agent")
        self.assertEqual(resolve_image_backend(cfg, "auto", allow_host_agent=False), "comfyui")

        cfg.llm.gemini_api_key = "fake_gemini_key"
        self.assertEqual(resolve_image_backend(cfg, "auto", allow_host_agent=True), "host_agent")
        self.assertEqual(resolve_image_backend(cfg, "auto", allow_host_agent=False), "gemini")

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "wide.png"
            dst = Path(tmp) / "norm.png"
            Image.new("RGB", (1600, 1200), (10, 20, 30)).save(src)
            normalize_image_aspect_ratio(src, dst, 1024, 576)
            with Image.open(dst) as im:
                self.assertEqual(im.size, (1024, 576))


if __name__ == "__main__":
    unittest.main()
