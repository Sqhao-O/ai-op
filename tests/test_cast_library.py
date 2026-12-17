"""Tests for the dual-layer `char_id@variant` character asset library and 18-character migration."""

from __future__ import annotations

import unittest
from pathlib import Path

from op_agent.cast_library import CharacterLibrary, parse_char_ref
from op_agent.config import RuntimeConfig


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
            # Identity and outfit must be cleanly decoupled
            self.assertNotIn("pleated school skirt", resolved.profile.core_appearance_en.lower())
            self.assertIn("school", resolved.variant.outfit_en.lower())

    def test_alias_and_default_variant_resolution(self) -> None:
        r1 = self.lib.resolve("deepseek")
        r2 = self.lib.resolve("深度求索@school")
        r3 = self.lib.resolve("chatgpt@school")
        self.assertEqual(r1.ref, "deepseek@school")
        self.assertEqual(r2.ref, "deepseek@school")
        self.assertEqual(r3.ref, "gpt@school")

    def test_parse_char_ref(self) -> None:
        self.assertEqual(parse_char_ref("Gemini@Idol"), ("gemini", "idol"))
        self.assertEqual(parse_char_ref("claude"), ("claude", "school"))
        with self.assertRaises(ValueError):
            parse_char_ref("   ")
        with self.assertRaises(ValueError):
            parse_char_ref("claude@")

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


if __name__ == "__main__":
    unittest.main()
