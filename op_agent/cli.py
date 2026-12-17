"""Agent-First CLI (`op-agent`) with strict `--json` structured stdout and file-only logging."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .assembler import assemble_project, build_comparison_video
from .auto_cast import apply_cast_decisions, auto_cast_with_vlm, export_cast_manifest, set_shot_override
from .auto_qa import apply_qa_reviews, approve_shot_attempt, export_pending_qa, run_auto_qa
from .cast_library import CharacterLibrary, migrate_legacy_cast
from .comfy_client import ComfyClient
from .config import ProjectPaths, RuntimeConfig
from .credits_overlay import apply_credits_overlay
from .gpu_guard import GPUSafetyStop, probe_gpu_telemetry
from .gpu_tuner import run_gpu_tuning
from .models import CharacterProfile
from .prompt_compiler import export_prompt_context
from .prompt_validator import validate_h3_prompt
from .renderer import compile_project_prompts, render_project
from .slicer import edit_cuts, init_project, parse_cli_mapping_spec, slice_project
from .upscaler import (
    export_upscale_master,
    import_external_upscaled,
    patch_upscaled_shots,
    upscale_project,
)
from .utils import close_logger_handlers, configure_logger, emit_result, read_json, read_yaml, safe_slug


def _shared_flags_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit clean single-object JSON to stdout")
    p.add_argument("--verbose", action="store_true", default=argparse.SUPPRESS, help="Enable debug logging")
    p.add_argument("--config-file", type=Path, default=argparse.SUPPRESS, help="Path to server config.yaml")
    p.add_argument("--env-file", type=Path, default=argparse.SUPPRESS, help="Path to .env file")
    return p


def _build_parser() -> argparse.ArgumentParser:
    shared = _shared_flags_parser()
    parser = argparse.ArgumentParser(
        prog="op-agent",
        description="Headless Linux Agent-First Anime OP -> AI Girl Automated Production Pipeline",
    )
    parser.add_argument("--json", action="store_true", default=False, help="Emit clean single-object JSON to stdout")
    parser.add_argument("--verbose", action="store_true", default=False, help="Enable debug logging")
    parser.add_argument("--config-file", type=Path, default=None, help="Path to server config.yaml")
    parser.add_argument("--env-file", type=Path, default=None, help="Path to .env file")

    sub = parser.add_subparsers(dest="command", required=True)

    # 0. tune (single-GPU & ComfyUI utilization profiler)
    p_tune = sub.add_parser("tune", parents=[shared], help="Probe single-GPU & ComfyUI capabilities and recommend utilization tuning")
    p_tune.add_argument("--project", type=str, default=None, help="Optional project ID to store runtime/gpu_tuning.json")
    p_tune.add_argument("--apply", action="store_true", help="Write recommended render/upscale tuning into project.yaml")
    p_tune.add_argument("--no-comfy", action="store_true", help="Skip ComfyUI HTTP capability probe")

    # 1. init
    p_init = sub.add_parser("init", parents=[shared], help="Initialize an isolated project directory")
    p_init.add_argument("--project", required=True, help="Project ID (isolated under projects/<project_id>/)")
    p_init.add_argument("--source", type=Path, help="Path to source anime OP video")
    p_init.add_argument("--config", type=Path, help="Optional declarative project.yaml specification")
    p_init.add_argument(
        "--map",
        dest="mappings",
        action="append",
        default=[],
        help="Character mapping 'source_name|appearance=char_id@variant' (repeatable)",
    )
    p_init.add_argument(
        "--text-policy",
        choices=["ncop_skip", "keep", "erase", "replace_overlay"],
        default=None,
        help="Credits/subtitle handling policy (default: ncop_skip)",
    )
    p_init.add_argument("--width", type=int, default=1024, help="H3 working width (multiple of 32)")
    p_init.add_argument("--height", type=int, default=576, help="H3 working height (multiple of 32)")
    p_init.add_argument("--steps", type=int, default=20, help="H3 diffusion steps")
    p_init.add_argument("--scene-threshold", type=float, default=0.24, help="FFmpeg scene cut detection threshold")
    p_init.add_argument("--min-shot-frames", type=int, default=5, help="Minimum frames between cuts")
    p_init.add_argument("--fallback-threshold", type=int, default=2, help="Consecutive Ref2VA identity failures before fallback")
    p_init.add_argument("--max-attempts", type=int, default=4, help="Maximum total attempts before flagging needs_human")
    p_init.add_argument("--overwrite", action="store_true", help="Overwrite existing project metadata")

    # 2. slice
    p_slice = sub.add_parser("slice", parents=[shared], help="Detect cuts, auto-split >362f shots, slice raw clips, and export contact/boundary strips")
    p_slice.add_argument("--project", required=True, help="Project ID")
    p_slice.add_argument("--threshold", type=float, default=None, help="Override scene detection threshold")
    p_slice.add_argument("--min-gap", type=int, default=None, help="Override minimum frame gap between cuts")
    p_slice.add_argument("--cuts", type=str, default=None, help="Manual comma-separated cut frame indices (e.g. '48,120,240')")
    p_slice.add_argument("--use-scenedetect", action="store_true", help="Use optional PySceneDetect ContentDetector if installed")
    p_slice.add_argument("--no-auto-split", action="store_true", help="Disable automatic splitting of shots exceeding H3's 362-frame ceiling")
    p_slice.add_argument("--no-boundaries", action="store_true", help="Skip generating cut boundary verification strips")
    p_slice.add_argument("--no-clips", action="store_true", help="Skip writing raw shot mp4 slices")

    # 2b. edit-cuts (non-destructive incremental cut adjustment)
    p_ec = sub.add_parser("edit-cuts", parents=[shared], help="Non-destructively split, merge, delete, or shift shot cut boundaries")
    p_ec.add_argument("--project", required=True, help="Project ID")
    p_ec.add_argument("--split-shot", type=str, default=None, help="Split shot at global frame index: 'SHOT_ID:FRAME' (e.g. '002:48')")
    p_ec.add_argument("--merge-shots", type=str, default=None, help="Merge contiguous shots into one single-cut shot: 'START_ID-END_ID'")
    p_ec.add_argument("--delete-cut", type=int, default=None, help="Delete an interior cut boundary frame index, joining its two adjacent shots")
    p_ec.add_argument("--adjust-cut", type=str, default=None, help="Move an interior cut boundary: 'OLD_FRAME:NEW_FRAME'")

    # 3. auto-cast
    p_cast = sub.add_parser("auto-cast", parents=[shared], help="Identify original characters per shot via VLM or host-Agent manifest")
    p_cast.add_argument("--project", required=True, help="Project ID")
    p_cast.add_argument("--export-manifest", nargs="?", const="__DEFAULT__", default=None, help="Export contact-sheet manifest JSON for host Agent")
    p_cast.add_argument("--apply-decisions", type=Path, default=None, help="Apply host-Agent cast decisions JSON file")
    p_cast.add_argument("--batch-size", type=int, default=4, help="Shots per VLM call")
    p_cast.add_argument("--shots", type=str, default=None, help="Optional shot ID subset (e.g. '001-010,015')")
    p_cast.add_argument("--dry-run", action="store_true", help="Simulate deterministic cast assignment without calling VLM API")

    # 4. set-shot
    p_set = sub.add_parser("set-shot", parents=[shared], help="Batch override shot cast/mode/extra-refs/credits/FL2VA/I2V-segments or merge shots")
    p_set.add_argument("--project", required=True, help="Project ID")
    p_set.add_argument("--shots", type=str, default=None, help="Shot selector (e.g. '002,003,005-007')")
    p_set.add_argument("--cast", type=str, default=None, help="Comma-separated char_id@variant in left-to-right order ('' to clear)")
    p_set.add_argument("--extra-refs", type=str, default=None, help="Comma-separated extra angle refs (e.g. 'deepseek@school:side') or image paths ('' to clear)")
    p_set.add_argument("--source-chars", type=str, default=None, help="Pipe-separated ('|') original character appearance descriptions")
    p_set.add_argument("--mode", choices=["ref2va", "fl2va", "i2v_fallback", "passthrough", "static_card"], default=None)
    p_set.add_argument("--description", type=str, default=None, help="English scene/action description")
    p_set.add_argument("--camera", type=str, default=None, help="English camera motion description")
    p_set.add_argument("--credits-json", type=str, default=None, help="JSON list of credit replacement objects or path to JSON file")
    p_set.add_argument(
        "--text-action",
        choices=["", "ncop_skip", "keep", "erase", "replace_overlay", "static_card"],
        default=None,
        help="Per-shot override of project text_policy",
    )
    p_set.add_argument("--static-card-image", type=str, default=None, help="Path to pre-rendered static card PNG")
    p_set.add_argument("--static-card-prompt", type=str, default=None, help="Prompt for generating static card PNG")
    p_set.add_argument("--fl2va-first", type=str, default=None, help="Path to pre-rendered FL2VA first keyframe PNG")
    p_set.add_argument("--fl2va-last", type=str, default=None, help="Path to pre-rendered FL2VA last keyframe PNG")
    p_set.add_argument("--i2v-segments-json", type=str, default=None, help="JSON list of multi-segment I2V splits or path to JSON file")
    p_set.add_argument("--dissolve-tail-json", type=str, default=None, help="JSON object {start_frame,end_frame,source_from} for I2V tail dissolve")
    p_set.add_argument("--merge", type=str, default=None, help="Merge contiguous shot range (e.g. '024-026') into one multi-shot unit")

    # 5a. export-prompt-context (Host-Agent SSoT prompt authoring bundle)
    p_epc = sub.add_parser("export-prompt-context", parents=[shared], help="Export contact sheets, cast specs, H3 specs, and Top-K Few-Shot prompts for Host-Agent authoring")
    p_epc.add_argument("--project", required=True, help="Project ID")
    p_epc.add_argument("--shots", type=str, default=None, help="Optional shot selector")
    p_epc.add_argument("--top-k", type=int, default=2, help="Number of matched Few-Shot golden prompts per shot")
    p_epc.add_argument("--out", type=Path, default=None, help="Optional custom output JSON path")

    # 5b. compile-prompts
    p_comp = sub.add_parser("compile-prompts", parents=[shared], help="Compile and strictly validate official MiniMax H3 prompts")
    p_comp.add_argument("--project", required=True, help="Project ID")
    p_comp.add_argument("--shots", type=str, default=None, help="Optional shot selector")
    p_comp.add_argument("--use-llm", action="store_true", help="Allow LLM enrichment gated by strict H3 validator")
    p_comp.add_argument("--overwrite", action="store_true", help="Recompile existing on-disk prompts")

    # 6. validate-prompt
    p_val = sub.add_parser("validate-prompt", parents=[shared], help="Strictly validate a Ref2VA, I2VA, or FL2VA prompt file")
    p_val.add_argument("--file", type=Path, required=True, help="Path to H3 prompt .txt file")
    p_val.add_argument("--mode", choices=["ref2va", "i2va", "fl2va"], required=True, help="Prompt mode")
    p_val.add_argument("--expected-pictures", type=int, default=None, help="Expected number of <Picture N> reference portraits")
    p_val.add_argument("--expected-text", action="append", default=[], help="Expected verbatim quoted credit/subtitle text (repeatable)")
    p_val.add_argument("--expected-duration", type=float, default=None, help="Expected FL2VA clip duration in seconds for end-frame timestamp check")
    p_val.add_argument("--expect-audio-ref", action="store_true", help="Require <Audio 1> binding in subject_definitions")

    # 7. render
    p_ren = sub.add_parser("render", parents=[shared], help="Render shots on headless ComfyUI with stage grouping, CPU-GPU overlap, and Prompt SSoT")
    p_ren.add_argument("--project", required=True, help="Project ID")
    p_ren.add_argument("--shots", type=str, default=None, help="Optional shot selector")
    p_ren.add_argument("--dry-run", action="store_true", help="Validate Prompt SSoT & generate ComfyUI workflow JSONs without calling ComfyUI")
    p_ren.add_argument("--force", action="store_true", help="Force re-rendering even if shot is already rendered/approved")
    p_ren.add_argument(
        "--redraw-backend",
        choices=["auto", "host_agent", "gemini", "openai", "comfyui"],
        default="auto",
        help="Backend for FL2VA / I2V keyframe redraw & static card generation (default: auto = host_agent -> gemini -> openai -> comfyui)",
    )

    # 8. auto-qa
    p_qa = sub.add_parser("auto-qa", parents=[shared], help="Run VLM or host-Agent QA review and Ref2VA -> FL2VA / I2V self-healing")
    p_qa.add_argument("--project", required=True, help="Project ID")
    p_qa.add_argument("--shots", type=str, default=None, help="Optional shot selector")
    p_qa.add_argument("--export-pending", nargs="?", const="__DEFAULT__", default=None, help="Export pending QA grids + SSIM metrics manifest JSON for host Agent")
    p_qa.add_argument("--apply-review", type=Path, default=None, help="Apply host-Agent QA reviews JSON file through state machine")
    p_qa.add_argument("--auto-heal", action="store_true", help="Automatically loop render -> QA -> retry / fallback until converged")
    p_qa.add_argument("--max-rounds", type=int, default=4, help="Maximum self-healing loop rounds")
    p_qa.add_argument(
        "--fallback-policy",
        choices=["recommend", "auto_i2v", "auto_fl2va"],
        default=None,
        help="Policy when Ref2VA reaches fallback_threshold (default: 'recommend' for Agent review, 'auto_i2v' for --auto-heal)",
    )
    p_qa.add_argument("--redraw-backend", choices=["auto", "host_agent", "gemini", "openai", "comfyui"], default="auto")
    p_qa.add_argument("--dry-run", action="store_true", help="Simulate VLM QA pass without calling external VLM API")

    # 8b. approve (lock any historical attempt)
    p_app = sub.add_parser("approve", parents=[shared], help="Manually approve and lock a specific historical attempt (or latest attempt) for a shot")
    p_app.add_argument("--project", required=True, help="Project ID")
    p_app.add_argument("--shot", required=True, help="Shot ID (e.g. '004')")
    p_app.add_argument("--attempt", type=int, default=None, help="Attempt number to approve (defaults to latest attempt)")
    p_app.add_argument("--note", type=str, default="", help="Optional approval note")

    # 9. assemble
    p_asm = sub.add_parser("assemble", parents=[shared], help="Verify frame alignment, concat approved shots, mux lossless audio, and build HTML QA report")
    p_asm.add_argument("--project", required=True, help="Project ID")
    p_asm.add_argument("--allow-unapproved", action="store_true", help="Allow partial preview assembly using raw/rendered fallbacks")
    p_asm.add_argument("--no-master", action="store_true", help="Skip building native high-res master video")
    p_asm.add_argument("--comparison", action="store_true", help="Also build side-by-side Original vs AI OP comparison video")
    p_asm.add_argument("--comparison-layout", choices=["540p", "1080p", "4k"], default="540p", help="Comparison layout when --comparison is set")
    p_asm.add_argument("--skip-html-report", action="store_true", help="Skip generating output/qa_report.html")

    # 10. upscale (local SeedVR2 / ComfyUI Anime Model / Real-CUGAN + external master export/import/patch)
    p_up = sub.add_parser("upscale", parents=[shared], help="Upscale to 1080p/4K (SeedVR2 / comfy_model / Real-CUGAN) or export/import/patch external upscaler videos")
    p_up.add_argument("--project", required=True, help="Project ID")
    p_up.add_argument("--input", type=Path, default=None, help="Optional custom input video path")
    p_up.add_argument("--target", choices=["1080p", "4k"], default="1080p", help="Target output resolution")
    p_up.add_argument(
        "--backend",
        choices=["seedvr2", "comfy_model", "realcugan", "passthrough"],
        default="seedvr2",
        help="Super-resolution engine (`passthrough` is valid with --patch-shots)",
    )
    p_up.add_argument("--anime-model", type=str, default=None, help="Model filename for --backend comfy_model (e.g. 2x_AnimeJaNai_HD_V3_Compact.pth)")
    p_up.add_argument("--chunk-frames", type=int, default=None, help="SeedVR2 frames per temporal chunk (default: VRAM-adaptive)")
    p_up.add_argument("--temporal-overlap", type=int, default=2, help="SeedVR2 overlap frames between chunks")
    p_up.add_argument("--seed", type=int, default=2609240900, help="SeedVR2 base seed")
    p_up.add_argument("--whole-video", action="store_true", help="Upscale assembled video in one pass instead of shot-aware mode")
    p_up.add_argument("--export-master", action="store_true", help="Export clean BT.709/ProRes master for external upscaler (e.g. Topaz Astra 2)")
    p_up.add_argument("--master-format", choices=["h264_bt709", "prores"], default="h264_bt709", help="Export format for --export-master")
    p_up.add_argument("--import-upscaled", type=Path, default=None, help="Import externally upscaled video, verify frame count, and remux original audio")
    p_up.add_argument("--import-label", type=str, default="external", help="Label suffix for imported upscaled output")
    p_up.add_argument("--patch-shots", type=str, default=None, help="Replace ONLY selected shots (e.g. '005,012-014') inside --base-video")
    p_up.add_argument("--base-video", type=Path, default=None, help="Base upscaled video path for --patch-shots")
    p_up.add_argument("--dry-run", action="store_true", help="Generate and validate upscale workflow JSONs without executing")

    # 10b. overlay-credits (post-upscale zero-garble vector credits)
    p_oc = sub.add_parser("overlay-credits", parents=[shared], help="Composite crisp vector RGBA staff credits post-upscale with frame-exact timing & bit-locked audio")
    p_oc.add_argument("--project", required=True, help="Project ID")
    p_oc.add_argument("--input", type=Path, default=None, help="Input assembled or upscaled video (defaults to highest-res output)")
    p_oc.add_argument("--output", type=Path, default=None, help="Output video path")
    p_oc.add_argument("--credits-json", type=str, default=None, help="Optional JSON list (or JSON file path) overriding timed credit overlays")
    p_oc.add_argument("--crf", type=int, default=10, help="H.264 CRF quality (default: 10)")
    p_oc.add_argument("--dry-run", action="store_true", help="Render overlay PNGs and preview FFmpeg filtergraph without encoding")

    # 10c. compare (4K dual-1080p / 1080p / 540p side-by-side comparison)
    p_cmp = sub.add_parser("compare", parents=[shared], help="Build Original vs AI Girl OP side-by-side comparison video (supports 4K 3840x2160 dual-1080p)")
    p_cmp.add_argument("--project", required=True, help="Project ID")
    p_cmp.add_argument("--input", type=Path, default=None, help="AI Girl OP video path (defaults to highest-res final output)")
    p_cmp.add_argument("--layout", choices=["4k", "1080p", "540p"], default="4k", help="Output resolution layout (default: 4k)")
    p_cmp.add_argument("--output", type=Path, default=None, help="Optional custom output video path")

    # 11. char (global dual-layer library management + batch pack staging/QA)
    p_char = sub.add_parser("char", parents=[shared], help="Manage global char_id@variant reusable character asset library")
    char_sub = p_char.add_subparsers(dest="char_command", required=True)

    p_cl = char_sub.add_parser("list", parents=[shared], help="List all characters and available costume variants")
    p_cl.add_argument("--variant", type=str, default=None, help="Filter to characters that have this variant")

    p_cs = char_sub.add_parser("show", parents=[shared], help="Show full profile and resolved portrait for char_id[@variant]")
    p_cs.add_argument("ref", help="Character reference (e.g. deepseek@school or gemini)")

    p_cm = char_sub.add_parser("migrate", parents=[shared], help="Migrate legacy 18 AI girls from cast/ into library/characters/ (@school)")
    p_cm.add_argument("--no-overwrite", action="store_true", help="Do not overwrite existing school.png files")

    p_ca = char_sub.add_parser("add", parents=[shared], help="Register a new character (or add a variant image) into library/characters/")
    p_ca.add_argument("--char-id", required=True, help="Unique lowercase character ID (e.g. 'cursor')")
    p_ca.add_argument("--display-name", required=True, help="Display name")
    p_ca.add_argument("--core-appearance-en", required=True, help="Fixed identity anchor (hair, eyes, signature accessories)")
    p_ca.add_argument("--core-appearance-zh", default="", help="Optional Chinese summary")
    p_ca.add_argument("--anatomy-constraints-en", default="normal human ears; no animal ears, wings or tail")
    p_ca.add_argument("--emblem-en", default="")
    p_ca.add_argument("--aliases", default="", help="Comma-separated aliases")
    p_ca.add_argument("--variant", default="school", help="Initial variant name")
    p_ca.add_argument("--image", type=Path, required=True, help="Path to portrait PNG")
    p_ca.add_argument("--outfit-en", required=True, help="English outfit description for this variant")
    p_ca.add_argument("--outfit-zh", default="", help="Optional Chinese outfit summary")

    p_cg = char_sub.add_parser(
        "generate-variant",
        parents=[shared],
        help="Generate a new costume variant into _staging/<variant>/ anchored on core_appearance_en + base portrait",
    )
    p_cg.add_argument("target_ref", help="Target char_id@new_variant (e.g. gemini@idol, claude@armor)")
    p_cg.add_argument("--outfit-desc", required=True, help="English description of the new costume/outfit")
    p_cg.add_argument("--outfit-zh", default="", help="Optional Chinese outfit description")
    p_cg.add_argument("--base-variant", default=None, help="Existing variant to anchor on (defaults to character default_variant)")
    p_cg.add_argument("--style-notes", default="", help="Optional art style override")
    p_cg.add_argument("--style-ref-frame", type=Path, default=None, help="Optional target anime keyframe PNG to match cel-shading style")
    p_cg.add_argument("--backend", choices=["auto", "host_agent", "gemini", "openai", "comfyui", "dry_run"], default="auto")
    p_cg.add_argument("--seed", type=int, default=2609250001)
    p_cg.add_argument("--auto-approve", action="store_true", help="Commit immediately to character.json without _staging QA gate")
    p_cg.add_argument("--dry-run", action="store_true", help="Preview generated prompt & ComfyUI workflow without executing")

    p_cp = char_sub.add_parser(
        "generate-pack",
        parents=[shared],
        help="Batch-generate an entire anime costume pack into _staging/<variant>/ with a side-by-side QA review sheet",
    )
    p_cp.add_argument("variant_name", help="New costume variant name (e.g. 'idol', 'frieren_mage', 'cyberpunk')")
    p_cp.add_argument("--outfit-desc", required=True, help="Default English outfit description for all selected characters")
    p_cp.add_argument("--outfit-zh", default="", help="Optional Chinese outfit description")
    p_cp.add_argument("--chars", default="all", help="Comma-separated char_ids (or 'all')")
    p_cp.add_argument("--per-char-json", type=str, default=None, help="Optional JSON dict {char_id: outfit_en} or path to JSON file")
    p_cp.add_argument("--base-variant", default=None, help="Existing base variant to anchor on")
    p_cp.add_argument("--style-notes", default="", help="Optional art style override")
    p_cp.add_argument("--style-ref-frame", type=Path, default=None, help="Optional target anime keyframe PNG for style matching")
    p_cp.add_argument("--backend", choices=["auto", "host_agent", "gemini", "openai", "comfyui", "dry_run"], default="auto")
    p_cp.add_argument("--seed-base", type=int, default=2609250100)
    p_cp.add_argument("--dry-run", action="store_true", help="Preview pack prompts & workflows without executing")

    p_cap = char_sub.add_parser("approve-variant", parents=[shared], help="Promote a QA-approved staged variant into character.json")
    p_cap.add_argument("target_ref", help="Staged target char_id@variant")
    p_cap.add_argument("--image", type=Path, default=None, help="Optional explicit portrait image path")
    p_cap.add_argument("--outfit-desc", default=None, help="Optional override English outfit description")
    p_cap.add_argument("--outfit-zh", default=None, help="Optional override Chinese outfit description")
    p_cap.add_argument("--normalize", action="store_true", help="Center cover-crop portrait to 1024x1536 before committing")

    p_crj = char_sub.add_parser("reject-variant", parents=[shared], help="Reject a staged variant without touching character.json")
    p_crj.add_argument("target_ref", help="Staged target char_id@variant")
    p_crj.add_argument("--reason", default="", help="Rejection diagnosis / reason")
    p_crj.add_argument("--delete-image", action="store_true", help="Delete the staged PNG file")

    p_car = char_sub.add_parser("add-ref", parents=[shared], help="Attach an auxiliary angle/expression reference image (side, back, closeup) to a variant")
    p_car.add_argument("target_ref", help="Existing char_id@variant (e.g. deepseek@school)")
    p_car.add_argument("--angle", required=True, help="Angle/detail key (e.g. side, back, closeup)")
    p_car.add_argument("--image", type=Path, required=True, help="Path to auxiliary reference image")

    # 12. status
    p_st = sub.add_parser("status", parents=[shared], help="Inspect project progress, character library, GPU telemetry, and ComfyUI health")
    p_st.add_argument("--project", type=str, default=None, help="Optional project ID")
    p_st.add_argument("--check-gpu", action="store_true", help="Include GPU temperature/VRAM telemetry")
    p_st.add_argument("--check-comfy", action="store_true", help="Check ComfyUI HTTP reachability and queue")

    return parser


def _parse_json_arg(raw: str | None) -> Any:
    if raw is None:
        return None
    p = Path(raw)
    if p.is_file():
        return read_json(p)
    return json.loads(raw)


def _handle_status(cfg: RuntimeConfig, args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    lib = CharacterLibrary(cfg.library_dir)
    chars = lib.list_characters()
    data: dict[str, Any] = {
        "root": str(cfg.root),
        "ffmpeg_bin": cfg.ffmpeg_bin,
        "ffprobe_bin": cfg.ffprobe_bin,
        "font_path": cfg.font_path,
        "comfyui_url": cfg.comfy.server_url,
        "image_backend_priority": list(cfg.llm.image_backend_priority),
        "character_library_count": len(chars),
    }
    artifacts: list[str] = []

    if args.project:
        paths = ProjectPaths.for_project(cfg, args.project)
        if not paths.project_yaml.is_file():
            raise FileNotFoundError(f"Project not found: {args.project} ({paths.root})")
        spec = read_yaml(paths.project_yaml)
        plan = read_json(paths.shot_plan_json) if paths.shot_plan_json.is_file() else {"shots": []}
        shots = plan.get("shots", [])
        status_counts: dict[str, int] = {}
        mode_counts: dict[str, int] = {}
        for s in shots:
            st = str(s.get("status", "pending"))
            md = str(s.get("mode", "ref2va"))
            status_counts[st] = status_counts.get(st, 0) + 1
            mode_counts[md] = mode_counts.get(md, 0) + 1
        data["project"] = {
            "project_id": spec.get("project_id", args.project),
            "title": spec.get("title", args.project),
            "source_video": spec.get("source_video"),
            "text_policy": plan.get("text_policy", spec.get("text_policy", "ncop_skip")),
            "frames": plan.get("frames"),
            "fps": plan.get("fps"),
            "shot_count": len(shots),
            "status_counts": status_counts,
            "mode_counts": mode_counts,
            "fallback_recommended": [s["id"] for s in shots if s.get("status") == "fallback_recommended"],
            "needs_human": [s["id"] for s in shots if s.get("status") == "needs_human"],
            "needs_rerun": [
                s["id"] for s in shots if s.get("status") in ("retry_ref2va", "fallback_i2v", "fallback_fl2va")
            ],
        }
        artifacts.append(str(paths.shot_plan_json))
        qa_html = paths.output_dir / "qa_report.html"
        if qa_html.is_file():
            artifacts.append(str(qa_html))
        if paths.gpu_tuning_json.is_file():
            try:
                tuning = read_json(paths.gpu_tuning_json)
                data["gpu_tuning"] = {
                    "tuning_path": str(paths.gpu_tuning_json),
                    "vram_gb": tuning.get("vram_gb"),
                    "recommended_render": tuning.get("recommended_render"),
                    "recommended_upscale": tuning.get("recommended_upscale"),
                }
            except Exception:
                pass
    else:
        projects: list[str] = []
        if cfg.projects_dir.is_dir():
            projects = sorted(p.name for p in cfg.projects_dir.iterdir() if (p / "project.yaml").is_file())
        data["projects"] = projects

    if args.check_gpu:
        data["gpu"] = probe_gpu_telemetry(cfg.gpu.gpu_index).to_dict()

    if args.check_comfy:
        client = ComfyClient(cfg.comfy)
        try:
            stats = client.health()
            q = client.get_queue()
            data["comfyui"] = {
                "reachable": True,
                "running": len(q.get("queue_running", [])),
                "pending": len(q.get("queue_pending", [])),
                "system": stats.get("system", {}),
            }
        except Exception as exc:
            data["comfyui"] = {"reachable": False, "error": str(exc)}

    return data, artifacts


def _dispatch(cfg: RuntimeConfig, args: argparse.Namespace) -> tuple[str, str | None, dict[str, Any], list[str], list[str]]:
    cmd = str(args.command)
    project_id = getattr(args, "project", None)
    artifacts: list[str] = []
    warnings: list[str] = []

    if cmd == "tune":
        res = run_gpu_tuning(
            cfg,
            project_id=args.project,
            apply_to_project=args.apply,
            check_comfy=not args.no_comfy,
        )
        if res.get("tuning_path"):
            artifacts.append(res["tuning_path"])
        if res.get("applied_to_project_yaml"):
            artifacts.append(res["applied_to_project_yaml"])
        warnings.extend(res.get("bottlenecks", []))
        return cmd, project_id, res, artifacts, warnings

    if cmd == "init":
        mappings = [parse_cli_mapping_spec(m) for m in args.mappings]
        res = init_project(
            cfg,
            project_id=args.project,
            source_video=args.source,
            config_yaml=args.config,
            mappings=mappings,
            width=args.width,
            height=args.height,
            steps=args.steps,
            scene_threshold=args.scene_threshold,
            min_shot_frames=args.min_shot_frames,
            fallback_threshold=args.fallback_threshold,
            max_total_attempts=args.max_attempts,
            text_policy=args.text_policy,
            overwrite=args.overwrite,
        )
        artifacts = [res["project_yaml"], res["shot_plan_json"]]
        if res.get("audio_master"):
            artifacts.append(res["audio_master"])
        return cmd, res["project_id"], res, artifacts, warnings

    if cmd == "slice":
        cuts = [int(x.strip()) for x in args.cuts.split(",") if x.strip()] if args.cuts else None
        res = slice_project(
            cfg,
            args.project,
            threshold=args.threshold,
            min_gap_frames=args.min_gap,
            custom_cuts=cuts,
            export_clips=not args.no_clips,
            use_scenedetect=True if args.use_scenedetect else None,
            auto_split_long=not args.no_auto_split,
            export_boundaries=not args.no_boundaries,
        )
        artifacts = [res["shot_plan_json"], *res.get("overview_sheets", []), *res.get("cut_boundary_sheets", [])]
        return cmd, project_id, res, artifacts, warnings

    if cmd == "edit-cuts":
        split_arg: tuple[str, int] | None = None
        merge_arg: tuple[str, str] | None = None
        adjust_arg: tuple[int, int] | None = None
        if args.split_shot:
            if ":" not in args.split_shot:
                raise ValueError("--split-shot must use 'SHOT_ID:FRAME' format, e.g. '002:48'")
            sid, fr = args.split_shot.split(":", 1)
            split_arg = (sid.strip(), int(fr.strip()))
        if args.merge_shots:
            if "-" not in args.merge_shots:
                raise ValueError("--merge-shots must use 'START_ID-END_ID' format, e.g. '002-003'")
            a, b = args.merge_shots.split("-", 1)
            merge_arg = (a.strip(), b.strip())
        if args.adjust_cut:
            if ":" not in args.adjust_cut:
                raise ValueError("--adjust-cut must use 'OLD_FRAME:NEW_FRAME' format, e.g. '48:52'")
            old_f, new_f = args.adjust_cut.split(":", 1)
            adjust_arg = (int(old_f.strip()), int(new_f.strip()))
        res = edit_cuts(
            cfg,
            args.project,
            split_shot=split_arg,
            merge_shots=merge_arg,
            delete_cut=args.delete_cut,
            adjust_cut=adjust_arg,
        )
        artifacts = [res["shot_plan_json"], *res.get("overview_sheets", [])]
        return cmd, project_id, res, artifacts, warnings

    if cmd == "auto-cast":
        if args.export_manifest is not None:
            out_p = None if args.export_manifest == "__DEFAULT__" else Path(args.export_manifest)
            res = export_cast_manifest(cfg, args.project, out_path=out_p)
            artifacts = [res["manifest_path"], *res.get("overview_sheets", [])]
            return cmd, project_id, res, artifacts, warnings
        if args.apply_decisions is not None:
            raw = read_json(args.apply_decisions)
            decisions = raw["shots"] if isinstance(raw, dict) and "shots" in raw else raw
            res = apply_cast_decisions(cfg, args.project, decisions)
            artifacts = [res["shot_plan_json"]]
            return cmd, project_id, res, artifacts, warnings
        shot_ids = None
        if args.shots:
            paths = ProjectPaths.for_project(cfg, args.project)
            from .auto_cast import expand_shot_selector

            plan = read_json(paths.shot_plan_json)
            shot_ids = expand_shot_selector(args.shots, [s["id"] for s in plan["shots"]])
        res = auto_cast_with_vlm(
            cfg,
            args.project,
            batch_size=args.batch_size,
            shot_ids=shot_ids,
            dry_run=args.dry_run,
        )
        artifacts = [res["shot_plan_json"]]
        return cmd, project_id, res, artifacts, warnings

    if cmd == "set-shot":
        cast_list = [x.strip() for x in args.cast.split(",") if x.strip()] if args.cast is not None else None
        extra_refs_list = (
            [x.strip() for x in args.extra_refs.split(",") if x.strip()] if args.extra_refs is not None else None
        )
        src_chars = (
            [x.strip() for x in args.source_chars.split("|") if x.strip()] if args.source_chars is not None else None
        )
        res = set_shot_override(
            cfg,
            args.project,
            shots_selector=args.shots,
            cast=cast_list,
            extra_refs=extra_refs_list,
            source_characters=src_chars,
            mode=args.mode,
            description_en=args.description,
            camera_motion_en=args.camera,
            credits=_parse_json_arg(args.credits_json),
            text_action=args.text_action,
            static_card_image=args.static_card_image,
            static_card_prompt=args.static_card_prompt,
            fl2va_first_frame=args.fl2va_first,
            fl2va_last_frame=args.fl2va_last,
            i2v_segments=_parse_json_arg(args.i2v_segments_json),
            dissolve_tail=_parse_json_arg(args.dissolve_tail_json),
            merge_range=args.merge,
        )
        artifacts = [res["shot_plan_json"]]
        return cmd, project_id, res, artifacts, warnings

    if cmd == "export-prompt-context":
        res = export_prompt_context(
            cfg,
            args.project,
            shots_selector=args.shots,
            top_k=args.top_k,
            out_path=args.out,
        )
        artifacts = [res["context_path"]]
        return cmd, project_id, res, artifacts, warnings

    if cmd == "compile-prompts":
        res = compile_project_prompts(
            cfg,
            args.project,
            shots_selector=args.shots,
            use_llm=args.use_llm,
            overwrite=args.overwrite,
        )
        artifacts = [c["prompt_path"] for c in res.get("compiled", [])]
        return cmd, project_id, res, artifacts, warnings

    if cmd == "validate-prompt":
        text = args.file.read_text(encoding="utf-8-sig")
        report = validate_h3_prompt(
            text,
            args.mode,
            expected_picture_count=args.expected_pictures,
            expected_quoted_texts=args.expected_text or None,
            expect_audio_ref=args.expect_audio_ref,
            expected_duration_sec=args.expected_duration,
        )
        if not report.valid:
            raise ValueError("; ".join(report.errors))
        warnings = list(report.warnings)
        return cmd, None, report.to_dict(), [str(args.file)], warnings

    if cmd == "render":
        res = render_project(
            cfg,
            args.project,
            shots_selector=args.shots,
            dry_run=args.dry_run,
            force=args.force,
            redraw_backend=args.redraw_backend,
        )
        for item in res.get("shots", []):
            for key in ("aligned_video", "qa_grid", "workflow_path", "prompt_path", "task_manifest_path"):
                if item.get(key):
                    artifacts.append(str(item[key]))
            for tpath in item.get("pending_image_tasks", []) or []:
                artifacts.append(str(tpath))
        return cmd, project_id, res, artifacts, warnings

    if cmd == "auto-qa":
        if args.export_pending is not None:
            out_p = None if args.export_pending == "__DEFAULT__" else Path(args.export_pending)
            res = export_pending_qa(cfg, args.project, out_path=out_p)
            artifacts = [res["manifest_path"]]
            return cmd, project_id, res, artifacts, warnings
        if args.apply_review is not None:
            raw = read_json(args.apply_review)
            reviews = raw["reviews"] if isinstance(raw, dict) and "reviews" in raw else raw
            res = apply_qa_reviews(
                cfg,
                args.project,
                reviews,
                fallback_policy=args.fallback_policy or "recommend",
            )
            if res.get("fallback_recommended"):
                warnings.append(
                    f"Shots recommended for fallback selection (FL2VA / I2V): {', '.join(res['fallback_recommended'])}"
                )
            if res.get("needs_human"):
                warnings.append(f"Shots requiring manual review: {', '.join(res['needs_human'])}")
            return cmd, project_id, res, artifacts, warnings
        res = run_auto_qa(
            cfg,
            args.project,
            shots_selector=args.shots,
            auto_heal=args.auto_heal,
            max_heal_rounds=args.max_rounds,
            redraw_backend=args.redraw_backend,
            fallback_policy=args.fallback_policy,
            dry_run=args.dry_run,
        )
        if res.get("fallback_recommended"):
            warnings.append(
                f"Shots recommended for fallback selection (FL2VA / I2V): {', '.join(res['fallback_recommended'])}"
            )
        if res.get("needs_human"):
            warnings.append(f"{len(res['needs_human'])} shot(s) reached max retries and need human review")
        return cmd, project_id, res, artifacts, warnings

    if cmd == "approve":
        res = approve_shot_attempt(
            cfg,
            args.project,
            args.shot,
            attempt_no=args.attempt,
            note=args.note,
        )
        if res.get("approved_video"):
            artifacts.append(res["approved_video"])
        return cmd, project_id, res, artifacts, warnings

    if cmd == "assemble":
        res = assemble_project(
            cfg,
            args.project,
            allow_unapproved=args.allow_unapproved,
            build_master=not args.no_master,
            build_comparison=args.comparison,
            comparison_layout=args.comparison_layout,
            generate_html_report=not args.skip_html_report,
        )
        if res.get("assembled", {}).get("video_path"):
            artifacts.append(res["assembled"]["video_path"])
        if res.get("master_1080p") and res["master_1080p"].get("video_path"):
            artifacts.append(res["master_1080p"]["video_path"])
        if res.get("comparison_video"):
            artifacts.append(res["comparison_video"])
        if res.get("qa_report_html"):
            artifacts.append(res["qa_report_html"])
        if res.get("manifest_path"):
            artifacts.append(res["manifest_path"])
        return cmd, project_id, res, artifacts, warnings

    if cmd == "upscale":
        if args.export_master:
            res = export_upscale_master(
                cfg,
                args.project,
                fmt=args.master_format,
                input_video=args.input,
            )
            artifacts.append(res["export_path"])
            return cmd, project_id, res, artifacts, warnings
        if args.import_upscaled is not None:
            res = import_external_upscaled(
                cfg,
                args.project,
                video_path=args.import_upscaled,
                label=args.import_label,
            )
            if res.get("output", {}).get("video_path"):
                artifacts.append(res["output"]["video_path"])
            if res.get("manifest_path"):
                artifacts.append(res["manifest_path"])
            return cmd, project_id, res, artifacts, warnings
        if args.patch_shots is not None:
            if args.base_video is None:
                raise ValueError("--patch-shots requires --base-video <upscaled_video_path>")
            res = patch_upscaled_shots(
                cfg,
                args.project,
                base_video=args.base_video,
                shots_selector=args.patch_shots,
                backend=args.backend,
                anime_model=args.anime_model,
                chunk_frames=args.chunk_frames,
                temporal_overlap=args.temporal_overlap,
                seed=args.seed,
                dry_run=args.dry_run,
            )
            if res.get("output", {}).get("video_path"):
                artifacts.append(res["output"]["video_path"])
            return cmd, project_id, res, artifacts, warnings

        res = upscale_project(
            cfg,
            args.project,
            input_video=args.input,
            target=args.target,
            backend=args.backend,
            chunk_frames=args.chunk_frames,
            temporal_overlap=args.temporal_overlap,
            seed=args.seed,
            anime_model=args.anime_model,
            per_shot=not args.whole_video,
            dry_run=args.dry_run,
        )
        if res.get("output", {}).get("video_path"):
            artifacts.append(res["output"]["video_path"])
        if res.get("manifest_path"):
            artifacts.append(res["manifest_path"])
        return cmd, project_id, res, artifacts, warnings

    if cmd == "overlay-credits":
        res = apply_credits_overlay(
            cfg,
            args.project,
            input_video=args.input,
            output_video=args.output,
            credits_override=_parse_json_arg(args.credits_json),
            crf=args.crf,
            dry_run=args.dry_run,
        )
        if res.get("output_video"):
            artifacts.append(res["output_video"])
        if res.get("manifest_path"):
            artifacts.append(res["manifest_path"])
        return cmd, project_id, res, artifacts, warnings

    if cmd == "compare":
        res = build_comparison_video(
            cfg,
            args.project,
            input_video=args.input,
            layout=args.layout,
            output_path=args.output,
        )
        if res.get("comparison_video"):
            artifacts.append(res["comparison_video"])
        return cmd, project_id, res, artifacts, warnings

    if cmd == "char":
        sub_cmd = f"char {args.char_command}"
        lib = CharacterLibrary(cfg.library_dir)

        if args.char_command == "list":
            chars = lib.list_characters()
            items = []
            for p in chars:
                if args.variant and args.variant.lower() not in p.variants:
                    continue
                items.append(
                    {
                        "char_id": p.char_id,
                        "display_name": p.display_name,
                        "aliases": p.aliases,
                        "default_variant": p.default_variant,
                        "variants": sorted(p.variants.keys()),
                        "extra_refs": {k: sorted(v.extra_ref_images.keys()) for k, v in p.variants.items() if v.extra_ref_images},
                        "core_appearance_en": p.core_appearance_en,
                    }
                )
            return sub_cmd, None, {"count": len(items), "library_dir": str(cfg.library_dir), "characters": items}, [], warnings

        if args.char_command == "show":
            resolved = lib.resolve(args.ref)
            return (
                sub_cmd,
                None,
                {
                    **resolved.to_summary_dict(),
                    "available_variants": sorted(resolved.profile.variants.keys()),
                    "aliases": resolved.profile.aliases,
                },
                [str(resolved.image_path)],
                warnings,
            )

        if args.char_command == "migrate":
            res = migrate_legacy_cast(repo_dir=cfg.root, library_dir=cfg.library_dir, overwrite=not args.no_overwrite)
            return sub_cmd, None, res, [res["index_path"]], warnings

        if args.char_command == "add":
            cid = safe_slug(args.char_id.lower(), "char")
            aliases = [a.strip() for a in args.aliases.split(",") if a.strip()] or [cid]
            try:
                profile = lib.get_profile(cid)
            except KeyError:
                profile = CharacterProfile(
                    char_id=cid,
                    display_name=args.display_name,
                    core_appearance_en=args.core_appearance_en,
                    core_appearance_zh=args.core_appearance_zh,
                    anatomy_constraints_en=args.anatomy_constraints_en,
                    emblem_en=args.emblem_en,
                    aliases=aliases,
                    default_variant=safe_slug(args.variant.lower(), "school"),
                )
                lib.save_profile(profile)
            resolved = lib.register_variant(
                profile.char_id,
                args.variant,
                args.image,
                outfit_en=args.outfit_en,
                outfit_zh=args.outfit_zh,
            )
            return sub_cmd, None, resolved.to_summary_dict(), [str(resolved.image_path)], warnings

        if args.char_command == "generate-variant":
            res = lib.generate_variant(
                cfg,
                args.target_ref,
                args.outfit_desc,
                outfit_zh=args.outfit_zh,
                base_variant=args.base_variant,
                backend=args.backend,
                style_notes_en=args.style_notes,
                style_ref_frame=args.style_ref_frame,
                seed=args.seed,
                staged=not args.auto_approve,
                auto_approve=args.auto_approve,
                dry_run=args.dry_run,
            )
            for key in ("staged_image", "task_manifest_path", "meta_path", "prompt_path"):
                if res.get(key):
                    artifacts.append(str(res[key]))
            if not res.get("dry_run") and res.get("character", {}).get("image_path"):
                artifacts.append(res["character"]["image_path"])
            return sub_cmd, None, res, artifacts, warnings

        if args.char_command == "generate-pack":
            char_list = [c.strip() for c in args.chars.split(",") if c.strip()] if args.chars else ["all"]
            per_char = _parse_json_arg(args.per_char_json)
            if per_char is not None and not isinstance(per_char, dict):
                raise ValueError("--per-char-json must be a JSON object mapping char_id -> outfit_en")
            res = lib.generate_pack(
                cfg,
                args.variant_name,
                args.outfit_desc,
                char_ids=char_list,
                outfit_zh=args.outfit_zh,
                per_char_outfits=per_char,
                base_variant=args.base_variant,
                backend=args.backend,
                style_notes_en=args.style_notes,
                style_ref_frame=args.style_ref_frame,
                seed_base=args.seed_base,
                dry_run=args.dry_run,
            )
            if res.get("pack_manifest_path"):
                artifacts.append(res["pack_manifest_path"])
            if res.get("review_sheet_path"):
                artifacts.append(res["review_sheet_path"])
            return sub_cmd, None, res, artifacts, warnings

        if args.char_command == "approve-variant":
            res = lib.approve_variant(
                args.target_ref,
                image_override=args.image,
                outfit_en=args.outfit_desc,
                outfit_zh=args.outfit_zh,
                normalize_portrait=args.normalize,
            )
            if res.get("character", {}).get("image_path"):
                artifacts.append(res["character"]["image_path"])
            return sub_cmd, None, res, artifacts, warnings

        if args.char_command == "reject-variant":
            res = lib.reject_variant(
                args.target_ref,
                reason=args.reason,
                delete_staged_image=args.delete_image,
            )
            if res.get("meta_path"):
                artifacts.append(res["meta_path"])
            return sub_cmd, None, res, artifacts, warnings

        if args.char_command == "add-ref":
            resolved = lib.add_extra_ref(args.target_ref, args.angle, args.image)
            extra_path = resolved.extra_ref_paths.get(safe_slug(args.angle.lower(), "angle"))
            if extra_path:
                artifacts.append(str(extra_path))
            return sub_cmd, None, resolved.to_summary_dict(), artifacts, warnings

        raise ValueError(f"Unknown char subcommand: {args.char_command}")

    if cmd == "status":
        data, artifacts = _handle_status(cfg, args)
        return cmd, project_id, data, artifacts, warnings

    raise ValueError(f"Unknown command: {cmd}")


def _error_code_and_exit(exc: Exception) -> tuple[str, int]:
    if isinstance(exc, GPUSafetyStop):
        return "GPU_SAFETY_STOP", 3
    if isinstance(exc, TimeoutError):
        return "TIMEOUT", 4
    if isinstance(exc, FileNotFoundError):
        return "FILE_NOT_FOUND", 2
    if isinstance(exc, FileExistsError):
        return "ALREADY_EXISTS", 2
    if isinstance(exc, KeyError):
        return "NOT_FOUND", 2
    if isinstance(exc, ValueError):
        return "INVALID_ARGUMENT", 2
    return "RUNTIME_ERROR", 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    json_mode = bool(getattr(args, "json", False))
    verbose = bool(getattr(args, "verbose", False))
    config_file = getattr(args, "config_file", None)
    env_file = getattr(args, "env_file", None)
    project_id = getattr(args, "project", None)

    cfg = RuntimeConfig.load(config_path=config_file, env_file=env_file)
    log_file: Path | None = None
    if project_id:
        log_file = ProjectPaths.for_project(cfg, project_id).log_file
    configure_logger(log_file=log_file, verbose=verbose, json_mode=json_mode)

    try:
        cmd_name, pid, data, artifacts, warnings = _dispatch(cfg, args)
        emit_result(
            ok=True,
            command=cmd_name,
            json_mode=json_mode,
            project_id=pid,
            data=data,
            artifacts=artifacts,
            warnings=warnings,
        )
        return 0
    except Exception as exc:
        code, exit_code = _error_code_and_exit(exc)
        cmd_label = str(getattr(args, "command", "op-agent"))
        if cmd_label == "char" and getattr(args, "char_command", None):
            cmd_label = f"char {args.char_command}"
        emit_result(
            ok=False,
            command=cmd_label,
            json_mode=json_mode,
            project_id=project_id,
            error_code=code,
            error_message=str(exc),
        )
        return exit_code
    finally:
        close_logger_handlers()


if __name__ == "__main__":
    raise SystemExit(main())
