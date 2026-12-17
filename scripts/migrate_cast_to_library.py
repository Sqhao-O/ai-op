#!/usr/bin/env python3
"""One-shot migration script: extract the 18 legacy AI girls from cast/ + data/full_plan.json into library/characters/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from op_agent.cast_library import migrate_legacy_cast
from op_agent.config import RuntimeConfig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--library-dir", type=Path, default=None, help="Override destination library/characters directory")
    ap.add_argument("--no-overwrite", action="store_true", help="Do not overwrite existing school.png files")
    args = ap.parse_args()

    cfg = RuntimeConfig.load()
    target = args.library_dir.resolve() if args.library_dir else cfg.library_dir
    result = migrate_legacy_cast(repo_dir=ROOT, library_dir=target, overwrite=not args.no_overwrite)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
