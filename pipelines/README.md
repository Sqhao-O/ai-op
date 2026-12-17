# Legacy `pipelines/anime_op/` Migrated to `op_agent/`

All legacy Windows-coupled scripts under `pipelines/anime_op/` (which hardcoded `C:\Program Files\ffmpeg\bin`, `assets/anime_op/school_full_op_v1/`, `msvcrt`, `ctypes.windll`, single-anime shot numbers, and local browser review UIs) have been replaced by the headless Linux, multi-project, Agent-First Python package [`op_agent/`](../op_agent/) and CLI (`op-agent`).

See [docs/architecture-migration.md](../docs/architecture-migration.md) for the complete 1-to-1 mapping from every legacy script to the new architecture and CLI subcommands.
