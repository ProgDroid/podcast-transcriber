---
name: ruff-format-explicit-path
description: "`ruff format <file>` on a file this repo excludes (transcribe.py, mcp_server.py, ...) reformats it anyway; run `uv run ruff format .` or add `--force-exclude`"
metadata:
  node_type: memory
  type: project
  originSessionId: bad7e531-f585-4737-88e1-334b211bb844
  modified: 2026-12-14T22:59:33.230Z
---

`pyproject.toml` excludes several pre-existing files from ruff by name (`extend-exclude`: `transcribe.py`, `mcp_server.py`, `upload_book.py`, `migration/*.py`). Ruff honours that list when it discovers files itself (`ruff format .`), but **a path named explicitly on the command line is formatted regardless** unless `--force-exclude` is passed. On 2026-12-14 a phase-2 fix agent ran `ruff format transcribe.py` and rewrote the whole file. It caught the change, restored the file from HEAD and re-applied only its edits; a scoped re-review then confirmed the committed hunks were the intended ones only.

**Why:** a whole-file reformat of the 1,300-line Modal app buries a three-line fix in hundreds of incidental hunks. The exclusion exists precisely so this file is not mass-restyled.

**How to apply:** format with `uv run ruff format .` (or `ruff format --force-exclude <paths>`), never an excluded file by name. Give the same instruction to any subagent touching `transcribe.py`, and have reviewers check its hunks for incidental reformatting.
