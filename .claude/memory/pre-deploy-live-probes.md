---
name: pre-deploy-live-probes
description: How to run undeployed transcribe.py code against real feeds and the real store before a deploy; system py can import transcribe.py
metadata:
  node_type: memory
  type: reference
  originSessionId: 198e74d7-8c26-457c-9cd8-842874f91e63
  modified: 2026-12-15T09:05:28.488Z
---

Two ways to exercise `transcribe.py` changes on real data BEFORE `modal deploy`, both used
2026-12-15 for the feed alarms (`viamodal-frq`):

- **On Modal, undeployed:** `MSYS_NO_PATHCONV=1 uv run modal run transcribe.py::transcribe --feed-url <url> --show-name "<show>"`
  runs the local code as an ephemeral app against the live volume and Chroma (the cron does not
  run there). With a real show it does exactly what that show's nightly step would, including
  transcribing a new episode, so ask first. With a nonexistent feed and a fake show name it
  exercises the empty-feed path and writes nothing (it raised `FEED EMPTY` with status 404).
- **Locally:** system `py` has `modal` (1.5.5) and `feedparser` (6.0.11), so a script under
  system `py` can `from transcribe import parse_feed` and call it on the live feeds. The `uv` env
  has no `feedparser`. Used to prove the new urllib fetch matched the old `feedparser.parse(url)`
  episode-for-episode (87 and 350).

**Why it matters:** no unit test imports `transcribe.py`, and ruff and mypy skip it, so these runs
are the only checks of its wiring before the nightly. Related: [[what-is-actually-deployed]].
