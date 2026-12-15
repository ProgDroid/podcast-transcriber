# NEXT

## Where we are
The nightly pipeline is healthy on Modal v17, and the corpus lives on self-hosted Chroma on Fly.
The speaker-identity work is finished.

New today, merged to `main` but **not deployed yet**: two alarms for silences the nightly used to
miss (`viamodal-frq`, still open until the deploy).
- `FEED EMPTY`: a show's feed came back with no episodes (down, an error page, blocked). That
  show fails the same night, and the message says what the feed returned.
- `SHOW QUIET`: a show has had no new transcript for more than 45 days (the longest gaps so far are
  35 and 32 days). This is what would have caught Observing Japan going silent in June.

Until the deploy, the live pipeline (v17) is one change behind `main`.

## How to run
- Tests: `uv run pytest`. Lint: `uv run ruff check . && uv run ruff format --check . && uv run mypy`.
  After editing `transcribe.py`, also `uv run ruff check --select F821 transcribe.py`.
- Format with `uv run ruff format .`, never `ruff format transcribe.py`: naming an excluded file reformats it.
- Deploy the pipeline: `uv run modal deploy transcribe.py` (live is v17; `main` has the alarms on top).
- Run the nightly by hand: `uv run python -c "import modal; print(modal.Function.from_name('podcast-transcriber','scheduled_job').spawn().object_id)"`.
- Check the whole corpus (read-only): `uv run modal run migration/reconcile_report.py`. Healthy is `CLEAN: True`.
- Open work: `bd ready`.

## How it behaves
Every day at 09:00 UTC the pipeline checks the two podcast feeds (Geopolitical Cousins and the
Jacob Shapiro Podcast), transcribes anything new, and prints one block per show ending in:

    0 to transcribe, 0 to re-embed, 0 to rechunk (0 left).
    identity backlog 0 (repairing 0 this run, 0 left)

Once the alarms are deployed, a healthy night looks exactly the same. The nightly now downloads
each feed itself, with a 60-second limit, so a feed that hangs fails that show instead of
blocking the other one for two hours.

## Try this
- After the deploy, nothing to try on a healthy night: the alarms are silent unless something is
  wrong. The runbook section `FEED EMPTY`, `SHOW QUIET` and `FUTURE-DATED TRANSCRIPT` in
  `docs/operations.md` says what each one means and what to check first.

## Things you might notice
- If Geopolitical Cousins publishes nothing after its 4 December episode, `SHOW QUIET` fires for
  it in the 19 January nightly, and every night after until a new episode lands. A long break you
  are happy with is handled by dropping the show from the nightly and deploying (no mute switch).
- A failure email now names the show twice ("Geopolitical Cousins: Geopolitical Cousins: 1
  problem(s)…"). Cosmetic, filed as `viamodal-yt2`.

## Tell me if
- You get a failure email mentioning `FEED EMPTY` or `SHOW QUIET` that looks wrong to you (the
  show is clearly publishing).
- Still open from yesterday: the first night a NEW episode comes in is the first real run of
  v17's re-transcribe change. Its log should say `Transcript saved: <path>` with no
  `Failed Episode` line after it.

## Housekeeping
- Chroma Cloud stops serving reads on 22 December. Nothing uses it, so it can simply expire.
- Backup taken before the 14 December changes: `2026-12-14T2330Z` (31,053 records). The store
  holds 30,960 (93 fewer: episode 339).
- Nothing in the code blocks a change to the chunking rules (`RULES_VERSION`). Don't run
  `bulk_embed` on out-of-date episodes when that happens; the nightly handles them.

## Known rough edges
- The alarms are not deployed yet (see "Where we are").
- `viamodal-yt2` (small, optional): the doubled show name above, and a `FEED EMPTY` message that
  doesn't say "not a feed" when a site serves a normal web page instead of the feed.

## Feedback log
_Your answers to the session-start question, dated, newest first._
- 2026-12-15: "How did the last change go?" "Fine." (About the v17 deploy: re-transcribes clear
  old records first, and JSP 339 was excluded.) The same session built the feed alarms.
- 2026-12-14: "How did the last change go?" "Fine." (About merging phase 2 to `main`.) The same
  session then deployed phase 2, ran the trial, raised the cap, excluded JSP 339 and fixed e5z
  and 6a3.
