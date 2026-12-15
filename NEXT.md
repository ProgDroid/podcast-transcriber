# NEXT

## Where we are
The nightly pipeline is healthy on Modal v17, and the corpus lives on self-hosted Chroma on Fly.
The speaker-identity work is finished: phase 2 is live, the rewrite cap is 25, and both crash
cases from its review are fixed (`viamodal-e5z`, and `viamodal-6a3`: a re-transcribe now clears
the old records before saving the new transcript, so old names can't land on it). JSP episode 339, a copy of
Geopolitical Cousins episode 3, is excluded and its duplicate passages are gone from search. The
corpus check (`reconcile_report.py`) works again: it had been checking the old Chroma Cloud copy
since the November move, and now reads the live store and reports clean.

## How to run
- Tests: `uv run pytest`. Lint: `uv run ruff check . && uv run ruff format --check . && uv run mypy`.
- Format with `uv run ruff format .`, never `ruff format transcribe.py`: naming an excluded file reformats it.
- Deploy the pipeline: `uv run modal deploy transcribe.py` (live version is v17, matching `main`).
- Run the nightly by hand: `uv run python -c "import modal; print(modal.Function.from_name('podcast-transcriber','scheduled_job').spawn().object_id)"`.
- Check the whole corpus (read-only): `uv run modal run migration/reconcile_report.py`. Healthy is `CLEAN: True`.
- Open work: `bd ready`.

## How it behaves
Every day at 09:00 UTC the pipeline checks the two podcast feeds (Geopolitical Cousins and the
Jacob Shapiro Podcast), transcribes anything new, and prints one block per show ending in:

    0 to transcribe, 0 to re-embed, 0 to rechunk (0 left).
    identity backlog 0 (repairing 0 this run, 0 left)

The Jacob Shapiro block lists 5 `EXCLUDE` lines (copies of Cousins episodes), up from 4.

## Try this
- Search for something from Cousins episode 3, "Get Off Our Lawn!" (28 March 2025). Each passage
  should now come back once, from Geopolitical Cousins, not twice.
- Search for Cousins episode 87, "Schumer Derangement Syndrome": it was rewritten as tonight's
  trial and should still name Jacob Shapiro and Marko Papic.

## Things you might notice
- The corpus check lists 27 "feed unreachable" episodes, up from the 7 it once showed. Expected:
  old Jacob Shapiro episodes that have aged off the feed, plus files still under their numbers
  from before the feed renumbered itself in November. It does not affect `CLEAN: True`.
- The nightly's planner now reads every record of an episode instead of one. On today's data that
  changes nothing (measured: 0 of 464 episodes would plan differently).

## Tell me if
- You get a failure email from Modal about a nightly run, especially the first night a NEW
  episode comes in: that is the first time v17's re-transcribe change actually runs. Its log
  should say `Transcript saved: <path>` with no `Failed Episode` line after it.
- A search returns the same Cousins ep 3 passage twice.

## Housekeeping
- Chroma Cloud stops serving reads on 22 December. Nothing uses it any more (the corpus check was
  the last thing, fixed tonight), so it can simply expire.
- Backup taken before tonight's changes: `2026-12-14T2330Z` (31,053 records). The store now holds
  30,960 (93 fewer: episode 339).
- Nothing in the code now blocks a change to the chunking rules (`RULES_VERSION`). Don't run
  `bulk_embed` on out-of-date episodes when that happens; the nightly handles them.

## Known rough edges
- No open issues (`bd ready` is empty). The v17 change to how new episodes are saved has passed
  its tests but has not yet run on a real episode; see "Tell me if".

## Feedback log
_Your answers to the session-start question, dated, newest first._
- 2026-12-14: "How did the last change go?" "Fine." (About merging phase 2 to `main`.) The same
  session then deployed phase 2, ran the trial, raised the cap, excluded JSP 339 and fixed e5z
  and 6a3.
