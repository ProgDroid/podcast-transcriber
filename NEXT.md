# NEXT

## Where we are
The nightly pipeline is healthy and the corpus lives on self-hosted Chroma on Fly. Every show's
speaker-identity backlog is 0. **Phase 2 of the speaker-identity work is now live (Modal v14).**
A re-transcribe now clears stale speaker names instead of keeping them, and an episode whose
chunking rules are out of date gets rewritten from its saved transcript, up to 25 per show per
night. Nothing is out of date today, so the nightly should look exactly as it did before.

## How to run
- Tests: `uv run pytest`. Lint: `uv run ruff check . && uv run ruff format --check . && uv run mypy`.
- Format with `uv run ruff format .`, never `ruff format transcribe.py`: naming an excluded file reformats it.
- Deploy the pipeline: `uv run modal deploy transcribe.py` (live version is v14, matching `main`).
- Run the nightly by hand: `uv run python -c "import modal; print(modal.Function.from_name('podcast-transcriber','scheduled_job').spawn().object_id)"`.
- Open work: `bd ready`.

## How it behaves
Every day at 09:00 UTC the pipeline checks the two podcast feeds (Geopolitical Cousins and the
Jacob Shapiro Podcast), transcribes anything new, and prints one block per show ending in two
lines:

    0 to transcribe, 0 to re-embed, 0 to rechunk (0 left).
    identity backlog 0 (repairing 0 this run, 0 left)

The two numbers to watch are `to rechunk` (should stay 0 until the chunking rules change) and
`identity backlog` (episodes still missing speaker names; should stay 0).

## Try this
- Search for something from Geopolitical Cousins episode 87, "Schumer Derangement Syndrome"
  (4 December). That episode was deleted and rewritten tonight as the phase 2 trial; results from
  it should still name Jacob Shapiro and Marko Papic.
- Glance at tomorrow's nightly email or logs: both shows should read `0 to rechunk (0 left)` and
  `identity backlog 0`.

## Things you might notice
- The nightly checks two shows, not three: The Observing Japan Podcast was dropped on 14 December
  (nothing since 19 June). Its 7 episodes are still searchable.
- There is a new folder `identity-maps/` on the transcripts volume. It holds one small file per
  rewritten episode recording who each speaker is, so names survive a rewrite. One file exists so
  far (Cousins ep 87).

## Tell me if
- You get a failure email from Modal about a nightly run, especially one mentioning `RECHUNK`.
- A search result from Cousins ep 87 shows no speaker names.

## Housekeeping
- Chroma Cloud stops serving reads on 22 December. Nothing uses it any more, so it can simply expire.
- Do not change `RULES_VERSION` (the chunking rules) yet: that waits on `viamodal-e5z` below.
- A backup was taken just before the trial (`2026-12-14T2330Z`, 31,053 records).

## Known rough edges
- `viamodal-e5z`: if a rewrite crashes partway through a long episode (over 250 chunks), the end of
  that episode can be left without speaker names while it looks finished. Blocks the first
  chunking-rule change; worth fixing before that, not urgent otherwise.
- `viamodal-8hy`: JSP episode 339 looks like a copy of Geopolitical Cousins episode 3, so search
  can return the same passage twice. Your call whether to exclude it.

## Feedback log
_Your answers to the session-start question, dated, newest first._
- 2026-12-14 (late): asked "How did the last change go?"; no answer given. The session went
  straight to deploying phase 2.
