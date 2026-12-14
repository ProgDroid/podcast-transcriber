# NEXT

## Where we are
The nightly pipeline is healthy and the corpus lives on self-hosted Chroma on Fly. The
speaker-identity repair is switched on and has caught up: on 2026-12-14 a manual run fixed the one
episode missing its speaker names (Jacob Shapiro Podcast, episode 403, 10 March 2026), and every
show's backlog is now 0. The next piece of speaker work is phase 2 (`viamodal-vap`), designed but
not built.

## How to run
- Tests: `uv run pytest` (443 pass). Lint: `uv run ruff check . && uv run ruff format --check . && uv run mypy`.
- Deploy the pipeline: `uv run modal deploy transcribe.py` (live version is v12, deployed 2026-12-14 19:56 UTC).
- Run the nightly by hand: `uv run python -c "import modal; print(modal.Function.from_name('podcast-transcriber','scheduled_job').spawn().object_id)"`.
- Open work: `bd ready`.

## How it behaves
Every day at 09:00 UTC the pipeline checks the two podcast feeds (Geopolitical Cousins and the
Jacob Shapiro Podcast), transcribes anything new, and
prints one block per show. The line to watch is `identity backlog N`, which is the number of
episodes still missing speaker names.

## Try this
- Ask a search about episode 403's topic with the speaker filter set to Jacob Shapiro. Before
  14 December that episode could not match a speaker filter; now it should.

## Things you might notice
- The nightly now checks two shows, not three. The Observing Japan Podcast was dropped on
  14 December because it looks cancelled (nothing since 19 June). Its 7 episodes are still in
  search; only the nightly check stopped. To bring it back, re-add its line in `scheduled_job`
  in `transcribe.py`.

## Tell me if
- You get a failure email from Modal about a nightly run.
- A search filtered to Jacob Shapiro never returns episode 403.

## Housekeeping
- Chroma Cloud stops serving reads on 22 December. Nothing uses it any more, so it can simply expire.

## Known rough edges
- The first scheduled backup and a restore drill from it have not been checked yet (`viamodal-4gd`).
- The Fly machine's uptime has not been checked for bot wake-ups (`viamodal-3cm`).

## Feedback log
_Your answers to the session-start question, dated, newest first._
