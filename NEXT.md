# NEXT

## Where we are
The nightly pipeline is healthy and the corpus lives on self-hosted Chroma on Fly. As of
2026-12-14 the speaker-identity repair is switched on: the nightly may now fix up to 25 episodes
per show whose speaker names were never written. Exactly one episode needs it (Jacob Shapiro
Podcast, episode 403, 10 March 2026), so tonight's run should fix it and then have nothing to do.

## How to run
- Tests: `uv run pytest` (443 pass). Lint: `uv run ruff check . && uv run ruff format --check . && uv run mypy`.
- Deploy the pipeline: `uv run modal deploy transcribe.py` (live version is v11, deployed 2026-12-14 19:36 UTC).
- Open work: `bd ready`.

## How it behaves
Every day at 09:00 UTC the pipeline checks the two podcast feeds (Geopolitical Cousins and the
Jacob Shapiro Podcast), transcribes anything new, and
prints one block per show. The line to watch is `identity backlog N`, which is the number of
episodes still missing speaker names.

## Try this
- On 15 December, ask a search about episode 403's topic with the speaker filter set to Jacob
  Shapiro. Before tonight that episode could not match a speaker filter. After tonight it should.

## Things you might notice
- The nightly now checks two shows, not three. The Observing Japan Podcast was dropped on
  14 December because it looks cancelled (nothing since 19 June). Its 7 episodes are still in
  search; only the nightly check stopped. To bring it back, re-add its line in `scheduled_job`
  in `transcribe.py`.

## Tell me if
- You get a failure email from Modal about the 15 December run.
- A search filtered to Jacob Shapiro still never returns episode 403 after 15 December.

## Housekeeping
- Chroma Cloud stops serving reads on 22 December. Nothing uses it any more, so it can simply expire.

## Known rough edges
- The first scheduled backup and a restore drill from it have not been checked yet (`viamodal-4gd`).
- The Fly machine's uptime has not been checked for bot wake-ups (`viamodal-3cm`).

## Feedback log
_Your answers to the session-start question, dated, newest first._
