# NEXT

## Where we are
The nightly pipeline is healthy and the corpus lives on self-hosted Chroma on Fly. Every show's
speaker-identity backlog is 0. **Phase 2 of the speaker-identity work is built and merged to
`main`, but not deployed.** It makes a re-transcribe clear stale speaker names instead of keeping
them, and prepares for future chunking-rule changes. Because `main` is now ahead of what runs on
Modal (v12), the next `modal deploy transcribe.py` ships it.

## How to run
- Tests: `uv run pytest` (548 pass). Lint: `uv run ruff check . && uv run ruff format --check . && uv run mypy`.
- Format with `uv run ruff format .`, never `ruff format transcribe.py`: naming an excluded file reformats it.
- Deploy the pipeline: `uv run modal deploy transcribe.py` (live version is v12, which does NOT have phase 2 yet).
- Run the nightly by hand: `uv run python -c "import modal; print(modal.Function.from_name('podcast-transcriber','scheduled_job').spawn().object_id)"`.
- Open work: `bd ready`.

## How it behaves
Every day at 09:00 UTC the pipeline checks the two podcast feeds (Geopolitical Cousins and the
Jacob Shapiro Podcast), transcribes anything new, and prints one block per show. The line to watch
is `identity backlog N`, the number of episodes still missing speaker names. After phase 2 is
deployed, the summary line also says `N to rechunk (M left)`.

## Try this
Phase 2 goes live in three steps, each one you start (full detail in `docs/operations.md`,
"Phase 2"):
1. Deploy, then run the nightly by hand. Expect `0 to rechunk (0 left)` and `identity backlog 0`
   on both shows.
2. Take a backup (`uv run modal run backup.py`), then try the new delete-and-rewrite on ONE
   episode: `rechunk_trial.py` dry run first, then `--apply --expect N`. It must print TRIAL PASSED.
3. Only then raise `RECHUNK_CAP` from 0 to 25 in `corpus/planning.py`, commit and deploy.

## Things you might notice
- The nightly checks two shows, not three: The Observing Japan Podcast was dropped on 14 December
  (nothing since 19 June). Its 7 episodes are still searchable.
- After deploy, a line starting `RECHUNK HELD` makes the nightly fail on purpose: it names episodes
  waiting for the cap to be raised. None are expected.

## Tell me if
- You get a failure email from Modal about a nightly run.
- The trial prints anything other than TRIAL PASSED.

## Housekeeping
- Chroma Cloud stops serving reads on 22 December. Nothing uses it any more, so it can simply expire.
- Do not change `RULES_VERSION` (the chunking rules) yet: that waits on `viamodal-e5z`.

## Known rough edges
- `viamodal-e5z`: a rewrite that crashes partway through a very long episode can leave its tail
  without speaker names while it looks finished. Blocks the first chunking-rule change.
- `viamodal-8hy`: JSP episode 339 looks like a copy of Geopolitical Cousins episode 3, so search
  can return the same passage twice. Your call whether to exclude it.

## Feedback log
_Your answers to the session-start question, dated, newest first._
