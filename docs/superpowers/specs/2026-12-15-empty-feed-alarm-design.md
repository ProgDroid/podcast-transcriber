# Feed alarms: empty feed and quiet show (short design)

2026-12-15. Source: `docs/parking-lot.md` (entry of 2026-12-14). Red-team review:
`docs/superpowers/reviews/2026-12-15-empty-feed-alarm-design-redteam.md`.

## Why
`parse_all_episodes` never checks the fetch: `feedparser` returns an empty entry list on a
network failure, an HTTP error or an error page, and the planner reads that as "nothing to do".
Separately, a show can stop publishing while its feed still lists old episodes, which is also
silent: The Observing Japan Podcast published nothing from 2026-06-19 until it was dropped on
2026-12-14, and nothing told the developer. The cost in both cases is ingestion stopping without
anyone knowing. The developer's alarm channel is the Modal failure email, which `scheduled_job`
already sends when any show raises.

## Goals / non-goals
- Goal (fast alarm): a polled show whose feed yields 0 episodes fails that night, with the feed's
  HTTP status and parse error in the message.
- Goal (slow alarm): a polled show with no transcript dated within the last 45 days fails, naming
  its newest transcript date.
- Non-goal: a feed that shrinks without reaching 0. A mute or snooze: a persistent false alarm is
  answered by dropping the show from `scheduled_job` and deploying, as was done for Observing Japan.
- Non-goal: state carried between nights.
- Anti-goal: an alarm must not stop the other show from running, and must never cause a write or
  delete.

## Approaches
- A. Fail on the first empty read.
- B. Re-fetch once after ~2 minutes, fail if still empty. The developer first chose B, then
  dropped it after the review: the only well-documented empty read (Observing Japan, 2026-12-14)
  depended on where the feed was fetched from (Modal got 0, a local fetch got 7 the same day),
  not when, and no quick recovery is on record. A retry would not have helped.
- C. Fail after two empty nights in a row. Needs saved state and delays a real outage by a day.
- Staleness alone (newest transcript date). Catches a show that went quiet with no fetch facts
  or sleep, but notices a broken feed 45 days late.
- **Chosen: A plus the staleness check.** A fast email for "the feed broke", a slow one for "the
  show went quiet".

## Design
- **No "established" test.** Every show in `scheduled_job`'s list is established by being there.
  (A filename-matching test could disarm itself silently if a show's name stopped matching.)
- **Empty feed.** Empty = `parse_all_episodes` returned 0 episodes with audio (also covers a feed
  whose entries lost their enclosures). `transcribe()` raises `RuntimeError("FEED EMPTY: <show>
  ...")` right after the parse, naming the HTTP status, the `bozo` flag and `bozo_exception`. No
  planning or work happens for that show that night; with 0 feed episodes there was none.
- **Quiet show.** After the night's work for the show, the newest date among that show's
  transcripts on the volume (filenames parsed by `parse_transcript_filename`, "Unknown Date"
  ignored) is compared with today (UTC). Older than 45 days, or no dated transcript at all, raises
  `RuntimeError("SHOW QUIET: <show> newest transcript <date>, <n> days ago ...")`. It runs after
  the work so a just-transcribed episode counts and the alarm never blocks that night's repairs.
  If the show also had episode failures, both appear in the one raise.
- 45 days: the largest gaps seen are 35 days (Cousins) and 32 (Jacob Shapiro), measured on the
  stale local `downloaded/` copy, so the margin is ~10 days. A constant in `corpus/`, beside
  the other planner constants.
- `scheduled_job` already isolates each show and raises at the end; nothing changes there.
- Added after the plan review: the feed is fetched with a 60 s socket timeout (feedparser sets
  none, so a stalled feed would hang the show for 2 h and starve the other one), and a
  transcript dated after tomorrow is left out of the newest date and reported as
  `FUTURE-DATED TRANSCRIPT` (otherwise one bad date would disarm the quiet check silently).

## Builder's calls
- Both decisions are pure functions in `corpus/` (no Modal, no network), unit-tested; `transcribe`
  passes in the fetch facts, the volume's filenames and today's date.
- `parse_all_episodes` gains a way to report the fetch facts (status, bozo, exception) without
  changing what its existing callers receive.
- The 35/32-day gaps are re-measured on a refreshed copy of the volume before the threshold is
  fixed; if a gap exceeds ~40 days, raise the threshold and say so.
