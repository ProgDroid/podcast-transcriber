# Red team: empty-feed alarm design

2026-12-15. Reviews `docs/superpowers/specs/2026-12-15-empty-feed-alarm-design.md`.
Hostile brief: find why this is the wrong thing to build. Local files only; no Modal, no network.

## Evidence read

- `transcribe.py`: `parse_all_episodes` (l.60), `transcribe()` (l.422), `scheduled_job()` (l.1302).
  Both polled feeds are `feeds.captivate.fm`. Observing Japan (Substack,
  `api.substack.com/feed/podcast/868206/...`) was dropped in fe54073.
- `.beads/issues.jsonl`, `viamodal-5zq`: the 2026-12-14 09:00 UTC nightly printed `Found 0 episodes`
  for Observing Japan; **the same URL fetched locally that day returned HTTP 200 with 7 items**.
  The issue's hypothesis was "Substack treating Modal egress differently (block/challenge page)". Its
  stated first step was "fetch the URL from inside a Modal container and look at status/body". It
  was closed without that step: the show was dropped and the probe made moot.
- `docs/parking-lot.md`: "Observing Japan's feed returned 0, then 7 **minutes later**, on
  2026-09-02". `speaker_tool.py:546` and two specs say "minutes later" or "minutes apart". The
  cutover memory says "a second run was clean" and gives no interval.
- `.superpowers/sdd/2026-09-02-speaker-grouping-ship-1/task-5-report.md`: one more empty read, on
  **Captivate** (Geopolitical Cousins): `http=None entries=0 bozo=True err=<urlopen error [WinError
  10060] ...>`. That was a LOCAL Windows fetch, not Modal. A fetch exception, not an empty 200.
- `fe54073`: Observing Japan "ran weekly from 2026-05-12 to 2026-06-19 and has published nothing
  since". It was noticed on 2026-12-14.
- Cadence, measured from filenames in `downloaded/` (stale cache, 439 files, newest 2026-08-31).
  These are the largest gaps between consecutive episode dates:
  - Geopolitical Cousins: 35 d (from 2025-07-31), 20, 17, 15.
  - Jacob Shapiro: 32 d (from 2025-08-08), 28, 25, 15.
  - Observing Japan: 7 d throughout, then nothing.
- `speaker_tool.py::resolve_audio_urls` already prints `http= entries= bozo= no_enclosure= err=`.
  That is the fetch-facts reporter the spec's "Builder's calls" proposes to grow.

## Objection 1 (b, assumed requirement): the retry is calibrated against a failure nobody diagnosed

The spec's goal 2 and approach B rest on the claim that empty reads are minutes-long blips, which a
120 s re-fetch filters. The record does not establish this, in three ways:

1. **Interval.** The only recorded recovery interval is "7 minutes later" (parking lot). Nothing
   shows a recovery within 120 s. A 7-minute blip would get through a 2-minute retry and send the
   email that goal 2 says must not be sent.
2. **Host.** Both Modal-side empty reads were on **Substack**, and Substack is no longer polled. No
   empty read has been recorded from Modal against Captivate, which hosts both remaining shows.
   The one Captivate empty was a local Windows connect timeout.
3. **Mechanism.** The only *nightly* empty read (2026-12-14) diverged by vantage point, not by
   time: Modal got 0 and local got 7 on the same day. If the hypothesis in 5zq (egress block) is
   right, a re-fetch from the same container 120 s later reads the same challenge page. In that
   case B equals A plus two minutes of sleep, and the retry is dead code.

The cheap disambiguating probe was already written down in 5zq: fetch from inside a Modal
container and read status and body. It was never run. The project's own memory
(`probe-cheap-before-scoping`) says to take that probe first. Until it runs, the retry interval is
a guess. The design should at least log the *first* read's status, bozo flag and exception on every
empty-then-recovered night, so that the interval and mechanism get measured in production instead
of assumed. The spec prints only "the first read was empty", which discards exactly the data that
would calibrate B.

## Objection 2 (a, simpler design with most of the value): alarm on staleness, not emptiness

The problem the spec states is "ingestion stops silently and indefinitely". It then narrows that
to one shape of it, a fetch that returns 0. **The one silent stop in this repo's history did not
have that shape.** Observing Japan published nothing for about 178 days (2026-06-19 to 2026-12-14)
while its feed went on listing 7 entries, apart from two empty reads. This design would not have
fired once in those six months, except on the two empty reads it is built to ignore.

A newest-transcript-age check would have caught it. Since the spec already lists the volume to
decide "established", the check is a few more lines:

- Take the max of the filename dates for the show, via `parse_transcript_filename`, and raise if
  it is older than about 45 days.
- It needs no fetch facts, no sleep, no injected fetch and no state carried between nights.
- It covers a dead feed, a moved feed (whether the old URL 404s or stays up frozen), a feed that
  shrinks (the spec's non-goal), feeds whose entries lose their enclosures, a cancelled show, and
  a pipeline bug that skips new episodes. The empty-feed alarm covers only the first of these, and
  only when the failure surfaces as 0 entries.
- The cost is latency: about 45 days instead of about 1. Measured on the stale cache, the largest
  historic gaps are 35 d (Cousins) and 32 d (JSP), so 45 d leaves a margin of at least 10 d. Rerun
  that measurement on a fresh `downloaded/` before fixing the threshold.

Against "indefinite", 45 days is most of the value. The empty check can stay as the fast path,
but it is the narrower of the two.

Related simplification: **drop the "established" predicate.** The hard-coded `shows` list in
`scheduled_job` is already the set of established shows. Both entries hold hundreds of transcripts,
so the predicate is true for every show polled today, and it **fails open**. If `show_name` stops
matching the filenames (a rename, a typo, a new show whose feed is blocked from Modal from its
first night), the predicate returns false and the alarm disarms itself silently, which is the
failure the alarm exists to catch. "Any show in the list whose feed yields 0 is a failure" is
simpler and has no silent branch.

## Objection 3 (c, the 6-month collision): a stateless alarm with no mute on a single shared channel

The non-goal of carrying no state between nights means that a real, persistent empty feed raises
**every night until a code change and a deploy remove the show**. That remedy suited Observing
Japan, which was dormant. It is not available for Jacob Shapiro, the main show. If the cause is
egress (the open hypothesis in 5zq, and Captivate is a third-party host just as Substack was), the
fix lies outside this repo, and the nightly stays red for as long as the fix takes.

During that time, every other failure class arrives inside an email the developer has learned to
expect: `RECHUNK HELD`, `TRANSCRIBE REFUSED`, per-episode failures, identity verification
shortfalls. `scheduled_job` concatenates them into one `RuntimeError`, and Modal sends one email.
Project memory (`what-is-actually-deployed.md` item 5) already says the failure email is not the
verdict and must be checked against `get_call_graph()`. So the design adds a persistent signal to a
channel that is already known to be ambiguous.

The reverse case also holds. When anything else keeps the nightly red for a stretch (operations.md
documents the `RECHUNK_CAP` hold as making "the nightly end as a failure whenever the cap holds an
episode back"), a new FEED EMPTY line gets buried in it.

At a minimum the spec should say how a known, persistent empty feed is acknowledged without
deleting the show from ingestion. One option is a per-show "expected empty until <date>" constant,
which is state in code, not in a store. The other is a distinct failure prefix that the developer
can filter on.

## Fixed check: sentences that set two facts side by side

| # | Spec text | Fact pair | Inferred third claim | Verdict |
|---|---|---|---|---|
| 1 | l.6-8 "feedparser returns an empty entry list on a network failure... and the planner reads that as 'nothing to do'" | feedparser empties on failure; planner treats empty as no work | an empty read is a fetch failure, never a valid state | Supported for the polled shows (a podcast feed going legitimately empty is not a real case here). |
| 2 | l.8-9 "A transient outage costs nothing... but a feed that moves or dies for good would stop ingestion silently and indefinitely" | transient empties self-heal; a permanent loss is silent | **a feed that moves or dies shows up as 0 entries**, so an empty-check covers "dies" | **UNSUPPORTED IMPLICATURE.** The only recorded death (Observing Japan) kept a non-empty feed for six months. A moved feed can redirect or stay up frozen. Neither fact establishes that death means emptiness. This drives Objection 2. |
| 3 | l.9-10 "alarm channel is the Modal failure email, which `scheduled_job` already sends when any show raises" | email exists; scheduled_job raises on any show failure | the email is a reliable, distinguishable signal for this failure | **Unsupported.** Project memory says the email does not reliably name today's run, and it merges every failure class into one message. Feeds Objection 3. |
| 4 | l.15-16 + l.24-25 "a blip of the kind measured on 2026-09-02 (0 entries, full list minutes later)" / "Re-fetch once after ~2 minutes... Filters the measured blip shape" | a blip recovered "minutes later"; the retry waits 2 minutes | **the measured blip recovers within 120 s** | **UNSUPPORTED IMPLICATURE.** The parking lot says 7 minutes. That blip was on Substack, not Captivate. The only nightly empty differed by vantage point, not by time. This is the strongest finding and is folded into Objection 1. |
| 5 | l.25 "cheap (a CPU container sleeping; `transcribe` has a 2 h timeout)" | CPU sleep; 2 h timeout | the sleep cannot affect the run | Mostly supported. `transcribe` blocks on `process_episodes.remote` inside the same 2 h, so on a recovered night the GPU work has 2 minutes less budget. Negligible, but "cannot affect" is not quite true. |
| 6 | l.30-31 "Established = at least one file... A show with none keeps today's behaviour" | the predicate's definition; the fallback is silent | only harmless new shows are non-established | **Unsupported.** A show-name mismatch or a feed blocked from day one also lands in the silent branch. See Objection 2. |
| 7 | l.38-39 "The raise happens before planning... With 0 feed episodes the feed-driven planner had none to do anyway" | the raise precedes planning; the planner is feed-driven | raising loses nothing that night | Supported: `plan_show` enumerates only `episodes`. A minor loss: the nightly absolute `identity backlog` line, which the code calls "the number a human compares across nights", is not printed that night. |
| 8 | l.39-40 "per-show `try` isolates it, and its final raise produces the email" | per-show try; final raise | the other show still runs | Supported by `scheduled_job` (l.1330-1340). |

**Residuals.** The spec itself states no N total / M present / K missing triple. The message
includes only "the transcript count held". The counts it leans on, from neighbouring records,
decompose as follows:

- **2026-09-02 reconcile:** `feed=` 433 to 426. The drop of 7 equals Observing Japan's 7 entries.
  It sums.
- **`volume=439 feed=433`:** the 6 excess volume files are JSP episodes 1-6, which have aged off
  the feed (operations.md). It sums.
- **operations.md, 2026-12-14:** `volume=469 feed=444 FEED_UNREACHABLE=27`. 469 − 444 = 25, not 27.
  The remaining 2 are presumably feed entries with no file under the same triple (the renumbered
  343 and 345, whose volume files are still named 271 and 273):
  - 442 matched + 27 unreachable = 469.
  - 442 matched + 2 feed-only = 444.
  - **This rests on an inference, not a measurement.** operations.md says "not decomposed further".
  - This sits outside the spec. It matters only if the FEED EMPTY message is meant to compare
    "count held" against the feed count, which on JSP differs by design.

## Not objected to

The anti-goals (no write or delete, other show isolated) are met by raising before planning
inside the existing per-show `try`. Putting the pure decision in `corpus/` is consistent with
house style.
