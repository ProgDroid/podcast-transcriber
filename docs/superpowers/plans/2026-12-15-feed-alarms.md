# Feed Alarms Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The nightly fails a show loudly when its feed yields 0 episodes (`FEED EMPTY`) and when its newest transcript is more than 45 days old (`SHOW QUIET`).

**Architecture:** Pure decision functions and a fetch-facts converter in a new `corpus/alarms.py` (no Modal, no network, unit-tested). `transcribe.py` fetches the feed itself with a timeout, hands the bytes to feedparser, calls the functions, and raises or appends to its existing failure list. `scheduled_job` is unchanged; its per-show isolation and final raise already produce the Modal failure email.

**Tech Stack:** Python 3.12, feedparser 6.0.12 (Modal image; not in the `uv` env), urllib, Modal, pytest, ruff, mypy, uv.

**Spec:** `docs/superpowers/specs/2026-12-15-empty-feed-alarm-design.md` (review: `docs/superpowers/reviews/2026-12-15-empty-feed-alarm-design-redteam.md`). Plan review: `docs/superpowers/reviews/2026-12-15-feed-alarms-plan-redteam.md`. Bead: `viamodal-frq`.

## Global Constraints

- Threshold: `QUIET_SHOW_DAYS = 45`; quiet means strictly more than 45 days between the newest transcript date and today (UTC). Exactly 45 is not quiet.
- No "established" test: every show `transcribe` is called for is subject to both alarms.
- No retry, no sleep, no state carried between nights, no mute.
- An alarm never writes or deletes anything.
- Messages start with the exact prefixes `FEED EMPTY:`, `SHOW QUIET:` and `FUTURE-DATED TRANSCRIPT:` (the runbook and log searches key on them).
- Feed fetch timeout: `FEED_TIMEOUT_S = 60` per socket operation. A stalled feed must fail that show, not hang `transcribe` for its 7200 s and starve the other show (`scheduled_job` shares the same 7200 s).
- `parse_all_episodes(feed_url)` keeps its signature and return value: `migration/renumber.py`, `probe_expected_backlog.py` and `probe_live_identity.py` call it.
- Gate: `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest`, PLUS `uv run ruff check --select F transcribe.py`. `transcribe.py` is in ruff's `extend-exclude` and outside mypy's `files`, and no test imports it, so without the extra command an undefined name in it ships unseen (naming the file explicitly overrides the exclude). Format with `uv run ruff format .`, never by naming `transcribe.py`.
- Repo is public: no Fly app name, hostnames or billing figures in code, docs or commits.

## Measured inputs (2026-12-15, live volume listing, 469 files, all parse)

`MSYS_NO_PATHCONV=1 uv run modal volume ls podcast-transcripts / --json`, dates parsed with `parse_transcript_filename`:

| Show | newest transcript | age on 12-15 | largest gaps |
|---|---|---|---|
| Geopolitical Cousins | 2026-12-04 | 11 d | 35, 20, 17 |
| The Jacob Shapiro Podcast | 2026-12-14 | 1 d | 32, 28, 25 |

The 35/32 figures from the stale cache are confirmed, so 45 stands. If Cousins publishes nothing more, `SHOW QUIET` first fires in the 2027-01-19 nightly (46 days after 12-04).

Measured on feedparser 6.0.11 (system `py`; the image pins 6.0.12): `feedparser.http.get` passes no timeout to urllib, and `api.parse` catches only `URLError` around the fetch.

## Review Focus

1. A feed that returns an HTML error page with HTTP 200: `bozo` is set, status 200, 0 entries. Expect `FEED EMPTY` naming status 200 and the parse error (Task 1 test).
2. No HTTP response at all (DNS failure, refused, timed out, reset mid-read): the fetch raises. Expect `FEED EMPTY` with `status=none` and the exception, never a raw traceback or a hang. (Corrected by the final review: a timeout or reset AFTER the headers arrive keeps the real status, e.g. `status=200` with the error; `none` means no headers came.) (Task 1 test for the message; Task 2 Step 1 catches every exception).
3. A feed with entries but no enclosures: 0 episodes although entries exist. Expect `FEED EMPTY` saying `entries=<n>` (Task 1 test).
4. Another show's transcripts on the volume (one whose name contains this show's name), non-transcript entries (`renumbered`, `identity-maps`), a filename with an impossible date (`2026-02-30`, which `_FILENAME_RE` accepts), and a transcript dated in the future: none may count toward the newest date or crash; the future-dated one is reported (Task 1 tests).
5. The quiet check running in the real container: it is after the GPU work and outside every gate, so a NameError there would first surface in the deployed nightly. Task 2 Step 8 runs it against the real volume before any deploy.

---

### Task 1: `corpus/alarms.py`, the decisions

**Files:**
- Create: `corpus/alarms.py`
- Test: `tests/test_alarms.py`

**Interfaces:**
- Produces:
  - `QUIET_SHOW_DAYS: int = 45`, with a comment giving the measured gaps (35 Cousins, 32 JSP, live volume 2026-12-15) and why it is a constant (same reason as the caps in `corpus/planning.py`).
  - `@dataclass(frozen=True) class FeedFetch: status: int | None; bozo: bool; error: str | None; entries: int`
  - `feed_fetch_of(parsed: Mapping[str, Any], status: int | None, fetch_error: BaseException | None) -> FeedFetch`: `status` and `fetch_error` come from the caller's own fetch; `bozo` is `bool(parsed.get("bozo"))`; `error` is `fetch_error` if given, else `parsed.get("bozo_exception")`, formatted `f"{type(e).__name__}: {e}"`, or None; `entries` is `len(parsed.get("entries", []))`. Tests pass plain dicts.
  - `empty_feed_alarm(show: str, episode_count: int, fetch: FeedFetch) -> str | None`: None when `episode_count > 0`; otherwise a message starting `FEED EMPTY: <show>` naming `status=<n or none>`, `bozo=<bool>`, the error, and `entries=<n>`.
  - `quiet_show_alarms(show: str, filenames: Iterable[str], today: date, threshold_days: int = QUIET_SHOW_DAYS) -> list[str]`: considers filenames where `parse_transcript_filename(f)` returns an exact match on `show`; a date that `date.fromisoformat` rejects is skipped. A date later than `today + 1 day` is left out of the newest-date computation and yields its own `FUTURE-DATED TRANSCRIPT: <show> <filename>` entry (one day of slack for feeds dated in a timezone ahead of UTC). Then, if `(today - newest).days > threshold_days`, a `SHOW QUIET: <show>` entry naming the newest date and the age in days; with no usable transcript, `SHOW QUIET: <show> has no dated transcript on the volume`. Empty list when all is well.

- [ ] **Step 1: Write the failing tests** in `tests/test_alarms.py`:
  - `test_feed_with_episodes_is_not_an_alarm`: `empty_feed_alarm("S", 3, FeedFetch(200, False, None, 3)) is None`.
  - `test_empty_feed_names_status_and_error`: `feed_fetch_of({"bozo": 1, "bozo_exception": ValueError("not xml"), "entries": []}, 200, None)` → alarm starts `"FEED EMPTY: S"` and contains `"status=200"`, `"bozo=True"`, `"ValueError: not xml"`, `"entries=0"`.
  - `test_fetch_exception_reads_as_status_none`: `feed_fetch_of({"bozo": 0, "entries": []}, None, TimeoutError("timed out"))` → `status is None`, `error == "TimeoutError: timed out"`; alarm contains `"status=none"`.
  - `test_fetch_error_wins_over_parse_error`: both given → `error` is the fetch error's text.
  - `test_entries_without_audio_still_alarm`: `empty_feed_alarm("S", 0, FeedFetch(200, False, None, 12))` contains `"entries=12"`.
  - `test_recent_transcript_is_not_quiet`: `["S - Episode 5 - 2026-12-04.txt"]`, today `date(2026, 12, 15)` → `[]`.
  - `test_exactly_threshold_is_not_quiet_and_one_more_is`: newest 2026-12-04; today 2027-01-18 (45 d) → `[]`; today 2027-01-19 (46 d) → one entry starting `"SHOW QUIET: S"` containing `"2026-12-04"` and `"46"`.
  - `test_newest_date_wins`: files dated 2026-01-01 and 2026-12-10, today 2026-12-15 → `[]`.
  - `test_other_shows_and_non_transcripts_are_ignored`: show `"Cousins"`; files `["Geopolitical Cousins - Episode 9 - 2026-12-14.txt", "renumbered", "identity-maps", "Cousins - Episode 1 - 2026-01-01.txt", "x.json"]`, today 2026-12-15 → one `SHOW QUIET` entry naming 2026-01-01.
  - `test_impossible_date_is_skipped_not_raised`: `["S - Episode 1 - 2026-02-30.txt", "S - Episode 2 - 2026-12-10.txt"]`, today 2026-12-15 → `[]`.
  - `test_future_date_is_reported_and_cannot_disarm`: `["S - Episode 1 - 2026-01-01.txt", "S - Episode 2 - 2027-06-01.txt"]`, today 2026-12-15 → two entries: one starting `"FUTURE-DATED TRANSCRIPT: S"` naming the 2027 file, one `"SHOW QUIET: S"` naming 2026-01-01.
  - `test_tomorrow_is_not_future`: newest dated 2026-12-16, today 2026-12-15 → `[]`.
  - `test_show_with_no_transcript_is_quiet`: no matching files → one entry containing `"no dated transcript"`.

- [ ] **Step 2: Run** `uv run pytest tests/test_alarms.py -v`. Expected: collection FAILS with `ModuleNotFoundError: corpus.alarms`.

- [ ] **Step 3: Implement** `corpus/alarms.py` with the Interfaces above. Module docstring: pure, why each alarm exists (one line each), pointer to the spec.

- [ ] **Step 4: Run** `uv run pytest tests/test_alarms.py -v`. Expected: 13 passed. Then the full gate. Expected: clean, total = previous count + 13.

- [ ] **Step 5: Commit** `corpus/alarms.py` and `tests/test_alarms.py` (no bead id: this task does not finish the bead).

### Task 2: wire the alarms into `transcribe`, and document them

**Files:**
- Modify: `transcribe.py` (`parse_all_episodes` near line 60, `transcribe()` near lines 460 and 563-575)
- Modify: `docs/operations.md` (new section after "`TRANSCRIBE REFUSED`: the feed changed shape")
- Modify: `docs/parking-lot.md` (remove the empty-feed entry; it is built)

**Interfaces:**
- Consumes: `FeedFetch`, `feed_fetch_of`, `empty_feed_alarm`, `quiet_show_alarms` from Task 1.
- Produces: `FEED_TIMEOUT_S = 60` and `parse_feed(feed_url: str) -> tuple[list[dict], FeedFetch]` in `transcribe.py`. `parse_all_episodes(feed_url)` becomes `return parse_feed(feed_url)[0]`.

- [ ] **Step 1: Fetch with a timeout.** In `parse_feed`, fetch the bytes with `urllib.request.urlopen(urllib.request.Request(feed_url, headers={"User-Agent": feedparser.USER_AGENT}), timeout=FEED_TIMEOUT_S)`, keeping the response status. `urllib.error.HTTPError` → its `.code` as status, empty body, the error kept; any other `Exception` → status None, empty body, the error kept. Then `feedparser.parse(body)` and the existing entry loop, unchanged. Return the episodes and `feed_fetch_of(parsed, status, error)`. Imports (`urllib.request`, `urllib.error`) go inside the function, as `feedparser` already does.

- [ ] **Step 2: Empty-feed check.** In `transcribe()`, call `parse_feed`, print the existing `Found N episodes in feed.` line, then `alarm = empty_feed_alarm(show_name, len(episodes), fetch)`; if set, print it and `raise RuntimeError(alarm)` before `plan_show`. Add the `corpus.alarms` names to the function's existing local import block.

- [ ] **Step 3: Quiet-show check.** After the identity block and before `print("\nAll done.")`: `volume.reload()` (so an episode written by `process_episodes` this run is seen), then for each entry of `quiet_show_alarms(show_name, os.listdir(VOLUME_PATH), datetime.now(UTC).date())`, print it and append it to `failures`. Add `from datetime import UTC, datetime` to the function's local imports; `transcribe.py` has no module-level datetime import.

- [ ] **Step 4: Fix the final raise's header.** Replace `f"{len(failures)} of {work} episodes failed:"` with `f"{show_name}: {len(failures)} problem(s), {work} episode(s) of work planned:"` so a lone `SHOW QUIET` does not read "1 of 0 episodes failed".

- [ ] **Step 5: Runbook.** In `docs/operations.md`, a section "`FEED EMPTY`, `SHOW QUIET` and `FUTURE-DATED TRANSCRIPT`": what each means and names; first checks for `FEED EMPTY` (fetch the feed locally and compare with the message's status, since Modal and local fetches have differed before: Observing Japan, 2026-12-14); for `SHOW QUIET` (the show's site: hiatus, cancelled, moved feed); for `FUTURE-DATED TRANSCRIPT` (the feed's pubDate for that episode). The remedy for an alarm you accept: drop the show from `scheduled_job` and deploy (fe54073). State the 2027-01-19 Cousins date.

- [ ] **Step 6: Gate.** `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest && uv run ruff check --select F transcribe.py`. Expected: clean. Control for the last command: temporarily delete the `datetime` import, confirm it reports `F821 Undefined name`, restore it.

- [ ] **Step 7: Live probe of the empty path, before any deploy.**
  `MSYS_NO_PATHCONV=1 uv run modal run transcribe.py::transcribe --feed-url "https://feeds.captivate.fm/this-feed-does-not-exist-frq/" --show-name "Alarm Probe"`
  Expected: `Found 0 episodes in feed.`, then `FEED EMPTY: Alarm Probe` with a status (pre-registered: 404, or 200 with `bozo=True`; anything else, report it), non-zero exit, and no planning lines. It writes nothing.

- [ ] **Step 8: Live probe of the quiet path, before any deploy.** Ask the developer first: it runs the undeployed code as the real Geopolitical Cousins nightly step.
  `MSYS_NO_PATHCONV=1 uv run modal run transcribe.py::transcribe --feed-url "https://feeds.captivate.fm/geopolitical-cousins/" --show-name "Geopolitical Cousins"`
  Pre-registered: `Found 87 episodes in feed.` (or more if one was published), `0 to transcribe, 0 to re-embed, 0 to rechunk (0 left).`, `identity backlog 0`, no `FEED EMPTY` / `SHOW QUIET` / `FUTURE-DATED`, `All done.`, exit 0. A NameError or traceback here is the defect this step exists to catch.

- [ ] **Step 9: Commit** `transcribe.py`, `docs/operations.md`, `docs/parking-lot.md`, with `viamodal-frq` alone on the body's last line before the trailer.

### Task 3: deploy and watch (needs the developer's yes)

- [ ] **Step 1:** Ask the developer before deploying. Then `uv run modal deploy transcribe.py`; record the new version from `modal app history podcast-transcriber`.
- [ ] **Step 2:** Pre-registered for the next nightly: both show blocks as today, no `FEED EMPTY` / `SHOW QUIET` / `FUTURE-DATED` (ages 11 and 1 days on 12-15), call graph all SUCCESS.
- [ ] **Step 3:** Close `viamodal-frq` and update `NEXT.md` (the three new failure-email causes and the 2027-01-19 Cousins date).
