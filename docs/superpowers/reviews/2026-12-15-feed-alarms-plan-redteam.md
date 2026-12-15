# Red team: feed alarms implementation plan

2026-12-15. Reviews `docs/superpowers/plans/2026-12-15-feed-alarms.md` against
`docs/superpowers/specs/2026-12-15-empty-feed-alarm-design.md`. Hostile brief: find why executing
the plan fails. Local files only. No Modal, no network (one local loopback fetch to a closed port).
Settled and not re-argued here: no retry, no "established" check, 45 days, no mute, both alarms.

## Evidence read

- `transcribe.py`. Top-level imports are only `modal`, `os`, `re` and three `corpus` modules
  (l.1-7). No `datetime` anywhere in the file. `parse_all_episodes` (l.60) imports `feedparser`
  inside the function. `transcribe()` (l.422) calls `get_chroma_collection()` (l.458) before the
  parse (l.460). The final raise is at l.569-578. `scheduled_job` (l.1302-1339) has
  `timeout=7200`, the same as `transcribe`'s, and calls the shows sequentially.
- `pyproject.toml`. `transcribe.py` is in ruff's `extend-exclude`. mypy has
  `files = ["corpus", "tests"]`. `feedparser` is not a dev dependency.
- `tests/`. `grep` for `import transcribe`, `from transcribe` and `importlib` across `tests/*.py`
  found nothing. No test loads `transcribe.py`. `uv run pytest --collect-only -q`: 568 tests
  (REAL_EXIT=0).
- `corpus/identity.py`. `_FILENAME_RE` (l.44): `\d{4}` year, `(?:0[1-9]|1[0-2])` month,
  `(?:0[1-9]|[12]\d|3[01])` day. `parse_transcript_filename` returns the date as a `str`.
- `corpus/identity_map.py` l.21 `MAP_DIR = "identity-maps"` and `migration/renumber.py` l.45
  `ARCHIVE_DIR = f"{VOLUME_PATH}/renumbered"`: both directories sit at the volume root.
- `parse_all_episodes` callers: `migration/renumber.py:85`, `probe_expected_backlog.py:54`,
  `probe_live_identity.py:142`. All call it by name with one argument. The plan's wrapper keeps
  that intact. (`migration/reconcile_report.py`, `migration/reid.py`, `speaker_tool.py`,
  `speaker_embed.py` and `probe_embedding.py` import feedparser directly and are unaffected.)
- `downloaded/` (stale, 439 files, newest 2026-08-31): 0 `Unknown Date` files, 5 `Episode
  Unknown` files (`\w+` matches "Unknown", so they parse). Gaps re-derived: Cousins 35/20/17/15,
  JSP 32/28/25/15. The JSP 25-day gap starts 2024-12-16, which matches the plan's "Dec-Jan
  holiday gap" line.
- feedparser, system `py` (6.0.11; the image pins 6.0.12; `uv run` has no feedparser):
  - A well-formed HTML string: `bozo=False`, no `bozo_exception`, no `status`, 0 entries.
  - `http://127.0.0.1:9/feed` (refused): no `status` key, `bozo=True`, `URLError`, 0 entries.
  - `feedparser.api.parse` wraps only `_open_resource` and catches only
    `urllib.error.URLError`. `feedparser.http.get` calls `opener.open(request)` with no timeout.
- Ruff on an explicit path does check `transcribe.py`. `uv run ruff check --select F
  transcribe.py` reports 3 pre-existing F541 errors. A scratch copy of `transcribe.py` with
  `datetime.now(UTC).date()` appended gives `F821 Undefined name 'datetime'` and `F821 Undefined
  name 'UTC'` (REAL_EXIT=1).

## Objection 1 (b then a): the quiet-show glue first runs in the deployed nightly

Task 2 changes `transcribe.py` and then names two checks. Neither one runs the new SHOW QUIET
code.

- **Step 6, the gate, cannot see `transcribe.py`.** Ruff excludes it, mypy is scoped to
  `corpus`/`tests`, and no test imports it. "Expected: clean" is guaranteed whatever Task 2
  writes.
- **Step 7, the live probe, raises FEED EMPTY before the quiet check.** That is by design, and
  the plan says so ("the raise came first"). So the `volume.reload()` / `os.listdir` /
  `datetime.now(UTC)` / `quiet_show_alarm` lines never execute before deploy.
- **The plan's own Step 3 text is a NameError as written.** It writes
  `datetime.now(UTC).date()`, but `transcribe.py` imports neither, and the plan names no import.
  Step 2 is in the same position: `parse_feed`/`empty_feed_alarm` need an import that no step
  names, though Step 7 would catch a missing one there.
- **Why it matters.** The quiet check runs after the night's work, so a NameError there fires on
  every show every night. Each show's `transcribe` then raises, and the developer gets a nightly
  failure email that reads like an alarm. Task 3 Step 2 would see it, but only after deploy, and
  only if somebody reads the call graph rather than the email.
- **Review Focus #5 is never exercised.** It says "both reach the one raise ... read in the live
  run's log". No step produces a quiet show, and Task 3 pre-registers that no alarm fires.

Fix, cheap:
- Add `uv run ruff check --select F821,F401 transcribe.py` to Task 2's gate. It is proven above
  to catch exactly this.
- Move the quiet branch's glue into a tested `corpus` function, so `transcribe` holds one call.
  For example, `quiet_show_alarm(show, os.listdir(...), today)` is already pure. Name the import
  line explicitly in Step 3.

## Objection 2 (b): the plan assumes feedparser always returns, and the hang shape breaks the anti-goal

The spec's premise (l.7) is that feedparser "returns an empty entry list on a network failure".
The plan builds on it: Review Focus #2, plus the claim in its Architecture line that
`scheduled_job`'s per-show isolation already does the job. The installed source says otherwise
for two shapes:

1. **No timeout.** `feedparser.http.get` calls `opener.open(request)` with no timeout, and
   urllib's default is to block forever. If a server accepts the connection and then stalls the
   body, `transcribe` blocks until its 7200 s timeout. `scheduled_job` has the same 7200 s and
   runs the shows in order. A stall on Cousins therefore uses up the parent's whole budget, and
   JSP never runs that night.
   - This breaks the spec's anti-goal: "an alarm must not stop the other show from running". It
     is not caused by the alarm, but the plan claims the isolation already covers this case.
   - The email that arrives is a Modal timeout, not `FEED EMPTY`. It carries no status, against
     Goal 1.
2. **Errors after the open.** Only `URLError` around the open is caught. A connection reset or
   `IncompleteRead` while reading the body propagates out of `parse` as a raw exception. That is
   still loud, but it is not `FEED EMPTY`, so the runbook's prefix search misses it.

The unit tests cannot find either: `feed_fetch_of` is tested on hand-written dicts, and the dev
environment has no feedparser at all.

Fix:
- In `parse_feed`, fetch with a timeout and hand the bytes to `feedparser.parse`. `requests` is
  already in the image, and the alarm wants the status anyway. Alternatively, set a socket
  timeout around the call.
- Wrap the fetch so that any exception becomes a `FeedFetch(status=None, bozo=True, error=...)`.
  It then reaches `empty_feed_alarm` with the prefix.
- Add one test with a stalled loopback server, or at least the refused-port case above, run
  under system `py`, which has feedparser.

## Objection 3 (c): newest-date-wins fails open, the same silent disarm the spec rejected

`quiet_show_alarm` takes the max date among the show's filenames. The date in the filename is the
publisher's `pubDate` (`parse_all_episodes` l.75-84), and the regex accepts any 4-digit year. One
transcript dated in the future disarms the alarm for that show until the calendar reaches that
date:
- a year typo such as `2072`;
- an item scheduled ahead and exposed early;
- a re-dated entry, a shape this repo already guards against (`guard_transcribe`, "renumbered or
  re-dated episodes", `corpus/planning.py` l.158-168).

In that case `(today - newest).days` is negative, so it is always `<= 45`, and nothing says so.
The spec dropped the "established" test precisely because "a filename-matching test could disarm
itself silently". The max over publisher-supplied dates has the same property, and nobody will
look for it in six months.

A second, smaller trap: `_FILENAME_RE` accepts `2026-02-30` (any day 01-31 in any month). If
`quiet_show_alarm` converts with `date.fromisoformat`, one such hand-named or migrated file raises
`ValueError` every night for that show.

Fix:
- Ignore, and name in the message, any date after `today + 1`.
- Parse with a `try`.
- Add one test for each.

## Fixed check: sentences that set two facts side by side

| # | Text | Fact pair | Third claim a reader infers | Verdict |
|---|---|---|---|---|
| 1 | Plan l.24 "live volume listing, 469 files, all parse" | 469 entries; none fail to parse | Everything at the volume root is a dated transcript | **Unsupported implicature.** `identity-maps/` and `renumbered/` live at the root (`corpus/identity_map.py:21`, `migration/renumber.py:45`), and Review Focus #4 names them itself. Either 469 counts files only (an unstated filter) or "all parse" is false. Harmless to the alarm, which ignores non-matches, but the sentence overstates what it measured. |
| 2 | Plan l.33 "The 35/32 figures from the stale cache are confirmed, so 45 stands" | cache gaps; live gaps equal | none of the 30 newer files opened a larger gap, so the margin of 10 days or more holds | Supported, since the live listing is a superset. It does not establish that the margin holds in future. Settled, not argued. |
| 3 | Plan l.37 "HTML error page with HTTP 200: `bozo` is set, status 200, 0 entries" | status 200; 0 entries | the message will always carry a parse error | **Partly unsupported.** A well-formed HTML body parses with `bozo=False` and no exception (measured, 6.0.11). Over HTTP, bozo is set only via the Content-Type check (`NonXMLContentType`) when the page is served as non-XML. The alarm still fires, since it keys on the count, but the message can read `bozo=False error=None`. The test fixture is a dict, so it cannot tell. |
| 4 | Plan l.38 "no HTTP response at all: ... no `status` key" | no response; no status | every network failure takes this shape | **Unsupported.** True for a refused connection (measured: `URLError`, no status, bozo True). False for a stalled read (it never returns) and for a reset mid-body (it raises). Objection 2. |
| 5 | Plan l.7 "`scheduled_job` is unchanged; its per-show isolation and final raise already produce the Modal failure email" | per-show `try`; final raise | the other show always runs | **Unsupported** for a hang: the parent and child timeouts are both 7200 s. Objection 2. |
| 6 | Plan l.103 "It writes nothing; the show name matches no files" | no transcript path; no match | the probe has no side effects | Supported. `get_chroma_collection` is `get_or_create` on an existing collection, and the raise precedes `plan_show`. |
| 7 | Plan l.99 + l.74 "Gate ... Expected: clean" after modifying `transcribe.py` | gate is clean; `transcribe.py` was changed | the change was checked | **Unsupported implicature.** The gate does not cover `transcribe.py`. Objection 1. |
| 8 | Spec l.51-52 "35 ... and 32 ..., measured on the stale ... copy, so the margin is ~10 days" | two gaps; 45 threshold | margin of about 10 days | Supported (45 − 35). |

**Residual decomposition.**
- **The plan's "469" is never decomposed.** From neighbouring records it sums as follows; this is
  inferred, not measured:
  - Observing Japan 7 + Cousins 87 + JSP 375 = 469.
  - 87 is Cousins' feed count on 2026-12-14 (all SKIP, so each has a transcript).
  - 375 = 350 JSP feed entries (346 SKIP + 4 EXCLUDE) + 25 volume-only files.
  - 25 = 469 − 444, from operations.md's 2026-12-14 reconcile. Check: feed 87 + 350 + 7 = 444.
  - Against the 2026-09-02 cache (76 / 356 / 7 = 439), that is +11 Cousins and +19 JSP = +30.
  - It sums only if each of the 4 EXCLUDE episodes has exactly one file on the volume.
- **Unresolved: the volume read 469 on both 12-14 and 12-15.** JSP's newest transcript is dated
  12-14. For both counts to hold, that episode must already have been on the volume at the 12-14
  reconcile, and the 12-15 nightly must have added nothing. Neither the plan nor operations.md
  records the times, so this is UNKNOWN, not wrong.
- **Test count:** 568 collected today. Task 1 Step 4's "previous + 9" therefore expects 577.

## Not objected to

- `parse_all_episodes` keeps its signature for all three external callers.
- `migration/renumber.py` ships `corpus` and `transcribe` together, so a top-level
  `corpus.alarms` import in `transcribe.py` resolves there too.
- The Cousins date checks out: 2026-12-04 + 46 = 2027-01-19, and the 09:00 UTC cron fires that
  day.
- Step 4's header change has no consumer: grep for "episodes failed" finds only the raise itself,
  plans, ledgers and memory.
- The no-write anti-goal holds on both paths.
