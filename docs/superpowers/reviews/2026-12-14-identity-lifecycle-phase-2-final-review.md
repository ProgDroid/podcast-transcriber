# Final whole-branch review: identity lifecycle phase 2 (cf5d855..50847ec)

Reviewer: final review, read-only. No `modal` command run, no test suite re-run (the controller's gate at
50847ec is taken as given: ruff, format, mypy incl. transcribe.py and rechunk_trial.py, pytest, 539 tests).

How it was reviewed: not the 5131-line package diff in one read. In passes: (1) the plan, the ledger,
globals and plan-globals; (2) the code at HEAD for every non-test file the range touches
(`corpus/identity_map.py`, `corpus/rechunk.py`, `corpus/writing.py`, `corpus/trial.py`,
`rechunk_trial.py`, the `corpus/identify.py`/`planning.py`/`showplan.py` diffs, the whole
`transcribe.py` diff plus the unchanged code around it: `transcribe()`, `process_episodes`' EMBED_ONLY and
TRANSCRIBE loops, `repair_identity`, `bulk_embed`); (3) `corpus/completeness.py` and `decide_action`
in full; (4) the docs diff, then a repo-wide grep for stale claims; (5) spec §3.4, §3.5, §3.8, §3.9 and
Part 6; (6) test names for every new file, the `test_identify.py` diff and the crash-recovery flow test
in full. Other test bodies were not read line by line.

## Verdict

**With fixes.** 0 Critical, 2 Important, 13 Minor.

Both Important findings are about what happens between deploy and the cap raise, and about the RULES_VERSION constraint
the docs lift too early. Neither needs a code change to merge safely if the owner accepts the stated
trade. Each item below gives the cheapest fix.

## Critical

None. The RECHUNK path cannot delete anything in the nightly at `RECHUNK_CAP = 0` (see cross-task check 1),
and the TRANSCRIBE delete is empty for a brand-new episode.

## Important

### I1. While `RECHUNK_CAP = 0`, a zero-record episode is never rewritten; this is new, and the nightly goes quiet about it after the first night

Evidence, from the code at 50847ec:
- `corpus/completeness.py::episode_state` returns `([], None, None, None)` for zero records, so
  `stored_rules_version is None`.
- `corpus/planning.py::decide_action` now checks `stored_rules_version != RULES_VERSION -> RECHUNK`
  *before* `not complete_in_chroma -> EMBED_ONLY`. At base cf5d855 the order was the reverse, so a
  zero-record episode was `EMBED_ONLY`. That is pinned by the new
  `tests/test_completeness.py::test_an_episode_with_a_transcript_and_zero_records_plans_rechunk`.
- `transcribe()` caps it: `to_rechunk, rechunk_left = cap_work(plan.to_rechunk, RECHUNK_CAP)`, and
  `cap_work` returns `([], len(episodes))` for `cap <= 0`. The held count is printed
  (`0 to rechunk (1 left).`) and nothing is appended to `failures`, so the run reports SUCCESS.

Two real states land there:
1. **Already possible before this branch:** a new episode whose transcript was committed
   (`volume.commit()` runs before identification and `embed_and_store`) and whose first Chroma write
   then failed, for example a Fly/Chroma outage or the 7200 s timeout. At base it was
   `EMBED_ONLY` the next night and self-healed. Now it waits for the cap raise and is missing from search
   until then. The night it fails is loud. Every night after that prints only `(1 left)`.
2. **New on this branch:** `TRANSCRIBE` now always passes `replace_identity=True`. On a re-transcribe
   of an episode that already has records, a crash after the delete and before the upsert leaves zero
   records, which is case 1.

This contradicts the safety argument the delete rests on. Spec Part 6 says "It risks one night of missing records,
self-repaired", and §3.5's consequence 1 calls zero-record `RECHUNK` "harmless". The spec assumed
`RECHUNK_CAP = 25` (§3.8). The narrowed invariant 2 now in `docs/corpus-integrity.md` permits the
delete "only while completeness-not-presence guarantees the repair". With the cap at 0 that condition does
not hold for `TRANSCRIBE`'s delete, and `TRANSCRIBE` is not capped.

Severity: not data loss (the transcript is durable, and recovery is automatic once the cap is above 0) and
not a broken nightly. It is a silent regression in self-healing for the deploy-to-cap-raise window.
Tonight's real exposure is small, because a re-transcribe of an existing episode is rare. Case 1, though, is a normal
failure mode.

Fix, owner's choice (any one):
- (a) Cheapest: state it in `docs/operations.md` beside the pre-registration ("while the cap is 0, `N left`
  also counts any episode with a transcript and zero records, for example a new episode whose first write
  failed; these wait for the cap raise"), and run Task 7 soon after the deploy.
- (b) Make it loud while the cap is 0: in `transcribe()`, append a failure when `rechunk_left > 0`
  (the pre-registration expects 0, so a held RECHUNK is already "investigate before the next nightly").
- (c) Not recommended: route zero-record episodes to `EMBED_ONLY`. The two writes are equivalent
  for an empty delete set, but this contradicts spec §3.5's consequence 1 and Review Focus 5.

### I2. `docs/operations.md` lifts the RULES_VERSION constraint from deploy day; two unfixed paths still make a rules bump unsafe

`docs/operations.md`, "Phase 2" section: *"Both constraints that phase 1 carried (do not bump
`RULES_VERSION`; do not re-transcribe an identified episode) are lifted by phase 2, from the day it is
deployed."* The re-transcribe half is true. The `RULES_VERSION` half is not yet, for three reasons:
- At `RECHUNK_CAP = 0` a rules bump moves the whole archive into `RECHUNK` and rewrites none of it. That is harmless,
  but the bump does nothing until Task 7 step 4.
- **Parked P1** (ledger). It is the one realistic way a rules-bump drain loses names: a crash between upsert batches
  (`BATCH = 250`) on an episode over 250 chunks. The head records carry the current rules and identity
  versions, so the next plan is `EMBED_ONLY`. That carry refuses when a cluster lives only in the tail, the
  merge keeps the head's `identity_version`, and `episode_state`'s single arbitrary-record read can then
  return `SKIP` with the tail unnamed. The failure line prints once and the state then persists. A rules bump is
  exactly when 25 deleting writes per show per night run under one 7200 s timeout.
- **`bulk_embed` (manual tool, unchanged on this branch)** re-chunks every episode whose stored indices
  do not cover the new chunk count, then carries and upserts with the merge (`replace_identity` defaults to
  False). After a rules bump that *raises* an episode's chunk count, a new chunk whose label maps to
  `None` keeps the old record's positional `speaker_id`, and `carry_identity` stamps `identity_version`
  over it. That certifies a stale name, which is the defect phase 2 exists to remove, reachable by
  anyone who runs `bulk_embed` to speed up a drain.

Fix (docs only, before merge): reword the sentence so the re-transcribe constraint is lifted on deploy,
and `RULES_VERSION` bumps wait until (i) the cap is raised after the trial and (ii) the P1 follow-up is
fixed or explicitly accepted. Add that `bulk_embed` must not be run on rules-stale episodes. File P1 as
the ledger says, and name `bulk_embed` in the same issue or a sibling one. The code fix for `bulk_embed`
(skip, or route through `rechunk_write`, when the stored `rules_version` is stale) can follow.

## Minor

- **M1. False doc claim:** `docs/operations.md` says RECHUNK "rewrites the episode from the transcript
  already on the volume (no GPU, no download)". It runs inside `process_episodes` (`gpu="T4"`) and
  embeds with BGE on cuda. It needs no whisper and no audio download, and the doc should say that instead. (Spec Part 6 has the
  same phrase. There it was a claim about the recovery path's inputs.)
- **M2. Imprecise doc claim:** `identity-maps/` is described as "holding one `<transcript stem>.json` per
  episode a `RECHUNK` has rewritten". A map is written only when `rechunk_write`'s save condition holds
  (not empty, no conflict, nothing unmapped), and `rechunk_trial.py --apply` also writes one, for a SKIP
  episode.
- **M3. Stale test name:** `docs/speaker-identity-decisions.md` §4 still cites
  `tests/test_write_path.py::test_a_stale_speaker_id_survives_a_re_transcribe`, now
  `test_a_stale_speaker_id_is_cleared_by_a_re_transcribe`. Its heading still reads "Known exposure, not
  fixed" with "STILL OPEN" above the new update note. The plan's Task 6 said §4 is resolved here. A
  "RESOLVED (once deployed)" banner like §3's would match. The spec's line 22 and line 807 keep the old name
  as history, which is fine.
- **M4. Stale docstring:** `transcribe.py::_carry_identity_forward` still says that without it "a
  `RULES_VERSION` bump would empty the corpus of names". A rules bump now goes through `rechunk_write`'s
  own `carry_identity` call. This function serves EMBED_ONLY and `bulk_embed`.
- **M5. The trial overclaims in one comment:** `corpus/trial.py` says `MIN_NAMED_CLUSTERS = 2` exists
  because "One name cannot show that names land by LABEL rather than by position; two can". The trial
  requires SKIP before (rules current) and `stored_count == new_chunk_count`, so the boundaries do not
  move and the label join and the position join give the same answer. The trial proves the production
  delete, map save, read-back and rewrite. The label join is proven by Task 5's mutation-checked
  `test_a_rules_bump_re_carries_every_name_with_no_audio` and `test_the_carry_joins_on_label_not_position`.
  Reword the comment. The check itself is still a reasonable episode filter.
- **M6. `""` as a stored name:** `build_identity_map` treats `speaker_id == ""` as a person. `""` against a
  name is reported as a conflict, and a label whose only value is `""` gives a saved map that
  `identified_from_map` always rejects (fails toward audio; safe). `carry_identity` would also stamp
  `""` onto chunks, which predates this branch. A grep of `*.py` for a `""` speaker_id writer found none, so this is likely
  inert, but `plan_repair_updates` and the retired `has_stored_identity` both state that `""` is not a name.
  The map builder should agree.
- **M7 (= D6).** `repair_identity`'s stored-label set includes non-episode records. Fails safe toward audio.
  The one-line fix is to filter `is_non_episode` there, as `build_identity_map` does.
- **M8 (= D3).** `deleted` counts the ids sent, not the deletions the store confirmed. Accept: the trial reads back.
- **M9.** `repair_identity` loads the enrolment and the embedder before it tries the map. When the
  enrolment load fails, it returns early, so episodes that the map alone could repair also wait a night.
- **M10. A map is never invalidated by a metadata-only name change made at the same `IDENTITY_VERSION`**
  (e.g. `backfill_speaker_id.py` writes `speaker_id` without touching the version). If such a change
  follows a RECHUNK and the episode later needs repair, the repair would apply the older map. Say in the docs
  that any manual name correction must bump `IDENTITY_RULES_VERSION` or delete the episode's map.
- **M11.** "`RECHUNK_CAP` ships at 0" in the `corpus/trial.py` and `rechunk_trial.py` docstrings goes stale
  at Task 7 step 4. Fold that into the cap-raise commit.
- **M12. Predates this branch and is not closed by it:** EMBED_ONLY's carry assumes the stored records were chunked from
  the transcript now on the volume. `TRANSCRIBE` commits the new transcript, then runs identification,
  then deletes. A crash in that window, on an episode that already had records at the same triple, leaves
  old-transcript records beside a new transcript. If they are torn against it, the next `EMBED_ONLY` carries old names by label
  onto renumbered clusters and certifies them. If a rules bump comes later, `rechunk_write` would save that
  carried map stamped with the new sha, because the sha proves map-to-transcript, not records-to-transcript. This
  needs a same-triple re-transcribe plus a crash, so it is rare. Follow-up only.
- **M13. P1 also applies to TRANSCRIBE**, which is uncapped and now deletes. A crash between upsert
  batches on a re-transcribe over 250 chunks gives P1's state, with no saved map to fall back on. For a
  *new* long episode the same state existed at base. P1's follow-up issue should name both paths.

## The seven cross-task checks

1. **End-to-end RECHUNK path at `RECHUNK_CAP = 0`.** Confirmed: nothing is deleted through RECHUNK.
   `cap_work([...], 0)` returns `([], len)`. The worker gate is `to_transcribe or plan.to_embed or to_rechunk`
   (capped list). `process_episodes.remote(..., to_rechunk)` gets `[]`, so its RECHUNK loop does not iterate
   and `rechunk_write` is unreachable from the nightly. The count is still reported:
   `"{t} to transcribe, {e} to re-embed, {len(to_rechunk)} to rechunk ({rechunk_left} left)."`. The failure
   total uses the capped list. R4 (the summary line, worker gate and work count consume `to_rechunk`) is confirmed on all three.
   **TRANSCRIBE, brand-new episode:** the triple arm and the show-scoped guid arm are both empty, so
   `to_delete == []`. `before_delete` is not called (pinned by
   `test_before_delete_is_not_called_when_nothing_is_stored`) and `deleted 0`. **TRANSCRIBE with the
   transcript missing while records exist:** at the *same* triple, the delete removes every episode
   record at that triple plus the same-show guid matches (non-episode excepted), then rewrites from the fresh
   transcription in the same call. Those old records are exactly what the stale-name defect was about.
   **Renamed file** (the JSP renumber shape): the new triple holds nothing, and the guid arm finds the old-number
   records in the same show and deletes them *before* the upsert. At base the prune deleted the same set
   *after* it, so the end state is identical and only the window is new (I1 case 2). Acceptable, given I1.
   The identities on those old records are lost either way, and the fresh run re-identifies from audio.
2. **Save predicate vs `identified_from_map` vs carry.** They agree. The map is saved iff
   `mapping and not refused and not unmapped`, where `unmapped` = incoming cluster labels missing from the map.
   On a completed write, or a crash-recovery rewrite from the same transcript and rules, the stored
   labels equal the incoming labels, so the coverage check passes. All-None maps are saved and give
   `{}` ("nobody matched"), then SKIP (flow test, `nobody-matched` param). Empty maps are never saved,
   so a never-identified episode cannot overwrite a usable map or be certified bare. `UNKNOWN` is excluded on
   both sides. Book records are skipped by the builder, and on the repair side they only cause fallbacks (M7).
   The one divergence is `""` (M6): the map is saved and then always rejected, which is fail-safe. I found no case where
   the code rejects a map it should accept, apart from M6 and the M7 fallback.
3. **Repair path.** The map comes first and audio second. `identified_from_map` checks the format, `identity_version ==
   IDENTITY_VERSION` (the version check), `transcript_sha256 == sha256(text)` (the text is read with the same
   `encoding="utf-8", errors="replace"` as the RECHUNK loop, so the two hashes are comparable), coverage
   of the stored cluster labels, and value types. The output goes through the unchanged `plan_repair_updates`,
   so all three refusals still apply. No path writes names from a *different transcript's* map. The residual is M12:
   the sha binds the map to the transcript but not the records it was built from, and that hazard comes from EMBED_ONLY's carry
   at base, not from the map. No path applies a map under older identity rules.
4. **P1.** It does not block merge: at cap 0 it is unreachable through RECHUNK, and the trial would surface it as
   TRIAL FAILED. It also need not block raising the cap, because with nothing rules-stale the raised cap acts only on
   zero-record episodes (I1), and those have no head records to mislead `episode_state`. **It should block the
   first `RULES_VERSION` bump** (I2), which is when large numbers of deleting writes run. Also name TRANSCRIBE
   in the issue (M13).
5. **Docs vs code.** The printed strings match the code:
   `X to transcribe, Y to re-embed, Z to rechunk (N left).` and `Repaired from saved map Episode N`
   (code: `f"{source} Episode {episode_number}: ..."`). The `IDENTITY NOT CERTIFIED` and
   `has_stored_identity` references outside history are gone. `docs/speaker-identity-decisions.md` and
   operations.md both mark the guard as live only until deploy, which is correct for an undeployed branch.
   The false or stale sentences are I2, M1, M2, M3 and M4. The spec status line is accurate. The local
   `.claude/memory/speaker-identity-next-session.md` still says "the two constraints ... still apply until it
   lands". That is post-merge item M1 in the ledger, already tracked.
6. **Trial PASS vs plan Task 7 step 3.** Aligned. Step 3's five checks each have a `verify_trial` arm:
   N records (enforced as `stored_count == new_chunk_count` before apply, then `len(after) ==
   new_chunk_count`), the same `speaker_id` per label (every record, plus a stray-label check),
   `identity_version` on all, the map present and equal to the pre-registration (map and every payload key,
   sha included), and `plan_episode` SKIP. It is stricter than the plan: SKIP before, `--expect N`, the delete
   count rechecked right before the write, the map read back inside `before_delete`, and the non-episode count unchanged. Not enforced by the tool:
   step 1's backup (the docstring tells the owner to run it), and step 2's pre-registration being the *dry run's* map (the
   apply recomputes its own plan; R9 has the owner diff the two printouts). Both are owner steps by design.
7. **Other callers.** None break. `migration/reid.py` imports only `corpus.feed`, `corpus.identity`,
   `corpus.reid_planning`, `corpus.store` and `corpus.remap`. A grep for `upsert_then_prune`, `carry_identity`,
   `stamp_chunks`, `has_stored_identity` and `process_episodes` outside `corpus/`, tests and
   `transcribe.py` finds only `corpus/trial.py` and `rechunk_trial.py` (new) and prose in `.claude/memory`
   and the docs. `has_stored_identity` was deleted with no remaining caller. `upsert_then_prune`'s new parameters are
   keyword-only with defaults, so existing calls are unchanged. The `identity_version` filter changes `carry_identity`
   for its two remaining callers, EMBED_ONLY and `bulk_embed`: a torn episode whose stored records lack the current
   version now refuses (`IDENTITY NOT CARRIED`, a failure line) instead of certifying. The archive was stamped
   28644/28644, so the first nightly should be unaffected, but any such episode will now show up as a nightly failure.
   Volume listers (`bulk_embed`, `migration/*`, `corpus/transcripts.py`) all filter through
   `parse_transcript_filename` or `*.txt`, so the `identity-maps/` folder is invisible to them.

## Ledger triage: Deferred D1-D7 and PARKED P1

| Item | State at 50847ec | Must fix before merge? |
|---|---|---|
| D1 `IDENTITY_REPAIR_CAP` "Ships at 0" comment | Fixed (comment now cites fad0d0f) | No (done) |
| D2 `_skip_upsert` docstring | Fixed ("so the prune does not run either, which is intended") | No (done) |
| D3 `deleted` counts ids sent | Unchanged | No (M8) |
| D4 module docstring names TRANSCRIBE and RECHUNK as callers | Now true (`embed_and_store(..., replace_identity=True)` on TRANSCRIBE, `rechunk_write`) | No (done) |
| D5 `stamp_chunks` KNOWN EXPOSURE | Replaced with the phase-2 account | No (done) |
| D6 repair label set includes non-episode records | Unchanged, fails safe | No (M7) |
| D7 Task 5 test minors | Unchanged | No |
| P1 mid-upsert crash on an episode over BATCH | Unchanged | No for merge or cap raise; **yes before the first RULES_VERSION bump** (I2). File the issue, naming TRANSCRIBE too (M13) |

## Strengths

- The delete set and the prune share one helper (`_episode_ids_and_non_episode_ids`), and the trial reuses
  it, so three consumers cannot disagree about which records are the episode's. The delete is
  `existing - non_episode`, never `to_prune`, as the spec required. Both book arms and the show-scoped guid arm are
  tested under `replace_identity=True`.
- `before_delete` runs inside the write, ahead of the first batch, and an exception from it stops the delete
  (`test_a_failing_before_delete_stops_the_delete`, `test_a_failing_save_map_deletes_nothing`). Together with the
  tmp-file-plus-`os.replace`-plus-`volume.commit()` saver, that makes "map durable before delete"
  structural rather than conventional.
- `rechunk_write` refuses empty chunks and embedding-count mismatches before reading or deleting anything.
  Behind a delete, both would have opened a hole.
- Decision 7 fixes a live phase-1 defect ("never identified" read as "nobody matched"). The RED was
  confirmed against base before the fix.
- `identified_from_map` is conservative in the right direction: every doubt returns None (audio), and `{}` is kept
  distinct from None. The R6 ruling (fix any Minor that fails toward certifying) was applied.
- The flow tests compose the same calls production makes. The crash-recovery test is parametrised over the
  named and the nobody-matched maps, and the positional-carry mutation was pre-registered and caught.
- The trial tool is a corpus-side, tested decision module with thin glue. It is a dry run by default, takes a carried `--expect`, rechecks the
  delete set at write time, reads back inside the write, and verifies by read-back rather than by the result alone.
- The summary output is deterministic (sorted lists), and the new count follows the existing `(N left)` convention.

## Declined to judge

- **Modal runtime behaviour of `rechunk_trial.py`:** importing `transcribe` inside the `rechunk-trial`
  container. `transcribe.py`'s top level builds a CUDA image with `add_local_file` of repo-relative paths and
  registers a second `App`. The question is whether `_identity_map_saver`'s `volume.commit()` on `transcribe.py`'s
  volume handle commits the volume mounted in the trial container, and whether `Volume.read_file` exists in
  the pinned client. The ledger records that a reviewer read the modal 1.5.5 source for the commit question. I did not
  re-verify that, because no `modal` command was allowed. The import runs before the dry-run branch, so the first dry run
  exercises it at no risk.
- **The production pre-registration** (`0 to rechunk (0 left)` on both shows): unmeasurable without Modal.
  Its reasoning is sound, because the old `0 to re-embed` count included both rules-stale and zero-record episodes.
- **Test bodies** beyond the names, the `test_identify.py` diff and the crash-recovery flow test were not
  read line by line. The mutation evidence in the ledger was not re-run.
- **Whether I1 should be fixed in code or accepted in docs** is the owner's call. The options are listed.

