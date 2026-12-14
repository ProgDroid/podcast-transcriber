# SDD ledger — plan: docs/superpowers/plans/2026-12-14-identity-lifecycle-phase-2.md

Worktree `G:/audio-transcription/via-modal-phase2`, branch `identity-phase-2`, from main cf5d855.
Spec: docs/superpowers/specs/2026-09-05-identity-lifecycle-design.md (reachable).
Baseline: 443 tests collected, suite green, ~89 s. Tracking issue: viamodal-vap.
Owner choices (2026-12-14): subagent-driven; retire the phase-1 TRANSCRIBE guard (plan decision 4).

## Pre-flight scan

| Pair / task | Produces -> consumes | Finding |
|---|---|---|
| T1 -> T4 | `Action.RECHUNK`, `RECHUNK_CAP`, `ShowPlan.to_rechunk` -> transcribe() | consistent |
| T1 -> T6 | cap 0 -> expected nightly `0 to rechunk (0 left)` | consistent: cap_work(cap=0) returns ([], len) and the population is 0 |
| T1 -> T7 | `test_rechunk_cap_ships_at_zero` -> renamed `..._is_25` | consistent |
| T2 -> T4 | upsert_then_prune(replace_identity, before_delete, _skip_upsert, "deleted") -> rechunk_write, embed_and_store | consistent |
| T2 -> T5 | `_skip_upsert` -> crash-recovery flow test | consistent |
| T3 -> T4 | build_identity_map / map_payload / identity_map_path / identified_from_map, all with kw `identity_version` -> rechunk_write, repair_identity | consistent |
| T3 -> T5 | same -> flow tests | consistent |
| T4 -> T5 | rechunk_write -> `test_a_never_identified_episode_is_not_certified_by_a_rechunk` | consistent (T4 precedes T5) |
| T4 -> T7 | rechunk_write -> rechunk_trial.py | consistent |
| T1 self | tests vs code | consistent; existing rules-stale tests rename to RECHUNK, intended |
| T2 self | inverted test needs `_chunks_for` metadata (show/ep/date) | consistent after the red-team fix |
| T3 self | decision 7 changes carry_identity behaviour; existing test_identify fixtures with unversioned records may break | the plan says to update and name them; ruling R2 below |
| T4 self | Step 1b says to keep bulk_embed's `_carry_identity_forward` call working | consistent |
| T5 self | interfaces list omits rechunk_write though one test uses it | documentation gap only; ruling R3 |
| T6 self | Step 3 deploys and runs production | stop point; ruling R1 |
| T7 self | runs a production write and raises the cap after the trial | stop point; ruling R1 |

## Rulings

- R1: Tasks 1-5 and Task 6 steps 1-2 (docs) run without pausing. Task 6 step 3 (deploy + manual run) and Task 7's backup, trial and cap raise all act on production, so they wait for the owner after the final review and the merge. Task 7's `rechunk_trial.py` script is written in-branch (dry run by default) as Task 7a, so the owner gets a ready tool. — The skill's stop list covers side effects outside the worktree, and the plan marks each as needing the owner's yes. — Cost if wrong: one extra round trip with the owner.
- R2: Task 3's implementer updates any `tests/test_identify.py` fixture whose stored records lack `identity_version` and relied on the old (buggy) carry, adding `identity_version=IDENTITY_VERSION` to keep each test's intent, and names each changed test in the commit body. A test whose intent WAS the unversioned case gets inverted, not patched. — Decision 7 changes behaviour on purpose. — Cost if wrong: a reviewer re-flags the changed tests.
- R3: Task 5's dispatch names `rechunk_write` (from Task 4) as a consumed interface. — The brief omits it. — Cost if wrong: none.

## Tasks

Task 1: dispatched (base cf5d855, model sonnet)
Deferred minor D1: corpus/planning.py IDENTITY_REPAIR_CAP comment still says "Ships at 0" (stale since fad0d0f raised it to 25) -> fix in Task 6 docs.
Task 1: complete (commits cf5d855..b6a94b9, review clean: Approved; 443 -> 450 tests)
- R4: Task-1 review Important "transcribe.py never reads plan.to_rechunk": no fix in Task 1. Ruling: staged by design, Task 4 wires it, and R1 already keeps the branch undeployed until after the final review. Final review must confirm Task 4 consumes to_rechunk in the summary line, the worker gate and the work count. Cost if wrong: rechunk-planned episodes silently idle if deployed early.
Task 2: dispatched (base b6a94b9, model opus)
- R5 (refines R2, before Task 3): every carry_identity test in tests/test_identify.py builds stored records through the `_stored(speaker, person=None, **extra)` helper (line ~388), which sets no identity_version. Decision 7 would make all of them fail for the wrong reason. Ruling: give `_stored` a default `identity_version` equal to the version the test passes ("1@1"), overridable, with `identity_version=None` meaning omit the key. Use it in the new never-identified test, so the existing tests keep their intent with one edit. Cost if wrong: a reviewer prefers explicit per-test values; cosmetic.
Task 2: implementer DONE 59a78be (450 -> 464; 6 mutations matched pre-registration); review dispatched (opus)
Task 2: complete (commits b6a94b9..59a78be, review clean: Approved, 0 Critical / 0 Important; 464 tests)
- Deferred minors D2: writing.py `_skip_upsert` docstring should say nothing after the delete runs (the skipped prune is intended); D3: `deleted` counts ids sent, not store-confirmed; D4: module docstring names TRANSCRIBE and RECHUNK as callers before Task 4 wires them (final review: confirm true).
Task 3: dispatched (base 59a78be, model sonnet)
Task 3: implementer DONE 752557d (464 -> 478; RED confirmed live defect; mutation 2/2 as predicted); review dispatched (sonnet)
Task 3 review: Approved, 0 Critical / 0 Important. Fix round 1 (Minor 1, fails unsafe: a corrupt map value read as "nobody matched"; plus Minor 2, missing-key payload tests) sent to the same implementer. Ruling R6: fix a Minor when it fails toward certifying a gap; the spec's direction is "fail safe, toward audio". Cost: one small round.
Task 3: complete (commits 59a78be..ae756ca, review clean after fix round 1; 480 tests)
Task 4: dispatched (base ae756ca, model opus; mypy transcribe.py baseline 0 errors)
Task 4: implementer DONE_WITH_CONCERNS 99beddd (480 -> 484; M1 3/3, M2 6/6 as registered; mypy transcribe 0 -> 0); review dispatched (opus)
Task 4 review: Approved, 0 Critical / 0 Important. Fix round 1 sent: do not save a map when the carry left labels unmapped (it can only overwrite a usable map); no duplicate map build.
- R7 (guid arm, implementer concern 1): keep the triple-arm map. A guid-arm record at another triple came from a different transcript (diarisation), so merging it into the map would mis-attach names under the current transcript's sha, which is decision 2's hazard. The renumber migration copies records before renaming the transcript. Cost if wrong: a named guid-only record lost on RECHUNK, which pre-phase-2 prunes already did.
- PARKED P1 (reviewer, outside the diff): a RECHUNK that crashes mid-upsert on an episode over BATCH leaves head records at the current rules/identity versions, so the episode re-plans as EMBED_ONLY. If the missing tail holds a cluster the head lacks, the carry refuses while the merge keeps the head's identity_version, and episode_state's single-record read can report SKIP with an unnamed tail. The saved pre-delete map covers that cluster, so the fix shape is: EMBED_ONLY's carry falls back to a valid saved map when labels are unmapped. Not fixed in-branch: it needs a rules bump plus a mid-write crash on a large episode, and RECHUNK_CAP is 0. To be filed as a follow-up issue at the end, and named to the final review.
- Deferred D5: stamp_chunks KNOWN EXPOSURE docstring (identify.py ~176-183) -> Task 6. D6: the stored-label set in repair includes non-episode records (fails safe toward audio).
Task 4: complete (commits ae756ca..e6dbc28, review clean after fix round 1; 486 tests)
Task 5: dispatched (base e6dbc28, model sonnet)
Task 5: implementer DONE a79c4d5 (486 -> 492; positional-carry mutation 2/2 as registered); review dispatched (sonnet)
Task 5: complete (commits e6dbc28..a79c4d5, review clean: Approved; 492 tests)
- Deferred D7 (Task 5 minors): rules-bump loop's SPEAKER_02 check passes with an absent key or None (assert key absent); no all-None map through rechunk_write in the rules-bump flow (crash path covers it); loose path check in the crash test.
Task 6: dispatched, steps 1-2 only per R1, plus D1, D2, D5 (base a79c4d5, model sonnet)
Task 6: implementer DONE e741571 (docs + comment-only code; 492 tests); review dispatched (sonnet)
Task 6 review: Needs fixes (2 Important: RECHUNK described as complete-only; landing-order steps 1 and 4 stale on the cap). Fix round 1 sent with minors 3 and 4.
- R8: reviewer minor "both shows, there are three" REJECTED: Observing Japan was dropped in fe54073 (v12), which is on this branch. Reviewer minor "backlog 0 contradicts ep 403" REJECTED: ep 403 was repaired by the 2026-12-14 manual run of v12, backlog 0. docs/speaker-identification.md left as is: a superseded proposal whose banner points to the current docs. Cost if wrong: one stale doc.
- Post-merge item M1: update .claude/memory/speaker-identity-next-session.md (lines ~35 and ~149 still say "Two constraints hold until phase 2 lands") via the local memory dir, after the merge and deploy.
Task 6: fix round 1 DONE dbf0cd6; scoped re-review dispatched
Task 7a: dispatched (write rechunk_trial.py only, dry run by default; no modal run; base dbf0cd6, model opus)
Task 6 (steps 1-2): complete (commits a79c4d5..dbf0cd6, review clean after fix round 1; 492 tests). Steps 3 deploy and run wait for the owner (R1).
Task 7a: implementer DONE_WITH_CONCERNS 7169e8c (492 -> 524; 7 mutations caught); review dispatched (opus)
Task 7a review: Needs fixes (I1: refuse unless SKIP before and N == new count; I2: verify the write's own deleted/written/map_saved and recheck the delete count right before the write). Fix round 1 sent with M1 (read the map back inside before_delete) and M2 (no speaker_id on labels outside names_before). M3/M4 skipped (R9: owner diffs the dry-run reprint; a T4 on the dry run costs pennies).
- Volume-commit concern resolved by the reviewer reading modal 1.5.5 source: the same named volume, and commit is keyed by volume id. Background commits mean the read-back proves presence, not which commit wrote it.
Task 7a: complete (commits dbf0cd6..50847ec, review clean after fix round 1; 539 tests)
Controller gate at 50847ec: ruff, format, mypy (corpus+tests; transcribe.py + rechunk_trial.py) and pytest REAL_EXIT=0, 539 collected; no force-added ignored files.
Final whole-branch review dispatched (opus, cf5d855..50847ec, 11 commits).
Final review: With fixes, 0 Critical / 2 Important / 13 Minor (final-review.md).
- Ruling R10 (I1): option (b) plus (a). While rechunk_left > 0 the nightly appends a failure note naming the held episodes, and operations.md says so. Not (c): it contradicts spec §3.5 and Review Focus 5. Cost if wrong: a failing nightly until the cap is raised, which is the intended signal.
- Ruling R11 (I2): docs-only fix. Only the re-transcribe constraint lifts at deploy. A RULES_VERSION bump waits for the cap raise and a decision on P1, and bulk_embed must not run on rules-stale episodes.
- Fix wave: I1, I2, M1-M5, M6 ("" is not a name in build_identity_map), M7 (filter non-episode records from the repair's stored labels), M10 (docs: a manual name correction bumps IDENTITY_RULES_VERSION or deletes the map). Deferred: M8 (accepted), M9 (repair loads enrolment before trying the map), M11 (fold into the cap-raise commit). M12 and M13 go into the P1 follow-up issue.
P1 filed as viamodal-e5z (with M12 and M13), blocking the first RULES_VERSION bump.
Final fix wave dispatched (opus, base 50847ec).
Final fix wave: DONE 6aba737 + 28c0981 (539 -> 548). Deferred to the cap-raise commit (with M11): the held-rechunk failure line says "wait for RECHUNK_CAP to be raised" and fires on any held episode, including a drain over 25 after the raise; and the final message reads "1 of 0 episodes failed" when a held RECHUNK is the only failure. Ruling R12: accept for now, revisit both at the cap raise. Cost: one confusing failure email if a zero-record episode appears before then.
