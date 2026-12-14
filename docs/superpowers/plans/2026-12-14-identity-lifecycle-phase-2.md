# Identity lifecycle, phase 2 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A rewrite that moves chunk boundaries (a re-transcribe, or a `RULES_VERSION` bump) can no longer leave a stale `speaker_id` on a passage, and the delete that makes that true never loses an episode's names.

**Architecture:** `upsert_then_prune` gains an opt-in delete-before-upsert (`replace_identity`). A new planner action `RECHUNK` routes rules-stale episodes to it; `TRANSCRIBE` always uses it. Before a `RECHUNK` delete, the episode's cluster→person map is written to the transcripts volume, and the identity repair reads that map before it falls back to downloading audio.

**Tech Stack:** Python 3.12 (Modal containers), Modal, chromadb 1.5.9, pytest with the in-repo `FakeCollection` (`tests/conftest.py`).

**Spec:** `docs/superpowers/specs/2026-09-05-identity-lifecycle-design.md` — Part 7's phase-2 list, §3.4, §3.5, §3.6, §3.8, Part 6, and the Testing section's phase-2 items. Phase 1 is built and deployed (v12); `carry_identity`, `plan_repair_updates`, `repair_identity`, `cap_work` and the `bulk_embed` carry already exist and are reused, not rebuilt.

## Global Constraints

- `RECHUNK_CAP` is a constant in `corpus/planning.py`, never an env var (same reason as `IDENTITY_REPAIR_CAP`, see its comment). It **ships at `0`** (spec Part 5's caps-at-0-then-raise) and is raised to `25` only after Task 7's single-episode trial run.
- Caps are per show, per run.
- `replace_identity` is an explicit flag set by the caller. Never derive it from the data (spec §3.4, "Rejected").
- The delete set is `existing - non_episode`, the union of the triple arm and the show-scoped guid arm, **including ids about to be rewritten**. Never `to_prune`.
- Non-episode records (`is_non_episode`, e.g. the 191 book records) are never deleted, by the delete or by the prune.
- `EMBED_ONLY` keeps `replace_identity=False`.
- The map is persisted **before** the first delete, and `volume.commit()` runs before the delete.
- Every new nightly line is deterministic for unchanged data (sorted lists).
- CI runs Python 3.12: no 3.13+ syntax. `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`, `uv run pytest` must all pass before each commit.

## Decisions this plan makes that the spec left open or stated differently

1. **`ShowPlan.to_rechunk` is its own list**, not `RECHUNK` appended to `to_embed` (§3.6). The worker has to know per episode whether to delete, and §3.5 forbids carrying that as a dict key. A separate list carries it by position and gives `RECHUNK_CAP` a list to cap. The worker is still the same function.
2. **The map is persisted on `RECHUNK` only, not on `TRANSCRIBE`.** §3.2: after a re-transcribe the old labels mean something different, so the old map is invalid by construction. Worse, `TRANSCRIBE` overwrites the transcript before it writes Chroma, so a map saved at delete time would be stamped with the NEW transcript's hash and look valid. Not writing it is the only safe option.
3. **The map file carries the sha256 of the transcript it was derived from**, and the repair uses it only when the saved transcript still hashes the same. This is what makes rule 2 above enforceable rather than remembered.
4. **The phase-1 `TRANSCRIBE` guard stops withholding `identity_version`** once the delete runs on that path (Task 4, step 3). Part 7 says the guard is "cheap enough to leave in place". It is not free: with the delete in place it still withholds the version on every re-transcribe of an identified episode, which forces an audio repair for names the delete has already made correct. **Settled by the owner on 2026-12-14: retire it.**
5. **Maps live in `<VOLUME_PATH>/identity-maps/<transcript stem>.json`**, a subfolder, so nothing that lists the volume root (`parse_transcript_filename` callers, `corpus/transcripts.py`'s `*.txt` glob) can mistake one for a transcript.
6. **A map also records the `IDENTITY_VERSION` it was made under, and is used only while that is current.** Without this, the next `IDENTITY_RULES_VERSION` bump would re-stamp old names from the maps with no audio, and re-identification would silently do nothing (red-team objection 1).
7. **A map is built only from records that carry the current `IDENTITY_VERSION`.** A record where identification never ran says nothing about its cluster. Counting it turns "never identified" into "nobody matched", and the carry then certifies the episode with no names. That defect exists in phase 1's `carry_identity` today (`corpus/identify.py`, its stored-records loop never reads `identity_version`), so Task 3 fixes it for both callers (red-team objection 2).
8. **The rechunk write is a `corpus/` function, not glue in `transcribe.py`.** mypy and the tests reach `corpus/` and do not reach `transcribe.py` (`pyproject.toml`'s mypy scope), and this is the code that deletes (red-team objection 3).

Red-team review: `docs/superpowers/reviews/2026-12-14-identity-lifecycle-phase-2-plan-redteam.md`. All three objections were verified against the code and are folded in above and below.

## Review Focus

1. **A book record sharing the triple or the guid** must survive a `replace_identity=True` write, on both arms → Task 2, `test_replace_identity_never_deletes_the_book_at_its_own_triple` and `..._reached_only_via_guid`.
2. **A map left behind by an earlier transcript** must not be applied after a re-transcribe → Task 3, `test_a_map_for_a_different_transcript_is_not_used`.
3. **"Nobody matched" versus "never identified"** look the same as speaker data (no `speaker_id` anywhere). Only the stored `identity_version` tells them apart. A never-identified episode must carry nothing and stay queued for audio. An identified episode whose clusters all matched nobody must keep its version and reach `SKIP` → Task 3, `test_carry_refuses_an_episode_that_was_never_identified` and `test_an_all_unmatched_map_yields_an_empty_identification`, and Task 5's two flow tests.
4. **`UNKNOWN`-label chunks** must not make a valid map look incomplete → Task 3, `test_unknown_labels_are_not_required_in_the_map`.
5. **Delete, then a crash before the upsert**: zero records, then `RECHUNK`, then no carry (nothing stored), then `IDENTIFY_ONLY`, then the repair uses the persisted map, with no audio → Task 2 (zero records leads to `RECHUNK`) and Task 5 (`test_a_crash_after_the_delete_is_recovered_from_the_map_without_audio`).

---

### Task 1: The planner learns `RECHUNK`

**Files:**
- Modify: `corpus/planning.py`, `corpus/showplan.py`
- Test: `tests/test_planning.py`, `tests/test_showplan.py`

**Interfaces:**
- Produces: `Action.RECHUNK = "RECHUNK"`; `RECHUNK_CAP: int = 25` in `corpus/planning.py`; `ShowPlan.to_rechunk: list[dict]`, included in `has_work`.

- [ ] **Step 1: Update the tests that pin the old ordering, and add the new ones.** In `tests/test_planning.py`, these now expect `Action.RECHUNK`: `test_stale_rules_version_forces_re_embed`, `test_absent_rules_version_forces_re_embed`, `test_identity_is_not_repaired_while_the_rules_version_is_stale`. Rename the first two to `..._forces_rechunk`. Add:

```python
def test_rechunk_wins_over_embed_only_when_torn_and_rules_stale():
    assert _decide(complete_in_chroma=False, stored_rules_version="0") is Action.RECHUNK

def test_torn_but_rules_current_is_still_embed_only():
    assert _decide(complete_in_chroma=False) is Action.EMBED_ONLY

def test_exclusion_and_missing_transcript_still_beat_rechunk():
    assert _decide(excluded=True, stored_rules_version="0") is Action.EXCLUDE
    assert _decide(transcript_exists=False, stored_rules_version="0") is Action.TRANSCRIBE

def test_rechunk_cap_ships_at_zero():
    # Part 5: classify and report for a night, delete nothing. Raised to 25 by
    # its own commit after Task 7's trial run.
    assert RECHUNK_CAP == 0
```

In `tests/test_showplan.py`, add `test_rechunk_lands_in_to_rechunk_not_to_embed` and `test_has_work_is_true_for_a_rechunk_only_plan`, following the file's existing fakes.

- [ ] **Step 2: Run and see them fail.** `uv run pytest tests/test_planning.py tests/test_showplan.py -q`. Expected: FAIL (`RECHUNK` not defined).

- [ ] **Step 3: Implement.** Add `RECHUNK` to `Action`. In `decide_action`, move the rules check before the completeness check and return `RECHUNK` from it (order in spec §3.5). Rewrite the docstring paragraph on ordering: rules-first, because an episode that is both torn and rules-stale needs the stronger action. Add `RECHUNK_CAP = 0` beside `IDENTITY_REPAIR_CAP`, with a comment: it is raised to 25 after a single-episode trial, and its justification is blast radius alone (§3.8). Add `to_rechunk` to `ShowPlan`, include it in `has_work`, route `RECHUNK` to it in `plan_show`, and update the class docstring (four lists).

- [ ] **Step 4: Run the whole suite.** `uv run pytest -q`. Expected: all pass. Any other test asserting `EMBED_ONLY` for a rules-stale episode is the same intended change: update it and name it in the commit body.

- [ ] **Step 5: Commit.** `feat(planning): RECHUNK for rules-stale episodes, ordered before EMBED_ONLY`

### Task 2: `upsert_then_prune(replace_identity=...)`

**Files:**
- Modify: `corpus/writing.py`
- Test: `tests/test_write_path.py`, `tests/test_completeness.py`

**Interfaces:**
- Produces:

```python
def upsert_then_prune(collection, chunks, embeddings, *, show, episode_number,
                      date_str, episode_guid, replace_identity: bool = False,
                      before_delete: Callable[[], None] | None = None,
                      _skip_prune: bool = False, _skip_upsert: bool = False) -> dict
```

  The result gains `"deleted": int` (0 when `replace_identity` is false). `before_delete` is called exactly once, before the first delete, and only when `replace_identity` is true and the delete set is non-empty. `_skip_upsert` is test-only, like `_skip_prune`: it simulates a crash after the delete.

- [ ] **Step 1: Write the failing tests** in `tests/test_write_path.py`:
  - Invert `test_a_stale_speaker_id_survives_a_re_transcribe` into `test_a_stale_speaker_id_is_cleared_by_a_re_transcribe`. Same scenario; the second write passes `replace_identity=True`; assert `"speaker_id" not in meta`. **Build both writes' records with `_chunks_for`** (or put `show`, `episode_number` and `date` in their metadata). The delete finds records through `episode_where`, so the original fixture's show-less records give an empty delete set and the test fails for the wrong reason (verified by the red-team against the real code).
  - `test_without_replace_identity_a_backfilled_speaker_id_survives_a_re_embed`: the old assertion, now on `replace_identity=False`. It stops anyone globalising the delete.
  - `test_replace_identity_deletes_ids_about_to_be_rewritten`: seed 3 chunks whose metadata carries `{"stale": "yes"}`, rewrite 3 chunks without that key using `replace_identity=True`, then assert no stored metadata has `"stale"`. Assert on the value, never on a count.
  - `test_replace_identity_never_deletes_the_book_at_its_own_triple` and `test_replace_identity_never_deletes_a_book_reached_only_via_guid`: copy the two existing book tests and add `replace_identity=True`.
  - `test_replace_identity_never_crosses_a_show_boundary_on_the_guid_arm`: copy `test_prune_by_guid_never_crosses_a_show_boundary` and add `replace_identity=True`.
  - `test_before_delete_runs_before_the_first_delete`: wrap `collection.delete` to append `"delete"` to a list; pass `before_delete=lambda: log.append("map")`; assert `log[0] == "map"` and `"delete" in log`. A test that only checks the callback ran would pass with the callback placed after the upsert.
  - `test_before_delete_is_not_called_when_nothing_is_stored`: a new episode, so the delete set is empty and the callback is never invoked.
  - `test_replace_identity_deletes_are_batched_at_the_store_batch_size`: like the prune-batching test.
  - `test_deleted_is_reported`: `result["deleted"] == 3` after rewriting a 3-record episode.
  - `test_a_crash_after_the_delete_leaves_zero_records`: `_skip_upsert=True`, assert the episode holds no records.

  In `tests/test_completeness.py`, add `test_an_episode_with_a_transcript_and_zero_records_plans_rechunk`: an empty `FakeCollection` and a parseable transcript, so `plan_episode(...) is Action.RECHUNK`. That is Part 6's recovery claim, asserted.

- [ ] **Step 2: Run and see them fail.** `uv run pytest tests/test_write_path.py tests/test_completeness.py -q`

- [ ] **Step 3: Implement.** When `replace_identity` is true: compute `existing` and `non_episode` exactly as the prune does today (factor that block into a local helper so it isn't written twice). The delete set is `sorted(existing - non_episode)`. If it is non-empty, call `before_delete()` if given, then delete in `BATCH`-sized batches. Then upsert unless `_skip_upsert`, then prune as today. Rewrite the module docstring's "UPSERT FIRST" paragraph: upsert-then-prune stays the default; `replace_identity` is the one permitted delete-first, for the reason and under the condition in spec Part 6, and it names its two callers (`TRANSCRIBE`, `RECHUNK`).

- [ ] **Step 4: Run the whole suite.** `uv run pytest -q`. Expected: all pass.

- [ ] **Step 5: Commit.** `feat(writing): replace_identity deletes before the upsert, with a hook ahead of the delete`

### Task 3: The persisted identity map (pure)

**Files:**
- Create: `corpus/identity_map.py`
- Modify: `corpus/identify.py` (`carry_identity` uses the extracted builder; behaviour unchanged)
- Test: `tests/test_identity_map.py`; the existing `tests/test_identify.py` must stay green untouched.

**Interfaces:**
- Produces:

```python
MAP_DIR = "identity-maps"

def build_identity_map(stored: list[dict], *, identity_version: str
                       ) -> tuple[dict[str, str | None], list[str]]
    # (label -> person-or-None, sorted conflicting labels), over SPEAKER_* labels of
    # episode records WHOSE identity_version == the one passed (decision 7);
    # otherwise carry_identity's current rules: non-episode skipped, present beats absent

def map_payload(mapping: dict[str, str | None], transcript_text: str, *,
                identity_version: str, show: str, episode_number: str, date_str: str) -> dict
    # {"format": 1, "identity_version", "show", "episode_number", "date",
    #  "transcript_sha256", "map": mapping}

def identity_map_path(volume_path: str, show: str, episode_number: str, date_str: str) -> str
    # f"{volume_path}/{MAP_DIR}/{transcript_filename(...) without .txt}.json"

def identified_from_map(payload: dict | None, transcript_text: str,
                        stored_labels: set[str], *, identity_version: str
                        ) -> dict[str, str] | None
    # the {label: person} to hand plan_repair_updates, or None meaning "fall back to
    # audio". None also when payload["identity_version"] != identity_version (decision 6)
```

`carry_identity` gains the same keyword-only `identity_version` it already receives and passes it to `build_identity_map`, so both callers of the map apply decision 7.

- [ ] **Step 1: Write the failing tests** in `tests/test_identity_map.py`:
  - `test_build_identity_map_matches_carry_identitys_rules`: present beats absent, `UNKNOWN` excluded, a book record excluded, and a conflicting label reported in the second element. Every fixture record carries `identity_version=IDENTITY_VERSION`.
  - `test_build_identity_map_ignores_records_identification_never_ran_on`: records without `identity_version`, or with an older one, contribute no label at all, so the map is `{}`.
  - In `tests/test_identify.py`, add `test_carry_refuses_an_episode_that_was_never_identified`: stored records with no `identity_version` and no `speaker_id`. `carry_identity` returns every incoming label as unmapped, and no chunk gets `identity_version`. **Run it before Step 3: it must FAIL against today's code.** That failure confirms the live phase-1 defect. Then update any existing `test_identify.py` fixtures that relied on unversioned stored records, and name each one in the commit body.
  - `test_a_map_from_older_identity_rules_is_not_used`: the payload's `identity_version` is `"0@1"`, so `None`.
  - `test_payload_round_trips_through_json`: `json.loads(json.dumps(p)) == p`.
  - `test_identity_map_path_is_in_a_subfolder_not_beside_transcripts`: the path contains `/identity-maps/`, ends `.json`, and `parse_transcript_filename(os.path.basename(path))` returns a falsy value.
  - `test_a_map_for_the_same_transcript_is_used`: `{"SPEAKER_00": "Jacob Shapiro", "SPEAKER_01": None}` gives `{"SPEAKER_00": "Jacob Shapiro"}`.
  - `test_a_map_for_a_different_transcript_is_not_used`: the sha differs, so `None`.
  - `test_a_missing_or_malformed_map_is_not_used`: `None`, `{}`, a wrong `format`, and a non-dict `map` all give `None`.
  - `test_a_stored_label_absent_from_the_map_is_not_used`: the subset rule, one level down. `stored_labels={"SPEAKER_00","SPEAKER_02"}` against a map without `SPEAKER_02` gives `None`.
  - `test_unknown_labels_are_not_required_in_the_map`: `stored_labels={"SPEAKER_00","UNKNOWN"}` with a map holding only `SPEAKER_00` is used.
  - `test_an_all_unmatched_map_yields_an_empty_identification`: every value `None` gives `{}` (not `None`). Empty means nobody matched, which is a completed identification.

- [ ] **Step 2: Run and see them fail.** `uv run pytest tests/test_identity_map.py -q`

- [ ] **Step 3: Implement** `corpus/identity_map.py` (no Modal imports, like the rest of `corpus/`), and make `carry_identity` call `build_identity_map` instead of its own loop. Import `is_non_episode` and `_is_cluster` from where they live now, or move `_is_cluster` into `identity_map.py` and import it back into `identify.py`; pick one home and leave no copy.

- [ ] **Step 4: Run the whole suite.** `uv run pytest -q`. Expected: all pass, with `tests/test_identify.py` unchanged.

- [ ] **Step 5: Commit.** `fix(identity): carry only from identified records; persistable map, used only for its own transcript and rules`

### Task 4: The rechunk write in `corpus/`, then wired into the Modal app

**Files:**
- Create: `corpus/rechunk.py`
- Modify: `transcribe.py`
- Test: `tests/test_rechunk.py`

**Interfaces:**
- Consumes: Task 1 (`Action.RECHUNK`, `RECHUNK_CAP`, `ShowPlan.to_rechunk`), Task 2 (`replace_identity`, `before_delete`, `"deleted"`), Task 3 (all four functions).
- Produces:

```python
# corpus/rechunk.py
def rechunk_write(collection, chunks: list[dict], embeddings: list[list[float]],
                  transcript_text: str, *, show: str, episode_number: str,
                  date_str: str, episode_guid: str | None,
                  save_map: Callable[[dict], None]) -> dict
    # reads prior (paged, episode_where), carry_identity(prior, chunks), then
    # upsert_then_prune(replace_identity=True, before_delete=...) where
    # before_delete calls save_map(map_payload(...)) unless the map has conflicts
    # or is empty. Returns the write result plus "stamped", "refused", "unmapped"
    # and "map_saved": bool.
```

  In `transcribe.py`: `process_episodes(show_name, to_embed, to_transcribe, to_rechunk)` and `embed_and_store(..., replace_identity: bool = False)`.

mypy and the tests reach `corpus/` and do not reach `transcribe.py`. Everything that decides what to delete or save lives in `rechunk_write`, and the Modal side only supplies `save_map` (write the JSON, then `volume.commit()`).

- [ ] **Step 1: Test and implement `rechunk_write`** in `tests/test_rechunk.py`:
  - `test_rechunk_write_saves_the_map_before_deleting`: log the order of `save_map` and `collection.delete`.
  - `test_rechunk_write_does_not_save_a_conflicting_map`.
  - `test_rechunk_write_does_not_save_an_empty_map`: never-identified stored records.
  - `test_rechunk_write_carries_names_onto_moved_boundaries`.

  Run `uv run pytest tests/test_rechunk.py -q`: FAIL. Implement, then PASS.

- [ ] **Step 1b: The Modal loop.** `process_episodes` gains `to_rechunk: list[dict]`. `to_embed` keeps today's path. Each `to_rechunk` episode builds its chunks, embeds them, and calls `rechunk_write` with a `save_map` that writes `identity_map_path(VOLUME_PATH, ...)` (create the folder) and runs `volume.commit()`. Report `refused` and `unmapped` with today's `IDENTITY CONFLICT` and `IDENTITY NOT CARRIED` lines (factor those two prints out of `_carry_identity_forward` so they exist once). Failure text gets the tag `[rechunk]`. `embed_and_store` gains `replace_identity` (for `TRANSCRIBE`) and prints `deleted` beside `pruned`. **`bulk_embed` also calls `_carry_identity_forward` (`transcribe.py:1100`); keep that call working.**

- [ ] **Step 2: `transcribe()`.** `to_rechunk, rechunk_left = cap_work(plan.to_rechunk, RECHUNK_CAP)`. The summary line becomes `"{t} to transcribe, {e} to re-embed, {r} to rechunk ({left} left)."`. Pass `to_rechunk` to `process_episodes`, include it in the condition that starts the worker, and include it in the final work count.

- [ ] **Step 3: `TRANSCRIBE`.** Pass `replace_identity=True` to its `embed_and_store` call. Per decision 4, stop withholding: always pass `identity_version=IDENTITY_VERSION` to `stamp_chunks`. Remove the `has_stored_identity` read, the `IDENTITY NOT CERTIFIED` branch, its failure text and the now-unused import. Replace the PHASE-1 GUARD comment with one line saying the delete clears what the guard used to protect against. If `has_stored_identity` then has no caller left, delete it and its tests too.

- [ ] **Step 4: `repair_identity` reads the map first.** Per episode, after reading the transcript and before `_download_audio`:
  - read `stored` (move the existing read up);
  - load the map file if it exists (`None` otherwise);
  - call `identified_from_map(payload, text, {m.get("speaker") for m in stored["metadatas"]} - {None}, identity_version=IDENTITY_VERSION)`.

  When that returns a dict, skip the download and `identify_clusters` and print `Repaired from saved map Episode N` instead of the audio line. Everything from `plan_repair_updates` on is unchanged, refusals included.

- [ ] **Step 5: Verify.** `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -q`, then `uv run mypy transcribe.py --ignore-missing-imports`. Record its error count before this task's edits (`git stash`, run it, `git stash pop`) and after. Expected: no new errors. Then `uv run python -c "import transcribe"` prints nothing. The import only proves the module loads, so a reviewer reads this task's diff line by line.

- [ ] **Step 6: Commit.** `feat(nightly): RECHUNK writes with replace_identity, TRANSCRIBE clears stale names, repair prefers the saved map`

### Task 5: End-to-end flows on the fake collection

**Files:**
- Create: `tests/test_identity_phase2_flow.py`

**Interfaces:**
- Consumes: `build_chunks_from_text`, `carry_identity`, `upsert_then_prune`, `plan_episode`, `plan_repair_updates`, and Task 3's functions. These tests compose the same calls `transcribe.py` makes, so the acceptance criteria are asserted rather than narrated.

- [ ] **Step 1: Write the tests.**
  - `test_a_rules_bump_re_carries_every_name_with_no_audio` (acceptance 4): store an identified episode built at one chunk size. Rebuild its chunks so boundaries move (the fixture's chunk count must differ from the stored one, or a positional bug passes). Carry from the stored records, then `upsert_then_prune(replace_identity=True)`. Assert every stored record's `speaker_id` equals the name for its `speaker` label, every record has `identity_version`, and `plan_episode` returns `SKIP`.
  - `test_a_re_transcribe_leaves_no_stale_speaker_id` (acceptance 5): stored `SPEAKER_01` is named. The new chunks are `SPEAKER_02`, which matched nobody. Write with `replace_identity=True` and `stamp_chunks(..., identified={})`. No record has a `speaker_id`; every record has `identity_version`.
  - `test_a_never_identified_episode_is_not_certified_by_a_rechunk`: stored records with no `identity_version`. `rechunk_write` leaves every record without `identity_version`, and `plan_episode` returns `IDENTIFY_ONLY`.
  - `test_a_crash_after_the_delete_is_recovered_from_the_map_without_audio`: persist the map payload, delete with `_skip_upsert=True` (zero records), then `plan_episode` gives `RECHUNK`. Rewrite the chunks: the carry finds nothing stored, so the subset rule withholds the version, and `plan_episode` gives `IDENTIFY_ONLY`. Then `identified_from_map(payload, text, labels)` feeds `plan_repair_updates`, apply its updates, and `plan_episode` gives `SKIP` with the names back.
  - `test_an_all_unmatched_episode_repairs_from_its_map_and_reaches_skip`: the same chain with an all-`None` map, ending at `SKIP` with no `speaker_id` anywhere.

- [ ] **Step 2: Run.** `uv run pytest tests/test_identity_phase2_flow.py -q`. Expected: PASS. Then mutation-check the first test: make `carry_identity` join on position, `uv run pytest tests/test_identity_phase2_flow.py::test_a_rules_bump_re_carries_every_name_with_no_audio`, expect FAIL, and restore it from a copy taken just before the mutation (never `git checkout`).

- [ ] **Step 3: Commit.** `test: phase-2 acceptance flows on the fake collection`

### Task 6: Docs, deploy, verify

**Files:**
- Modify: `docs/corpus-integrity.md` (invariant 2 narrowed: the sentence in spec Part 6, verbatim), `corpus/identify.py` (`stamp_chunks` docstring: drop its KNOWN EXPOSURE block), `docs/speaker-identity-decisions.md` (§3 and §4 resolved here), `docs/speaker-identification.md`, `docs/operations.md`, and the spec's status line.

- [ ] **Step 1: `docs/operations.md`.**
  - Replace "⚠️ Two constraints that apply until phase 2 lands" with a dated note that both are lifted.
  - Document `RECHUNK`, the `to rechunk (N left)` count, `RECHUNK_CAP`, the `identity-maps/` folder and `Repaired from saved map`.
  - Pre-register the next nightly: `0 to rechunk` on both shows. Every stored record has `rules_version="1"` and nothing changed `RULES_VERSION`.

- [ ] **Step 2: Commit the docs.** `docs: phase 2 landed; invariant 2 narrowed under its condition`

- [ ] **Step 3: Deploy, run and read** (each needs the owner's yes):
  - deploy with `uv run modal deploy transcribe.py`;
  - start `scheduled_job` by hand (the `NEXT.md` one-liner);
  - read the same-day logs.

  Expected: both shows print `0 to rechunk (0 left)` and `identity backlog 0`, the call graph shows SUCCESS, and no `Traceback`. Anything else stops the rollout and gets investigated before the next nightly.

### Task 7: A one-episode trial run of the real delete, then raise the cap

The cap ships at 0 and nothing is rules-stale today, so without this task the first real delete-before-write would happen on the next `RULES_VERSION` bump, up to 25 episodes per show at once. This task runs it once, on purpose, on one episode, with a fresh backup behind it.

**Files:**
- Create: `rechunk_trial.py` (a Modal entrypoint like `stamp_identity_version.py`: dry run by default, `--apply` to write)
- Modify: `corpus/planning.py` (`RECHUNK_CAP = 25`), `tests/test_planning.py`, `docs/operations.md`

- [ ] **Step 1: Back up.** `uv run modal run backup.py`. Expected: a new verified export.
- [ ] **Step 2: Pick the episode.** Pick one identified episode with at least two named clusters. Dry-run `rechunk_trial.py` against it and pre-register its outputs: the stored count N, the per-label `speaker_id`s, and the map that `rechunk_write` will save.
- [ ] **Step 3: Apply, with the owner's yes.** Run `rechunk_trial.py --apply`. Read the episode back: N records, the same `speaker_id` per label, `identity_version` on all of them, the map file present on the volume and matching what was pre-registered, and `plan_episode` returning `SKIP`.
- [ ] **Step 4: Raise the cap.** Set `RECHUNK_CAP = 25`, change `test_rechunk_cap_ships_at_zero` to `test_rechunk_cap_is_25`, record the trial's numbers in `docs/operations.md`, then commit and deploy (each step needing the owner's yes).
