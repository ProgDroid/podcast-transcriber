# Red team: identity lifecycle phase 2 plan

Reviewed: `docs/superpowers/plans/2026-12-14-identity-lifecycle-phase-2.md`
against `docs/superpowers/specs/2026-09-05-identity-lifecycle-design.md` and
the code at `0949a9f` (main). 2026-12-14.

How this was checked. Every code claim below comes from reading the file at the
cited line. One was run: the inverted write-path test's fixture, against the
real `upsert_then_prune` delete-set computation and the real `FakeCollection`
(objection 3b). Nothing else was executed, so behaviour claims about the Modal
glue are read from the code, not observed.

---

## Objection 1: saved maps never expire and record no identity-rules version, so the next `IDENTITY_RULES_VERSION` bump re-certifies old names without fetching audio

**What the plan builds.** `map_payload` stores `{"format", "show",
"episode_number", "date", "transcript_sha256", "map"}` (plan, Task 3
interfaces). `identified_from_map(payload, transcript_text, stored_labels)`
checks only the format, the transcript hash and the label subset. Task 4
step 4 makes `repair_identity` read the map **first**, for every
`IDENTIFY_ONLY` episode, and skip the download whenever the map passes those
checks. No task ever deletes a map file.

**What breaks.**
1. After phase 2, the first `RULES_VERSION` bump re-chunks every in-feed
   episode. Each one with stored records calls `before_delete`, so the
   volume ends up with one map per episode: the whole archive.
2. The spec makes `IDENTITY_RULES_VERSION` the only way to re-identify. Out
   of scope, line 858: "Re-identification triggered by an enrolment change:
   bumping `IDENTITY_RULES_VERSION` already does it". §3.8 calls that edit
   the one gate on an archive-sized audio spend. Bumping it changes
   `IDENTITY_VERSION` (`corpus/identity.py:42`), so every episode becomes
   `IDENTIFY_ONLY`.
3. `repair_identity` then finds a map for every episode. The transcript is
   unchanged, so its hash matches. The labels are unchanged, so the subset
   test passes. The map is used and no audio is downloaded.
4. `plan_repair_updates` (`corpus/identify.py:449-468`) refuses only when a
   stored name disagrees with the identification it is given. Here that
   identification is the stored names read back, so the two always agree.
   No refusal fires. Every episode gets the new `identity_version` over the
   old names.

The result is that re-identification silently does nothing. The nightly
shows `repaired 25, verified current 25` for about 14 nights, so it looks
like a normal drain. A new enrolled voice, a changed threshold or a fixed
embedder never reaches the corpus.

**The same flaw reaches the conflict case.** When `build_identity_map`
reports a conflict, Task 4 step 1 skips writing a map, but an older map from
an earlier `RECHUNK` of the same transcript is still on disk. The repair
uses it, which bypasses the conflict refusal the spec wanted to send to
audio.

**Fix (either one).**
- Store the identity half of `IDENTITY_VERSION` in the payload, and have
  `identified_from_map` require it to equal the current one.
- Or delete the map, or mark it consumed, once the upsert after the delete
  has succeeded. The map exists to cover the window between the delete and
  the upsert, and no longer than that.

Either fix needs a test: bump the identity version, and the map must be
refused.

---

## Objection 2: an all-`None` map is read as "identification ran and nobody matched", but it is also what a never-identified episode produces, so a rules bump certifies the identity backlog with no names

**The code.** `carry_identity`'s loop (`corpus/identify.py:296-315`) builds
the map from each stored record's `speaker` and `speaker_id`. It never reads
the record's `identity_version`. Every `tests/test_identify.py` fixture
builds stored records with `_stored()` (lines 388-393), which never sets
`identity_version`, so no test can tell the two cases apart.

Take an episode that was **never identified**: an enrolment outage, an
`identify_clusters` exception, or an episode still waiting in the capped
backlog. Its records carry neither key. The map comes out as
`{SPEAKER_00: None, SPEAKER_01: None, ...}`. The subset test passes, nothing
conflicts, and `carry_identity` writes `identity_version` on every chunk
(line 336). The episode reaches `SKIP` with no names, no audio fetched and
nothing in the nightly. That contradicts spec §3.2: "Audio is needed only
for episodes never identified, …".

**Why phase 2 makes this reachable.**
- Phase 1 has the same hole on `EMBED_ONLY`. At scale it was kept closed
  only by operations constraint 1, "do not bump `RULES_VERSION`". Task 6
  step 1 lifts that constraint.
- The rules-first reorder (Task 1) sends any episode that is both
  `IDENTIFY_ONLY` and rules-stale to `RECHUNK`, and `RECHUNK` carries.
- Task 4 step 1 skips writing a map only when it is *empty* or has
  conflicts. An all-`None` map is neither, so it is written to disk, and a
  crash-recovery repair certifies it a second time.

**The plan writes the conflation into its own tests.** Review focus 3 and
`test_an_all_unmatched_map_yields_an_empty_identification` say "Empty means
nobody matched, which is a completed identification". That holds only when
the source records had been identified.

**Fix.**
- Treat stored records that lack `identity_version` as carrying no map:
  every label unmapped, so `RECHUNK` withholds the version and the episode
  goes to `IDENTIFY_ONLY`.
- Record the source records' `identity_version` in the payload, and refuse
  the map when it is absent.
- Pin both with a fixture of never-identified records. This is a change to
  `carry_identity`, so the plan's rule that `tests/test_identify.py` stays
  "unchanged" has to give.

---

## Objection 3: the code that deletes is never checked before it runs in production, and the first time it runs is the bump itself

**(a) Task 4's verification cannot fail on what Task 4 changes.**
- `pyproject.toml:79` sets mypy to `files = ["corpus", "tests"]`, so
  `transcribe.py` is not type-checked.
- `uv run python -c "import transcribe"` runs no function body. Every
  `corpus` import in `transcribe.py` sits inside a Modal function.
- `transcribe.py` has no unit tests (the plan says so).

So none of the load-bearing glue is checked:
- the `before_delete` closure, and the `volume.commit()` inside it that
  makes the map durable;
- the position-based `(episode, True)` pairing that decides which episodes
  delete;
- removing the phase-1 guard;
- the change to `_carry_identity_forward`'s signature. Task 4 step 1
  changes it, but its second caller, `bulk_embed` at `transcribe.py:1100`,
  is not in the plan. That would be a runtime `TypeError` in a hand-run
  tool, and no check in Task 4 step 5 would see it.

The spec's Testing section asks that "the map is on the volume before the
delete" be *asserted*. Task 2 asserts only that a callback runs before
`collection.delete`. What the callback does is untested.

**(b) The one write-path test the spec singles out fails as specified.**
Checked by running it.
- `test_a_stale_speaker_id_survives_a_re_transcribe` writes records with no
  `show` key (`tests/test_write_path.py:385-397`). The comment the plan says
  to keep (lines 399-401) explains exactly that.
- The plan's delete set is computed "exactly as the prune does": a filter on
  `show`, `episode_number` and `date` (`corpus/writing.py:99-101`).
- Against that fixture the filter returns `set()`. Probe:
  `_matched_ids_and_non_episode_ids(c, episode_where("A Show","1","2026-01-01"))`
  gives `set()` while `c.count() == 1`.

So "same scenario, only the assertion moves" fails against a correct
implementation. An implementer who trusts the plan's wording may "fix" the
implementation, for example by adding `new_ids` to the delete set, when the
fixture is what is wrong.

**(c) Production does not exercise the delete either, and the spec's
landing order is dropped without being listed as a decision.**
- Spec Part 5 (lines 595-604) lands each phase "with the caps at `0`" and
  raises them only after a night's counts match.
- The plan ships `RECHUNK_CAP = 25` and pins it with `test_rechunk_cap_is_25`.
  That departure is not among its five Decisions.
- The night it pre-registers is `0 to rechunk`, and a new episode's
  `TRANSCRIBE` delete matches nothing. So after deploy, no night runs a
  delete on stored records, the map write or the commit.

The first run of all of that is the next `RULES_VERSION` bump: 25 episodes
per show, delete first, months from now. Any mistake in the glue costs up to
50 holed episodes on that night. Objection 1 or 2 then decides whether
their names come back right.

**Fix.**
- Move the rechunk worker body into a pure function under `corpus/` that
  takes `write_map` and `commit` as arguments, and test the order
  map → commit → delete → upsert with a fake volume.
- Name the `bulk_embed` caller in Task 4.
- Correct the inverted test's fixture.
- Either ship `RECHUNK_CAP = 0` per Part 5, or list the departure as
  Decision 6 together with a drill: force one episode's `rules_version` to
  `"0"` by hand and watch one real `RECHUNK`.

---

## Fixed check: sentences that set two facts side by side

1. **Task 6 step 1:** "Pre-register the next nightly: `0 to rechunk` on both
   shows. Every stored record has `rules_version="1"` and nothing changed
   `RULES_VERSION`."
   - Inferred third claim: no in-feed episode will plan as `RECHUNK`.
   - **Not established by either fact. Flagged as an unsupported
     implicature.** `RECHUNK` also fires for an in-feed episode that has a
     transcript and **zero** records (spec §3.5, consequence 1), and "every
     stored record" says nothing about episodes with no records.
   - "Every stored record" is also never measured. The planner reads one
     head record per episode (`corpus/completeness.py:413`). By the project
     memory, 516 of 29,321 records sit where no plan reaches.
   - Breakdown: `RECHUNK` = rules-stale episodes with records + zero-record
     episodes with a transcript. Today both cases plan as `EMBED_ONLY`. The
     evidence that actually supports `0` is last night's `0 to re-embed` on
     both shows, which covers both terms. Cite that instead.
   - The conclusion is probably true, which is why this flag does not
     displace an objection.

2. **Review focus 3:** "An episode whose clusters all matched nobody has a
   map of all `None`."
   - True as written. The reader, and Task 3's test, takes the converse: an
     all-`None` map means a completed identification.
   - **Not established.** A never-identified episode also gives all `None`.
     This is objection 2.

3. **Global constraints:** "Non-episode records (… e.g. the 191 book records)
   are never deleted".
   - Inferred: the new delete could reach those 191 records.
   - Not supported. `upload_book.py` writes `show="Geopolitical Alpha"`
     (line 79) and no `episode_guid`, and both delete arms require the
     episode's show. The guard is right to keep, but in production today it
     protects a state no write can reach. The tests seed it on purpose,
     which is fine.

4. **Decision 2:** "`TRANSCRIBE` overwrites the transcript before it writes
   Chroma, so a map saved at delete time would be stamped with the NEW
   transcript's hash and look valid."
   - The first fact is confirmed (`transcribe.py:691-693`). The inferred
     third claim, that the old labels would be wrong for the new transcript,
     goes beyond the evidence.
   - The project memory (`jsp-feed-renumbered`) records that 46 of 46
     re-transcriptions on 2026-11-14/15 reproduced the old transcript byte
     for byte, labels included.
   - This breaks nothing: the hash check is safe in both directions. But
     "invalid by construction" should read "not proven valid".

5. **Task 6 step 3 / the plan's "both shows":** a breakdown. The spec's
   tables say three shows; the nightly now polls two (`transcribe.py:1140-1153`
   dropped The Observing Japan Podcast on 2026-12-14).
   - 3 shows in the corpus = 2 polled + 1 unpolled (Observing Japan, 7
     episodes).
   - After a `RULES_VERSION` bump, `0 to rechunk (0 left)` on both polled
     shows will **not** mean the corpus is rules-current. Observing Japan's
     7 episodes, the excluded cross-posts, and records of aged-off episodes
     keep the old rules indefinitely, and no nightly line reports them.
   - That needs saying in `docs/operations.md`, or the drain will be
     declared finished while it isn't.

---

## Smaller findings, below the three

- **The map does not reach the case that motivated it.** Part 6 adopted the
  map for an episode that ages off its feed inside the window between delete
  and upsert. `repair_identity` only ever sees planned episodes, and those
  come only from the feed. `bulk_embed`, the only path that walks the volume
  rather than the feed, never reads a map. An aged-off episode also loses
  its **chunks**, not just its identity, because recovery under invariant 3
  goes through the planner too. Part 6's "self-repaired" holds only for
  episodes still in the feed. The odds are small (one night's window), but
  the plan should say so rather than claim the door is two-way.
- **The map and the delete cover different records.**
  `_carry_identity_forward` and the plan's `prior` read only the triple arm
  (`transcribe.py:296-298`). The delete covers the triple arm plus the guid
  arm. A record reachable only by guid is deleted without ever being in the
  map. That is narrow for `RECHUNK`: it needs a transcript at the new triple
  and records at an old one.
- **The map-first repair still depends on enrolment.** `repair_identity`
  returns before its loop when enrolment is unavailable
  (`transcribe.py:914-916`), so during an enrolment outage the map path
  cannot run even though it needs no embedder. It also still starts a T4.
- **Maps overwrite each other.** A retry after a crash partway through the
  delete batches (JSP episodes run past `BATCH`=250 chunks) calls
  `before_delete` again with a partial `prior`. That overwrites the complete
  map with a partial one. It fails safe, back to audio, but it loses the
  saved copy.
- **`test_identity_map_path_is_in_a_subfolder_…` cannot fail on its
  `parse_transcript_filename` arm.** The regex requires `.txt$`
  (`corpus/identity.py:46`), so any `.json` name passes. Decision 5 itself
  holds: every volume lister filters on `.txt` or `parse_transcript_filename`.
  Those are `bulk_embed`, `migration/renumber.py`, `reid.py`,
  `reconcile_report.py`, `remap_assignments.py` and `corpus/transcripts.py`.
  `/renumbered/` is already a subfolder on the volume.
- **`migration/reid.py` does not call the write path.** It upserts copies
  directly (`reid.py:188`), so `replace_identity` does not affect it. The
  plan is right to leave it alone. The brief's description of it as "a
  direct caller of the write path" does not match the code.
- **Decision 4 leaves dead code.** Removing the guard leaves
  `has_stored_identity` and its five tests (`tests/test_identify.py:677-723`),
  and `stamp_chunks`' `identity_version=None` branch, with no production
  caller. Delete them or say why they stay.
