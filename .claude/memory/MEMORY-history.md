# Memory History - audio-transcription-via-modal (shipped milestones)

Archived from `MEMORY.md` to keep the always-loaded index lean. These are "work shipped"
markers. **Not auto-loaded each session.** Read on demand when you need context on past
work; the full detail lives in each linked topic file and in git history.

## Fixed incidents (closed)

- [JSP feed renumbered (2026-11-16)](jsp-feed-renumbered.md) — +72 itunes:episode shift ~2026-11-12 caused nightly 2h timeouts; corpus not duplicated (guid prune); guard (v10), GUID rename migration and assignments remap shipped 2026-11-15; re-transcription proved byte-deterministic; Nov 16 nightly confirmed clean
- [Ingest assigns speaker_id (2026-09-04)](new-episodes-lack-speaker-id.md) — gap CLOSED 2026-09-04 (1f9bb83, deployed); backfill before that date, ingest after; a $eq filter over a partly-absent key narrows silently
