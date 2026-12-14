---
name: what-is-actually-deployed
description: "Three ways this project's tooling reports something adjacent to what is live, and the probe that actually answers it"
metadata: 
  node_type: memory
  type: project
  originSessionId: 51c8f7e3-2a7b-4afb-b12e-b856aad7cc42
  modified: 2026-11-15T14:05:52.100Z
---

**Nothing in the obvious place tells you what code is currently serving.**
Three measured instances, all 2026-09-07, all the same shape: a command
succeeded, printed something plausible, and answered a question next to the
one asked.

1. **`modal app list`'s "Created at" is the app's CREATION date, never its
   last deploy.** It showed `podcast-transcriber` as 2026-09-01 while
   `modal app history podcast-transcriber` showed the live version was **v6,
   deployed 2026-09-04** — a three-day error, made while deciding whether an
   ungated phase-1 build was already live. **`modal app history <app>` is the
   only answer**: it prints Version / Time deployed / Deployed by.

2. **An MCP client caches the tool schema per connection.** After deploying a
   tool-signature change to `mcp_server.py`, the running session still
   advertises the OLD schema — the new `speaker` argument was absent until
   `/mcp` reconnected, even though the server already served it. A deployed
   parameter is not a callable one.

3. **A 401 on the endpoint proves less than it looks.** An unauthenticated GET
   returning 401 proves the endpoint registered and Modal's edge gate works —
   a 404 would have meant it never registered. It says NOTHING about
   `MCP_ALLOWED_HOST`, because the 421 host check runs **inside** the
   container, past the edge, and the probe never reached one. Only a real
   authenticated call exercises it.

4. **`modal app logs` keeps about one day (measured 2026-11-15, CLI 1.5.5).**
   On Nov 15, windows on Nov 8–14 came back empty while a no-search Nov 15
   window returned lines, so an empty window older than a day is UNKNOWN,
   never "it didn't log". A failure email cannot be investigated from logs
   the next day: check a nightly's logs (`--since/--until/--search`) the same
   day, and fall back to volume and Chroma state for anything older.

5. **A function call's STATE outlives its logs and is the real verdict (measured 2026-11-16).** Logs show only bytes (`All done.` printed does not prove the call returned). Get fc ids from `modal app logs <app> --show-function-call-id`, then `modal.FunctionCall.from_id(fc).get_call_graph()` walks up to the root (e.g. scheduled_job) with each node's `InputStatus` (installed SDK `modal.types`: PENDING 0, SUCCESS 1, FAILURE 2, TERMINATED 3, TIMEOUT 4, INIT_FAILURE 5); `.get(timeout=0)` on the root returns its result. Child `.get()` gave NotFoundError while the graph still worked. Use this before believing a failure email names today's run. **The graph lags `.get()` (measured twice 2026-12-14):** read right after the root's `.get()` returned, the root and a child still showed PENDING; re-read seconds later, all SUCCESS. Re-read before calling anything stuck. **`modal app logs <app>` fetches only the last 100 entries**, so one show's block scrolls off; pass `--function-call <fc>` (child ids from the graph) and `--tail 5000` to get each `transcribe` call's whole block.

6. **Modal ids are ULIDs: the first 10 chars encode their CREATION time (measured 2026-11-16).** Decode `fc-`/`ta-`/`in-` ids (Crockford base32, ms since epoch) to get when a call or container was born; logs only show when it first PRINTED. This separated "T4 never allocated for 6 min 13 s" from "our startup hung" in the 2026-11-16 search_podcasts timeout. That incident moved PodcastSearch to CPU (cosine 1.000000 vs T4, ~225 ms/query) and made the tools async; a sync `.remote()` in the MCP tool froze the web container's event loop.

**The one probe that does answer it:** call the deployed thing and read a
field where old and new code DISAGREE. Verified v18 by first checking that
v17's `rendering.py:41` rendered `result.get("speaker")` — the raw cluster
label — so a resolved name like `Jacob Shapiro` could only come from v18's
`display_speaker`. Without that step, seeing names proves only that something
served.

**Why:** deploys here are gated on a landing order where acting on the wrong
belief about what is live is the expensive failure — deploying the identity
signal before the stamp queues all 433 episodes for audio re-download.

**How to apply:** before any gated deploy, `modal app history` for the live
version, then map it to a commit by timestamp. After deploying, verify with a
call whose output the previous version could not have produced. Redeploying
does NOT move the URL as long as the app name and the `@modal.asgi_app`
function name are unchanged — that is what keeps `MCP_ALLOWED_HOST` valid.

Related: [[speaker-identity-next-session]]
