# Bottom-Up Manifest Resync and Scrubbing Gotchas

Use this reference when redacting files inside `research/` packages that verify SHA-256 checksums, byte lengths, or profile conventions.

## Bottom-up manifest resync order

Scrubbing hostnames, paths, or live GPU UUIDs inside raw JSON exports changes both their `sha256` digest and `bytes` size. Update manifests strictly from leaves up to top-level indexes and tests:

1. **Leaf data files**: raw capture JSONs (`cuda-events.raw.json`, `cuda-flamegraph.raw.json`, worker `result.json`, `*.stacks.json`, `offline-profiler-export-result.json`, qualification JSONs).
2. **Capture-directory audits and handoff receipts**: `audit.json`, `HANDOFF-COMPLETE.json` (map redacted `<campaign-dir>/.../<filename>` paths to the sibling file in the same capture directory when hashing).
3. **Directory manifests**: `profiles/*/manifest.json`, `zymtrace/captures/*/manifest.json`.
4. **View semantics and provenance**:
   - `zymtrace/views/profile-semantics.json` (`arms.<arm>.events.sha256`)
   - `zymtrace/views/provenance.json` (`inputs.<arm>.sha256` and `outputs.<relpath>.{sha256,bytes}`)
   - `zymtrace/views/social-layout/layout-manifest.json` (`inputs.<arm>.sha256`)
   - `zymtrace/views/social-layout/x-layout-manifest.json` (`cards.<card>.outputs.<file>.{sha256,bytes}`)
   - `zymtrace/views/social-layout/*comparison-portrait.stacks.json` (`sources.<arm>.sha256`)
5. **Pinned unit-test digests**: check `profiles/test_captures.py` for hardcoded JSON digest dicts and update only the scrubbed text/JSON entries while keeping untouched binary Nsight digests (`NATIVE_HASHES`) exact.

## Common pitfalls to avoid

- **Unquoted JSON integer replacement**: Replacing an unquoted JSON numeric ID (such as `"draft_id": 12345678`) with a bare placeholder (`<redacted>`) breaks JSON syntax. Always parse JSON properly with `json.loads()` and assign a quoted string (`"<redacted>"`) or `null`, or validate every modified `.json` file immediately afterward.
- **Query-parameter ordering in URLs**: Private drafting URLs may appear in either parameter order (`?a=<account>&d=<draft>` or `?d=<draft>&a=<account>`). Match the base URL + query prefix (`typefully.com/?`) rather than a single parameter order.
- **UI screenshots and browser DOM dumps**: Text grep misses PNG screenshots that expose private draft queues or sidebars. List all PNGs under `social/` and `rendered-preview/` and inspect them directly. Also scan for `AXWebArea`, `Browser tab:`, and `radix-_r_` accessibility-tree captures.
- **Weakening denylist tests**: Security/publication tests (such as `test_ncu_app_range_metrics.py` or `test_publication.py`) intentionally assert that forbidden hostnames are rejected. Leave those test assertions intact and pass them via `--ignore-path` only after verifying they contain no real credentials or data dumps.

## Binary Nsight captures and git history

- **Binary `.nsys-rep`, `.ncu-rep`, `.ncu-repz`, and `.sqlite` files**: Never run regex replacement over binary profiler captures. Report their exact paths to the repository owner so they can choose between retaining the hash-verified raw captures or deleting them and updating capture tests.
- **Git history**: A commit on `HEAD` removes private files and text from the current tree, while older commits still hold earlier revisions. Only run `git filter-repo` and force-push when the repository owner explicitly authorizes a history rewrite.
