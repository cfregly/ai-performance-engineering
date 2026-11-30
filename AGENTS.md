# Repository instructions

## Writing

- Always edit human-facing text before sending, saving, committing, or publishing it. This includes replies, comments, docstrings, docs, UI copy, commit messages, and PR titles and bodies.
- Use plain language, concrete details, and direct sentences. Cut filler, canned openings, hype, repeated caveats, needless jargon, and invented compound labels. Explain what changed and why.
- Do not use semicolons in prose or comments. Split the sentence or rewrite it. Preserve punctuation required by code, commands, data formats, and exact quotations.
- Read the final text for clarity and accuracy. Preserve technical meaning and state testing limits plainly.

## Code

For work under `code/`, also follow [code/AGENTS.md](code/AGENTS.md), which routes to the relevant implementation and validation rules.

## Agent skills

Repository skills live under `.agents/skills/` (also linked at `.claude/skills/`):

- [`dean-performance-review`](.agents/skills/dean-performance-review/SKILL.md): evidence-first performance review, cost models, and verification gates
- [`aisp-benchmark-workflow`](.agents/skills/aisp-benchmark-workflow/SKILL.md): running benchmarks, Tier-1 suites, `strict`/`portable` profiles, expectations, and README refreshes
- [`benchmark-pair-authoring`](.agents/skills/benchmark-pair-authoring/SKILL.md): authoring and repairing `BaseBenchmark`/`VerificationPayloadMixin` pairs, deterministic seeds, and discriminating tolerances
- [`blackwell-kernel-profiling`](.agents/skills/blackwell-kernel-profiling/SKILL.md): SM100/SM103/SM120/SM121 architecture discipline, cold-cache abort attribution, and Nsys/NCU/Torch profiling
- [`mcp-and-cluster-ops`](.agents/skills/mcp-and-cluster-ops/SKILL.md): 120-tool MCP server maintenance, CLI/Engine parity, cluster evals, and public identifier hygiene
- [`pytorch-upgrade-and-lab-audit`](.agents/skills/pytorch-upgrade-and-lab-audit/SKILL.md): PyTorch/CUDA version pin upgrades, standalone lab pins, parallel all-labs concept audits, and live Blackwell verification
- [`public-repo-privacy-scrub`](.agents/skills/public-repo-privacy-scrub/SKILL.md): public-repo privacy scanning, safe text/JSON redaction, bottom-up SHA-256 manifest resync, and binary Nsight boundaries

### Issue tracker

For specs, tickets, and issue updates, follow the [GitHub Issues workflow](docs/agents/issue-tracker.md).

### Triage labels

For issue triage, use the [five triage roles](docs/agents/triage-labels.md).

### Domain docs

For domain terminology and architecture work, open the [domain docs guide](docs/agents/domain.md) for the glossary, ADRs, and references by work area.

## Research posts

- Every new or revised X and LinkedIn draft follows the [share-optimization check](research/post-workflow/SHARE_OPTIMIZATION.md) and [draft-only workflow](research/post-workflow/TYPEFULLY_WORKFLOW.md). Lead with a useful reader decision, payoff and material tradeoff. Verify relevant people and native mentions, and make each eligible Auto-Plug continue the exact topic.
- Keep account analytics and readbacks private. Preserve the active owner's work, the author's edits, media, targets, Auto-Retweet and account defaults. Keep preparation unscheduled, leave live posts unchanged, and measure actual-age sharing without promising reach.

- Keep the benchmark, analysis code, tests, evidence summaries, and scientific images for a post in this repository.
- Commit and push the code and referenced images before calling a social draft ready. Verify the remote commit contains them.
- Include links to the code and images in `cfregly/ai-performance-engineering` in every related post or reply draft. Prefer commit-pinned links for the evidence used in a claim.
- Preserve completed benchmark files. Distinguish the source that executed a recorded run from a maintained successor and document any reader correction.
- When sharing profiler evidence, include the retained native Nsys/NCU captures and existing exports, with cohort labels, hashes, and download links. A graph diagram does not substitute for the captured timeline or report. Keep profile views tied to their source files and disclose graph-level versus node-level tracing.
- Public performance flamegraphs must follow profiler conventions. Width represents verified CPU or GPU time, including time-proportional samples when the sampling method supports that interpretation. Do not substitute launch counts or exported row counts. Retain the field-to-unit authority, exact worker/GPU filters, captured phases, normalization, and source hashes. Host frames in a GPU profile inherit descendant GPU time and do not measure host CPU execution. A count-based stack inventory belongs in internal capture diagnostics, not the public performance draft.
- Run the profile-convention guard as part of the package check before uploading scientific images. Review the resulting image and draft against those units and filters. Preserve original captures and mark superseded derived images clearly.

- Verify scientific images in the actual platform preview after upload. Use crop-safe single-image posts or document pages, retain readable key labels at phone width, and require the rendered-preview gate before declaring a draft ready. Declare `scientific_profiles: true` in the package manifest for any profiler package, including Nsys, NCU and Zymtrace.
