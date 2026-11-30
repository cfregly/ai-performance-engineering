## Summary

Describe what changed, why it matters, and which chapter, lab, tool, or doc it touches.

## Verification

- [ ] Ran `python -m core.scripts.linting.check_benchmarks --include-unpaired --fail-on-warnings` (from `code/`, for benchmark/lab changes)
- [ ] Ran relevant `pytest` suites under `code/tests/` (from `code/`) and/or `research/`
- [ ] Ran `python -m core.scripts.refresh_readmes --check` (from `code/`, all managed READMEs in sync)
- [ ] Ran `python3 .agents/skills/public-repo-privacy-scrub/scripts/privacy_scan.py --repo . --check-syntax` (from repo root, zero private hits)
- [ ] Stated exact hardware, CUDA/PyTorch versions, validity profile (`strict` vs `portable`), and any unmeasured or skipped checks plainly
