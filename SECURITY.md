# Security Policy

## Scope

This repository ships GPU benchmark harnesses, CUDA/Triton kernels, a CLI (`aisp`), an MCP server (`code/mcp/mcp_server.py`), and an optional local HTTP dashboard/API.

## Supported Versions

Security fixes are applied to the `main` branch.

## Reporting a Vulnerability

Do not open a public GitHub issue for security vulnerabilities, credential leaks, or remote code execution findings.

Instead, report vulnerabilities privately through GitHub's private vulnerability reporting feature (**Security -> Advisories -> Report a vulnerability**) on `cfregly/ai-performance-engineering`.

Include:
- Affected file path, endpoint, CLI subcommand, or MCP tool name
- Minimal reproduction steps and expected vs actual behavior
- Potential impact and any suggested remediation

We aim to acknowledge reports within 3 business days and coordinate disclosure after a fix lands on `main`.

## Public Repository Hygiene

Before opening a pull request, run the built-in privacy scanner so no private hostnames, IP addresses, live GPU UUIDs, local user paths, or tokens enter git:

```bash
python3 .agents/skills/public-repo-privacy-scrub/scripts/privacy_scan.py --repo . --check-syntax
```
