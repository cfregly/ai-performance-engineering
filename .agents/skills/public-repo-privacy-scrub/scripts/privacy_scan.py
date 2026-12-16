#!/usr/bin/env python3
"""Scan tracked files in a git repository for private metadata and syntax errors.

Supports both text and binary scanning across ``git ls-files``. Pass private
hostnames, IP addresses, or account IDs at runtime via ``--extra-pattern`` or
``--extra-file`` so local secrets never need to be committed to the repository.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

BINARY_SUFFIXES = {
    ".sqlite",
    ".nsys-rep",
    ".ncu-rep",
    ".ncu-repz",
    ".png",
    ".jpg",
    ".jpeg",
    ".pdf",
    ".webp",
    ".gif",
    ".zip",
    ".gz",
    ".bin",
    ".pt",
    ".safetensors",
    ".woff",
    ".woff2",
    ".ttf",
}

SYNTHETIC_GPU_UUID_PREFIXES = (
    "GPU-00000000-0000-0000-0000-0000000000",
    "GPU-11111111-2222-3333-4444-555555555555",
    "GPU-12345678-1234-5678-1234-567812345678",
    "GPU-12345678-1234-1234-1234-123456789ABC",
    "GPU-87654321-4321-8765-4321-876543218765",
    "GPU-AAAAAAAA-BBBB-4CCC-8DDD-EEEEEEEEEEEE",
    "GPU-AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE",
)

SYNTHETIC_USER_PATHS = (
    "/Users/runner/",
    "/Users/example/",
    "/Users/<user>/",
    "/home/operator/",
    "/home/runner/",
    "/home/example/",
    "/home/user/",
)

DEFAULT_TEXT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "live_gpu_uuid",
        re.compile(
            r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
            re.IGNORECASE,
        ),
    ),
    (
        "local_macos_user_path",
        re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    ),
    (
        "agent_or_editor_path",
        re.compile(r"(?:\.codex/tmp/|\.antigravity/|\.cursor-server/)"),
    ),
    (
        "typefully_private_url",
        re.compile(
            r"typefully\.com/\?|typefully\.com/d/|api\.typefully\.com",
            re.IGNORECASE,
        ),
    ),
    (
        "browser_ax_or_dom_dump",
        re.compile(r"AXWebArea|Browser tab:|radix-_r_"),
    ),
    (
        "private_ssh_ip",
        re.compile(
            r"ssh\s+[^\n]*\b(?:\d{1,3}\.){3}\d{1,3}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_token_like",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|"
            r"xox[baprs]-[A-Za-z0-9-]{20,}|AKIA[0-9A-Z]{16}|"
            r"AIza[0-9A-Za-z_-]{35})\b"
        ),
    ),
]


def _load_extra_patterns(
    raw_items: list[str], extra_file: Path | None
) -> tuple[list[tuple[str, re.Pattern[str]]], list[tuple[str, bytes]]]:
    text_extra: list[tuple[str, re.Pattern[str]]] = []
    bin_extra: list[tuple[str, bytes]] = []
    entries = list(raw_items)
    if extra_file is not None:
        for line in extra_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                entries.append(stripped)
    for item in entries:
        if "=" in item:
            name, pattern = item.split("=", 1)
        else:
            name, pattern = item, re.escape(item)
        name = name.strip()
        pattern = pattern.strip()
        if not name or not pattern:
            continue
        text_extra.append((name, re.compile(pattern, re.IGNORECASE)))
        # Only add literal-looking extra strings to binary substring search
        if not any(ch in pattern for ch in r"\[]()*+?{}|^$"):
            bin_extra.append((name, pattern.encode("utf-8")))
    return text_extra, bin_extra


def _is_binary(path: Path, raw: bytes) -> bool:
    return b"\x00" in raw[:8192] or path.suffix.lower() in BINARY_SUFFIXES


def _filter_matches(name: str, matches: list[str]) -> list[str]:
    if name == "live_gpu_uuid":
        return [
            m
            for m in matches
            if not m.upper().startswith(SYNTHETIC_GPU_UUID_PREFIXES)
        ]
    if name == "local_macos_user_path":
        return [m for m in matches if m not in SYNTHETIC_USER_PATHS]
    return matches


def _check_modified_syntax(repo: Path) -> list[tuple[str, str]]:
    errors: list[tuple[str, str]] = []
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=repo, text=True
    ).splitlines()
    for line in status:
        if not line or line.startswith(" D ") or line.startswith("D  "):
            continue
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1]
        path = repo / rel
        if not path.is_file():
            continue
        if path.suffix == ".json":
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append((rel, f"invalid JSON: {exc}"))
        elif path.suffix == ".py":
            try:
                ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            except Exception as exc:
                errors.append((rel, f"invalid Python: {exc}"))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan tracked git files for private metadata and syntax errors."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="Path to the target git repository (default: current directory).",
    )
    parser.add_argument(
        "--extra-pattern",
        action="append",
        default=[],
        help="Extra pattern as 'name=regex' or literal string (repeatable).",
    )
    parser.add_argument(
        "--extra-file",
        type=Path,
        default=None,
        help="Optional newline-delimited file of extra 'name=regex' or literals.",
    )
    parser.add_argument(
        "--check-syntax",
        action="store_true",
        help="Validate JSON and Python syntax for all modified git files.",
    )
    parser.add_argument(
        "--ignore-path",
        action="append",
        default=[],
        help="Path prefix or exact relative path to skip (repeatable).",
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    extra_text, extra_bin = _load_extra_patterns(
        args.extra_pattern, args.extra_file
    )
    text_patterns = DEFAULT_TEXT_PATTERNS + extra_text
    bin_needles = extra_bin + [
        ("gpu_uuid_marker", b"GPU-"),
        ("macos_users_path", b"/Users/"),
    ]

    tracked = subprocess.check_output(
        ["git", "ls-files"], cwd=repo, text=True
    ).splitlines()

    text_hits: dict[str, list[tuple[str, int, list[str]]]] = {}
    bin_hits: dict[str, list[str]] = {}
    self_rel = None
    self_skill_dir = None
    try:
        self_rel = str(Path(__file__).resolve().relative_to(repo))
        self_skill_dir = str(Path(__file__).resolve().parent.parent.relative_to(repo))
    except ValueError:
        pass

    self_doc_patterns = {
        "agent_or_editor_path",
        "browser_ax_or_dom_dump",
        "typefully_private_url",
    }

    for rel in tracked:
        if rel == self_rel:
            continue
        if any(rel == ig or rel.startswith(ig.rstrip("/") + "/") for ig in args.ignore_path):
            continue
        path = repo / rel
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if _is_binary(path, raw):
            matched_tags: list[str] = []
            if path.suffix.lower() == ".ncu-repz":
                # Byte matching only sees uncompressed metadata in this container.
                matched_tags.append("compressed_payload_unscanned")
            for name, needle in bin_needles:
                if name == "gpu_uuid_marker":
                    # Only flag real-looking GPU UUID bytes in binary profiler captures
                    if path.suffix.lower() in {".sqlite", ".nsys-rep", ".ncu-rep", ".ncu-repz"}:
                        if re.search(
                            rb"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
                            raw,
                        ):
                            matched_tags.append("binary_gpu_uuid")
                    continue
                if name == "macos_users_path":
                    if path.suffix.lower() in {".sqlite", ".nsys-rep", ".ncu-rep", ".ncu-repz"}:
                        if re.search(rb"/Users/[A-Za-z0-9._-]+/", raw):
                            matched_tags.append("binary_macos_user_path")
                    continue
                if needle in raw:
                    matched_tags.append(name)
            if matched_tags:
                bin_hits[rel] = sorted(set(matched_tags))
            continue

        is_self_doc = bool(
            self_skill_dir
            and rel.startswith(self_skill_dir + "/")
            and path.suffix == ".md"
        )
        txt = raw.decode("utf-8", errors="ignore")
        for name, pat in text_patterns:
            if is_self_doc and name in self_doc_patterns:
                continue
            found = _filter_matches(name, pat.findall(txt))
            if found:
                text_hits.setdefault(name, []).append((rel, len(found), found[:3]))

    print(f"Scanned {len(tracked)} tracked files in {repo}")

    if text_hits:
        print("\n=== TEXT HITS ===")
        for name, items in sorted(text_hits.items()):
            print(f"[{name}] ({len(items)} files):")
            for rel, count, sample in items[:25]:
                print(f"  {rel} ({count}): {sample}")
            if len(items) > 25:
                print(f"  ... and {len(items) - 25} more")
    else:
        print("\n=== TEXT HITS ===\nZERO HITS")

    if bin_hits:
        print("\n=== BINARY HITS (informational - do not byte-edit Nsight files) ===")
        for rel, tags in sorted(bin_hits.items()):
            print(f"  {rel}: {tags}")
    else:
        print("\n=== BINARY HITS ===\nZERO HITS")

    syntax_errors: list[tuple[str, str]] = []
    if args.check_syntax:
        syntax_errors = _check_modified_syntax(repo)
        if syntax_errors:
            print("\n=== SYNTAX ERRORS ===")
            for rel, msg in syntax_errors:
                print(f"  {rel}: {msg}")
        else:
            print("\n=== SYNTAX CHECK ===\nALL MODIFIED JSON/PYTHON FILES VALID")

    return 1 if (text_hits or syntax_errors) else 0


if __name__ == "__main__":
    sys.exit(main())
