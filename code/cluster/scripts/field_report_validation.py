"""File, link, and run checks used by the field report validator."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote, urlsplit


def is_placeholder(target: str) -> bool:
    return any(x in target for x in ("<RUN_ID>", "<run_id>", "<hosts>", "<label>", "${", "{RUN_ID}", "<"))


def iter_links(text: str) -> Iterator[str]:
    link_pattern = re.compile(
        r'''(?:\]\(\s*|^[ \t]*\[[^\]\n]+\]:[ \t]+)(?:<([^>\n]+)>|([^\s)<>]+))'''
        r'''|\b(?:href|src)\s*=\s*["']([^"']+)["']''',
        re.MULTILINE | re.IGNORECASE,
    )
    for angle_link, markdown_link, html_link in link_pattern.findall(text):
        yield angle_link or markdown_link or html_link


def check_local_links(args: list[str]) -> int:
    root, published, report_base, notes_base = map(Path, args[:4])
    report, notes, template, runbook = map(Path, args[4:])
    published_destination = root.resolve() / "cluster" / "published" / "current"
    files = ((report, report_base), (notes, notes_base), (template, template.parent), (runbook, runbook.parent))

    missing = []
    for path, base in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for raw in iter_links(text):
            try:
                url = urlsplit(raw)
            except ValueError:
                missing.append((str(path), raw, "invalid URL"))
                continue
            if url.scheme or url.netloc or not url.path:
                continue
            if is_placeholder(url.path):
                continue
            target = unquote(url.path)
            tpath = Path(target)
            resolved = Path(os.path.abspath(base / tpath))
            if resolved.is_relative_to(published_destination):
                resolved = published / resolved.relative_to(published_destination)
            if not resolved.exists():
                missing.append((str(path), target, str(resolved)))

    if missing:
        for doc, target, resolved in missing:
            print(f"MISSING_LINK {doc} target={target} resolved={resolved}")
        return 2

    print("LINKS ok")
    return 0


def read_manifest_run_id(args: list[str]) -> int:
    try:
        manifest = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        run_id = manifest.get("run_id") if isinstance(manifest, dict) else None
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("missing run ID")
        print(run_id)
    except (OSError, ValueError) as exc:
        print(f"Invalid published manifest: {exc}", file=sys.stderr)
        return 1
    return 0


def check_stale_artifacts(args: list[str]) -> int:
    root = Path(args[0])
    report_path = Path(args[1])
    notes_path = Path(args[2])
    report = report_path.read_text(encoding="utf-8")
    notes = notes_path.read_text(encoding="utf-8")
    canonical = args[3]
    allow = set(args[4:])

    link_targets = []
    resolved_link_targets = []
    for doc_path, text in ((report_path, report), (notes_path, notes)):
        for m in re.finditer(r'\[[^\]]+\]\(([^)]+)\)', text):
            t = m.group(1).strip()
            if not t or t.startswith('#') or '://' in t or t.startswith('mailto:'):
                continue
            t = t.split()[0]
            t = t.split('#', 1)[0]
            if t:
                link_targets.append(t)
                resolved = (doc_path.parent / t).resolve()
                if resolved.exists():
                    resolved_link_targets.append(str(resolved))

    manifest_runs = []
    flat_structured = root / "cluster" / "results" / "structured"
    if flat_structured.exists():
        for p in flat_structured.glob("*_manifest.json"):
            name = p.name
            if re.match(r"20\d{2}-\d{2}-\d{2}_", name):
                manifest_runs.append(name[:-len("_manifest.json")])

    runs_root = root / "cluster" / "runs"
    if runs_root.exists():
        for p in runs_root.iterdir():
            if not p.is_dir():
                continue
            if re.match(r"20\d{2}-\d{2}-\d{2}_", p.name) and (p / "manifest.json").exists():
                manifest_runs.append(p.name)

    published_root = root / "cluster" / "published" / "current"
    published_manifest = published_root / "manifest.json"
    published_manifest_run_id = None
    if published_manifest.exists():
        try:
            published_manifest_run_id = json.loads(published_manifest.read_text()).get("run_id")
        except Exception:
            published_manifest_run_id = None
        if isinstance(published_manifest_run_id, str) and re.match(r"20\d{2}-\d{2}-\d{2}_", published_manifest_run_id):
            manifest_runs.append(published_manifest_run_id)

    stale = []
    for run_id in sorted(set(manifest_runs)):
        if run_id == canonical or run_id in allow:
            continue
        linked = any(run_id in target for target in link_targets) or any(run_id in target for target in resolved_link_targets)
        if linked:
            continue

        structured = list((root / "cluster" / "results" / "structured").glob(f"{run_id}*"))
        raw = list((root / "cluster" / "results" / "raw").glob(f"{run_id}*"))
        figures = list((root / "cluster" / "docs" / "figures").glob(f"{run_id}*"))
        run_dir = root / "cluster" / "runs" / run_id
        run_dir_present = run_dir.exists()
        published_structured = list((published_root / "structured").glob(f"{run_id}*"))
        published_raw = list((published_root / "raw").glob(f"{run_id}*"))
        published_figures = list((published_root / "figures").glob(f"{run_id}*"))
        published_manifest_present = int(published_manifest_run_id == run_id)
        total = (
            len(structured)
            + len(raw)
            + len(figures)
            + (1 if run_dir_present else 0)
            + len(published_structured)
            + len(published_raw)
            + len(published_figures)
            + published_manifest_present
        )
        if total > 0:
            stale.append(
                (
                    run_id,
                    len(structured),
                    len(raw),
                    len(figures),
                    int(run_dir_present),
                    len(published_structured),
                    len(published_raw),
                    len(published_figures),
                    published_manifest_present,
                    total,
                )
            )

    if stale:
        for run_id, s_cnt, r_cnt, f_cnt, run_dir_present, p_s_cnt, p_r_cnt, p_f_cnt, p_manifest, total in stale:
            print(
                f"STALE {run_id} structured={s_cnt} raw={r_cnt} figures={f_cnt} "
                f"run_dir={run_dir_present} published_structured={p_s_cnt} published_raw={p_r_cnt} "
                f"published_figures={p_f_cnt} published_manifest={p_manifest} total={total}"
            )
        return 2

    print("STALE none")
    return 0


def main() -> int:
    action, *args = sys.argv[1:]
    checks = {
        "links": check_local_links,
        "manifest-run-id": read_manifest_run_id,
        "stale-artifacts": check_stale_artifacts,
    }
    return checks[action](args)


if __name__ == "__main__":
    raise SystemExit(main())
