#!/usr/bin/env python3
"""Parse the project's single sources of truth: results/TEST_REGISTRY.md rows and INSTRUMENTS.md instrument statuses.

Used by facts.py (generate the fact views, check hand-edited copies against them). Library only; no writes.
  rows(path)        -> {test_id: {"study", "hypothesis", "family", "sided", "split", "precision", "status", "estimate",
                                  "unit" (independent unit and n), "rung" (int or None), "file", "file_sha", "commit", "line"}}
  instruments(path) -> {inst_id: {"name", "status", "dependents": {test_id: qualifier or ""}, "line"}}
  provisional(row_id, insts) -> [inst ids that are UNVALIDATED and list row_id as a dependent]
  provisional_table(path) -> {test_id: [inst ids]} from INSTRUMENTS.md's hand-kept "row | instruments" list (a second copy
                             of the same fact, retired 2026-12-23: {} when absent; facts.py checks any that returns)
Cells are split on UNESCAPED pipes (the registry escapes `\\|` inside cells, e.g. "ΔLD\\|").
"""
import re

CELL = re.compile(r"(?<!\\)\|")
COLS = ["test_id", "study", "hypothesis", "family", "sided", "split", "precision", "status", "estimate", "unit", "rung",
        "file", "commit"]
STATUSES = ("passed", "failed", "not computed", "unread", "descriptive")
ID_RE = r"[a-z0-9][a-z0-9_.′'-]*-[A-Za-z0-9_.′'-]+"


def cells(line):
    return [c.strip() for c in CELL.split(line.strip().strip("|"))]


def rows(path="results/TEST_REGISTRY.md"):
    out = {}
    for no, ln in enumerate(open(path, encoding="utf-8"), 1):
        if not ln.startswith("| ") or ln.startswith("| test_id") or set(ln.strip()) <= set("|-: "):
            continue
        f = cells(ln)
        if len(f) != len(COLS):
            raise ValueError(f"{path}:{no}: {len(f)} cells, expected {len(COLS)} (an unescaped | in a cell?)")
        r = dict(zip(COLS, f))
        m = re.match(r"(\S+)\s+([0-9a-f]{8})\b", r["file"])
        r["file_path"], r["file_sha"] = (m.group(1), m.group(2)) if m else (None, None)
        r["rung"] = int(r["rung"]) if r["rung"].isdigit() else None
        r["line"] = no
        if r["test_id"] in out:
            raise ValueError(f"{path}:{no}: duplicate test_id {r['test_id']}")
        out[r["test_id"]] = r
    return out


def instruments(path="INSTRUMENTS.md"):
    out = {}
    for no, ln in enumerate(open(path, encoding="utf-8"), 1):
        m = re.match(r"\|\s*\*\*([A-Z][0-9]+)\*\*\s*([^|]*)", ln)
        if not m:
            continue
        f = cells(ln)
        status = next((s for s in ("PROVISIONAL", "UNVALIDATED", "APPROXIMATE", "VALIDATED") if s in f[5].upper()), "?") \
            if len(f) > 6 else "?"
        deps = {}
        for part in re.split(r",\s*(?![^()]*\))", f[6] if len(f) > 6 else ""):
            d = re.match(rf"\s*({ID_RE})\s*(\((.*)\))?", part)
            if d:
                deps[d.group(1)] = (d.group(3) or "").strip()
        out[m.group(1)] = {"name": m.group(2).strip(), "status": status, "dependents": deps, "line": no}
    return out


def provisional(row_id, insts, exempt=()):
    if row_id in exempt:
        return []
    return sorted(i for i, v in insts.items() if v["status"] == "UNVALIDATED" and row_id in v["dependents"])


def label_exemptions(path="INSTRUMENTS.md"):
    """Rows INSTRUMENTS.md exempts from the label: 'Cite an UNVALIDATED instrument but report no estimate ...: a, b.'"""
    for ln in open(path, encoding="utf-8"):
        if ln.startswith("Cite an UNVALIDATED instrument but report no estimate"):
            return {x.rstrip(".,;:") for x in re.findall(ID_RE, ln.split(":", 1)[1])}
    return set()


def provisional_table(path="INSTRUMENTS.md"):
    out = {}
    for ln in open(path, encoding="utf-8"):
        m = re.match(rf"\|\s*({ID_RE})\s*\|\s*([A-Z][0-9]+\b[^|]*)\|\s*$", ln)
        if m:
            ids = re.findall(r"\b([A-Z][0-9]+)\b(?![^()]*\))", m.group(2))
            out[m.group(1)] = sorted(set(ids))
    return out
