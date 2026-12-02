#!/usr/bin/env python3
"""Group the graphify graph into named areas of the repo and draw docs/img/repo-graph.svg + docs/img/repo-areas.md.

Run: .venv/bin/python scripts/graph_areas.py   (needs networkx; reads graphify-out/graph.json, which is git-ignored)
Areas are chosen by the folder of each node's source file, first match wins. Nodes with no area (external imports)
are dropped. The vendored ARC submodule is sampled: only its ARC_SHOWN highest-degree nodes are drawn.
graphify-out/graph.json is only read, never rewritten: its community ids belong to graphify.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
GRAPH = ROOT / "graphify-out" / "graph.json"
OUT_SVG = ROOT / "docs" / "img" / "repo-graph.svg"
OUT_MD = ROOT / "docs" / "img" / "repo-areas.md"
ARC = "AutoResearchClaw"
ARC_SHOWN = 350

# (area, what it is, folders) in match order: first matching prefix wins
AREAS = [
    ("Config and types", "Typed config loader and shared pydantic types", ["navigator/config", "navigator/types.py", "navigator/schemas.py"]),
    ("LLM layer", "Agent and judge LLM clients, shim, rate limiting", ["navigator/llm.py", "navigator/llm_shim.py", "navigator/ratelimit.py"]),
    ("Search and proxy", "Date-filtered cached search and the container proxy", ["navigator/search", "docker"]),
    ("Systems (S, A, C)", "The three compared systems and the lessons store", ["navigator/systems", "navigator/lessons"]),
    ("Isolation", "Per (system, topic, seed) isolation of lessons and caches", ["navigator/isolation"]),
    ("Guards", "Leak guards that keep the future away from the agent", ["navigator/guards"]),
    ("Scoring", "Matcher, judge and statistics", ["navigator/scoring"]),
    ("Labeling", "Hand-labeling tools that freeze the threshold", ["navigator/labeling"]),
    ("Integrity", "Phase 2 paper integrity check", ["navigator/integrity"]),
    ("Real-label track", "SYNERGY and SciFact adapters, screening metrics", ["navigator/reallabel"]),
    ("Self-improvement loop", "Improver, keep/drop gate, direction ledger", ["navigator/loop"]),
    ("Dev baseline", "Lessons store, dev baseline, labeling inputs", ["navigator/devbaseline"]),
    ("Experiment and report", "Test-topic experiment, noise repeats, results report, topics", ["navigator/experiment.py", "navigator/experiment_cli.py", "navigator/experiment_deps.py", "navigator/report.py", "navigator/report_cli.py", "navigator/noise_cli.py", "navigator/topics"]),
    ("Tests", "pytest suite mirroring navigator/", ["tests"]),
    ("Tooling", "Scripts for data building, dry runs, health checks", ["scripts"]),
    ("Docs and decisions", "Specs, plans, runbook, decisions and error logs", ["docs", "decisions.md", "error.md", "CLAUDE.md", "README.md"]),
    (f"{ARC} (pinned submodule, sampled)", "The vendored research agent we wrap", ["vendor/AutoResearchClaw"]),
]
ARC_NAME = AREAS[-1][0]
COLOURS = ["#cc785c", "#7aa6c2", "#c9a24b", "#8f7ad1", "#5fae9a", "#d98aa0", "#9aa56a", "#6f8fd6", "#c58b5a", "#79b0b5", "#b08fc9", "#8aa0a8", "#d6a86f", "#7ca37c", "#a9a7a0", "#d4c06a", "#6fb3d2"]

# area -> (cx, cy, radius); columns left to right
W, H = 1700, 1260
COLS = [(220, "THE AGENT SIDE"), (640, "MEASUREMENT"), (1060, "LOOP AND TEST"), (1480, "SUPPORT")]
LAYOUT = {
    "LLM layer": (130, 260, 40), "Search and proxy": (320, 260, 45),
    "Systems (S, A, C)": (220, 440, 80), "Isolation": (220, 640, 45),
    ARC_NAME: (220, 940, 170),
    "Scoring": (640, 250, 85), "Labeling": (640, 480, 95), "Guards": (640, 730, 65),
    "Integrity": (520, 960, 60), "Real-label track": (760, 960, 60),
    "Self-improvement loop": (1060, 360, 150), "Dev baseline": (1060, 710, 75), "Experiment and report": (1060, 960, 100),
    "Config and types": (1480, 235, 50), "Tests": (1480, 490, 165), "Tooling": (1480, 850, 85), "Docs and decisions": (1480, 1075, 55),
}


def rel(path: str) -> str:
    p = path.replace("\\", "/")
    root = str(ROOT).replace("\\", "/") + "/"
    return p[len(root):] if p.startswith(root) else p


def area_of(node: dict) -> str | None:
    src = rel(node.get("source_file") or "")
    if not src:
        return None
    for name, _what, prefixes in AREAS:
        if any(src == p or src.startswith(p + "/") for p in prefixes):
            return name
    return None


def main() -> None:
    data = json.loads(GRAPH.read_text(encoding="utf-8"))
    nodes = data["nodes"]
    links = data.get("links") or data.get("edges") or []
    area = {n["id"]: a for n in nodes if (a := area_of(n))}
    full = nx.Graph()
    full.add_nodes_from(area)
    for e in links:
        if e["source"] in area and e["target"] in area and e["source"] != e["target"]:
            full.add_edge(e["source"], e["target"])
    true_count = Counter(area.values())
    # sample ARC: keep only its highest-degree nodes
    arc_ids = sorted((n for n in area if area[n] == ARC_NAME), key=lambda n: -full.degree(n))
    for n in arc_ids[ARC_SHOWN:]:
        full.remove_node(n)
        del area[n]
    names = [a[0] for a in AREAS if true_count[a[0]]]
    missing = [n for n in names if n not in LAYOUT]
    assert not missing, f"no layout for {missing}"
    shown = Counter(area.values())
    label_count = {n: (f"ARC: {true_count[n]:,} items, {ARC_SHOWN} shown" if n == ARC_NAME else f"{true_count[n]:,} items") for n in names}
    title = {n: (ARC if n == ARC_NAME else n) for n in names}

    cross: Counter = Counter()
    for u, v in full.edges:
        if area[u] != area[v]:
            cross[tuple(sorted((area[u], area[v])))] += 1

    by_area = defaultdict(list)
    for nid, a_ in area.items():
        by_area[a_].append(nid)
    xy: dict[str, tuple[float, float]] = {}
    for name in names:
        sub = full.subgraph(by_area[name])
        p = nx.spring_layout(sub, seed=3, k=1.2 / math.sqrt(max(len(sub), 1)), iterations=120)
        cx, cy, rad = LAYOUT[name]
        order = sorted(p, key=lambda n: math.hypot(*p[n]))
        for rank, nid in enumerate(order):
            x, y = p[nid]
            ang = math.atan2(y, x) + 0.45 * math.sin(rank * 12.9898)
            r = rad * 0.95 * math.sqrt((rank + 1) / len(order)) * (0.82 + 0.18 * abs(math.sin(rank * 78.233)))
            xy[nid] = (cx + r * math.cos(ang), cy + r * math.sin(ang))
    col = {n: COLOURS[i % len(COLOURS)] for i, n in enumerate(names)}
    gid = {n: i for i, n in enumerate(names)}
    deg = dict(full.degree())

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Research Navigator repo: {len(names)} areas, each a cluster of code symbols and concepts">',
             "<title>Research Navigator: areas of the repo, each cluster is a folder or topic</title>",
             "<defs>" + "".join(f'<radialGradient id="g{gid[n]}"><stop offset="0" stop-color="{col[n]}" stop-opacity="0.30"/><stop offset="0.7" stop-color="{col[n]}" stop-opacity="0.10"/><stop offset="1" stop-color="{col[n]}" stop-opacity="0"/></radialGradient>' for n in names) + "</defs>",
             '<style>text{font-family:Inter,Helvetica,Arial,sans-serif}.n{font-size:20px;font-weight:700;fill:#faf9f5;paint-order:stroke;stroke:#10131a;stroke-width:6px;stroke-linejoin:round}.c{font-size:14px;fill:#c9c6bd;paint-order:stroke;stroke:#10131a;stroke-width:5px;stroke-linejoin:round}.k{font-size:13px;fill:#9aa3b0;letter-spacing:2px}</style>',
             f'<rect width="{W}" height="{H}" rx="18" fill="#10131a"/>']
    for name in names:
        cx, cy, rad = LAYOUT[name]
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="{rad * (1.6 if name == ARC_NAME else 1.3):.0f}" fill="url(#g{gid[name]})"/>')
    cross_lines, inside = [], defaultdict(list)
    for u, v in full.edges:
        (x1, y1), (x2, y2) = xy[u], xy[v]
        seg = f"M{x1:.0f} {y1:.0f}L{x2:.0f} {y2:.0f}"
        if area[u] == area[v]:
            inside[area[u]].append(seg)
        elif min(deg[u], deg[v]) >= 3:  # shortcut: thinned to keep the SVG small
            cross_lines.append(seg)
    parts.append(f'<path d="{"".join(cross_lines)}" stroke="#aab4c4" stroke-opacity="0.07" stroke-width="0.6" fill="none"/>')
    for name, segs in inside.items():
        parts.append(f'<path d="{"".join(segs)}" stroke="{col[name]}" stroke-opacity="0.35" stroke-width="0.7" fill="none"/>')
    for name in names:
        dots = "".join(f'<circle cx="{xy[n][0]:.0f}" cy="{xy[n][1]:.0f}" r="{1.6 + 0.45 * math.sqrt(deg.get(n, 0)):.1f}"/>' for n in by_area[name])
        parts.append(f'<g fill="{col[name]}" fill-opacity="0.95">{dots}</g>')
    for name in names:
        cx, cy, rad = LAYOUT[name]
        ty = cy + rad * 1.05 + 22
        parts.append(f'<text class="n" x="{cx}" y="{ty:.0f}" text-anchor="middle">{title[name]}</text>')
        parts.append(f'<text class="c" x="{cx}" y="{ty + 20:.0f}" text-anchor="middle">{label_count[name]}</text>')
    for x, label in COLS:
        parts.append(f'<text class="k" x="{x}" y="120" text-anchor="middle">{label}</text>')
    parts.append(f'<text class="c" x="26" y="{H - 20}">One dot = a function, class or concept. A line = a link (call, import, reference). Colour and cluster = the area of the repo. ARC is sampled: its {ARC_SHOWN} best-linked of {true_count[ARC_NAME]:,} items are drawn.</text>')
    parts.append("</svg>")
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text("\n".join(parts), encoding="utf-8")

    rows = ["| Area | What it is | Items | Strongest links |", "|---|---|---|---|"]
    what = {a[0]: a[1] for a in AREAS}
    for name in sorted(names, key=lambda n: -true_count[n]):
        top = sorted(((w, o) for (a, b), w in cross.items() if name in (a, b) for o in [b if a == name else a]), reverse=True)[:3]
        rows.append(f"| {title[name]} | {what[name]} | {true_count[name]:,} | {', '.join(title[o] for _, o in top) or '-'} |")
    OUT_MD.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"{len(names)} areas, {sum(true_count.values())} nodes grouped, {len(nodes) - sum(true_count.values())} left out, {sum(shown.values())} drawn")
    for n in names:
        print(f"{n}: {true_count[n]}")


if __name__ == "__main__":
    main()
