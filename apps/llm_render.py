"""
Rendering of the optional LLM prior-art analysis: the three analysis
sections and the Novelty Gap Graph (as inline SVG). Moved unchanged from
the first version of the demo.
"""

from __future__ import annotations

import html
import re

from patentsearch.explain.novelty_graph import parse_novelty_graph


def _parse_llm_sections(text: str) -> dict:
    """Parse MATCHING CONCEPTS, POTENTIAL SUPPORTED ELEMENTS, and RELEVANCE."""
    import re
    sections: dict = {"concepts": [], "elements": [], "relevance": ""}
    pattern = re.compile(
        r"(MATCHING CONCEPTS:|POTENTIAL SUPPORTED ELEMENTS:|RELEVANCE:)",
        re.IGNORECASE,
    )
    parts = pattern.split(text)
    current = None
    for part in parts:
        upper = part.strip().upper()
        if upper == "MATCHING CONCEPTS:":
            current = "concepts"
        elif upper == "POTENTIAL SUPPORTED ELEMENTS:":
            current = "elements"
        elif upper == "RELEVANCE:":
            current = "relevance"
        elif current == "concepts":
            bullets = [
                ln.lstrip("-•· ").strip()
                for ln in part.strip().splitlines()
                if ln.strip() and not ln.strip().upper().startswith("POTENTIAL")
            ]
            sections["concepts"] = [b for b in bullets if b]
        elif current == "elements":
            bullets = [
                ln.lstrip("-•· ").strip()
                for ln in part.strip().splitlines()
                if ln.strip() and not ln.strip().upper().startswith("RELEVANCE")
                    and not ln.strip().upper().startswith("NOVELTY")
            ]
            sections["elements"] = [b for b in bullets if b]
        elif current == "relevance":
            # Stop at the NOVELTY GAP GRAPH heading
            chunk = re.split(r"NOVELTY GAP GRAPH", part, flags=re.IGNORECASE)[0]
            sections["relevance"] = chunk.strip()
    return sections


def _build_graph_svg(g: dict) -> str:
    """Render the Novelty Gap Graph as an inline SVG bipartite diagram.

    Left column  = CLAIM nodes  (from search query)   — blue / orange if gap
    Right column = EVIDENCE nodes (from retrieved passage) — green
    Lines between them show support edges, colour/dash-coded by strength.
    """
    claims   = g["claims"]    # {id: label}
    evidence = g["evidence"]  # {id: label}
    edges    = g["edges"]     # [(src, tgt, weight)]
    gap_set  = set(g["gaps"])

    if not claims and not evidence:
        return ""

    # ── Layout constants ──────────────────────────────────────────────
    SVG_W     = 680
    NODE_W    = 190
    NODE_H    = 56
    CLAIM_CX  = 115          # centre-x of all claim nodes
    EVID_CX   = SVG_W - 115  # centre-x of all evidence nodes
    ROW_H     = 74
    TOP_PAD   = 44           # space for column headers

    n_rows = max(len(claims), len(evidence), 1)
    SVG_H  = TOP_PAD + n_rows * ROW_H + 20

    def node_cy(idx: int, total: int) -> float:
        """Vertically centre nodes evenly within the canvas."""
        usable = SVG_H - TOP_PAD - 20
        spacing = usable / max(total, 1)
        return TOP_PAD + idx * spacing + spacing / 2

    claim_list    = list(claims.items())
    evidence_list = list(evidence.items())

    claim_y  = {cid: node_cy(i, len(claim_list))    for i, (cid, _) in enumerate(claim_list)}
    evid_y   = {eid: node_cy(i, len(evidence_list)) for i, (eid, _) in enumerate(evidence_list)}

    parts: list[str] = []

    # ── Column header labels ──────────────────────────────────────────
    parts.append(
        f'<text x="{CLAIM_CX}" y="22" text-anchor="middle" '
        f'font-size="11" font-weight="bold" fill="#1d4ed8" font-family="sans-serif">'
        f'SEARCH QUERY ELEMENTS</text>'
    )
    parts.append(
        f'<text x="{EVID_CX}" y="22" text-anchor="middle" '
        f'font-size="11" font-weight="bold" fill="#15803d" font-family="sans-serif">'
        f'PRIOR ART EVIDENCE</text>'
    )

    # ── Edges (drawn first so nodes sit on top) ───────────────────────
    for src, tgt, weight in edges:
        if src not in claim_y or tgt not in evid_y:
            continue
        x1 = CLAIM_CX + NODE_W / 2
        x2 = EVID_CX  - NODE_W / 2
        y1 = claim_y[src]
        y2 = evid_y[tgt]
        color  = "#16a34a" if weight == "strong" else "#d97706"
        sw     = "2.5"     if weight == "strong" else "1.5"
        dash   = ""        if weight == "strong" else 'stroke-dasharray="6,3"'
        # mid-point control for a slight curve
        mx = (x1 + x2) / 2
        parts.append(
            f'<path d="M{x1},{y1} C{mx},{y1} {mx},{y2} {x2},{y2}" '
            f'fill="none" stroke="{color}" stroke-width="{sw}" {dash} opacity="0.75"/>'
        )
        # weight label at midpoint
        lx, ly = mx, (y1 + y2) / 2 - 5
        parts.append(
            f'<rect x="{lx-22}" y="{ly-8}" width="44" height="16" rx="4" '
            f'fill="white" opacity="0.85"/>'
        )
        parts.append(
            f'<text x="{lx}" y="{ly+4}" text-anchor="middle" font-size="9" '
            f'font-weight="bold" fill="{color}" font-family="sans-serif">'
            f'{html.escape(weight.upper())}</text>'
        )

    def wrap_label(label: str, max_chars: int = 24) -> tuple[str, str]:
        """Split a label into up to two display lines."""
        if len(label) <= max_chars:
            return label, ""
        # try to split at a space near the midpoint
        mid = max_chars
        split_at = label.rfind(" ", 0, mid)
        if split_at == -1:
            split_at = mid
        line1 = label[:split_at].strip()
        line2 = label[split_at:].strip()
        if len(line2) > max_chars:
            line2 = line2[:max_chars - 1] + "…"
        return line1, line2

    def draw_node(cx: float, cy: float, node_id: str, label: str,
                  fill: str, stroke: str, id_color: str, label_color: str,
                  sub: str = "") -> None:
        x = cx - NODE_W / 2
        y = cy - NODE_H / 2
        # drop-shadow filter reference (defined once in <defs>)
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{NODE_W}" height="{NODE_H}" '
            f'rx="9" fill="{fill}" stroke="{stroke}" stroke-width="1.5" '
            f'filter="url(#shadow)"/>'
        )
        line1, line2 = wrap_label(label)
        # node ID
        parts.append(
            f'<text x="{cx}" y="{cy - 12}" text-anchor="middle" '
            f'font-size="12" font-weight="bold" fill="{id_color}" font-family="sans-serif">'
            f'{html.escape(node_id)}</text>'
        )
        # label line 1
        parts.append(
            f'<text x="{cx}" y="{cy + 5}" text-anchor="middle" '
            f'font-size="9.5" fill="{label_color}" font-family="sans-serif">'
            f'{html.escape(line1)}</text>'
        )
        if line2:
            parts.append(
                f'<text x="{cx}" y="{cy + 18}" text-anchor="middle" '
                f'font-size="9.5" fill="{label_color}" font-family="sans-serif">'
                f'{html.escape(line2)}</text>'
            )
        if sub:
            parts.append(
                f'<text x="{cx}" y="{cy + (28 if line2 else 20)}" '
                f'text-anchor="middle" font-size="8.5" fill="#f97316" '
                f'font-family="sans-serif">{html.escape(sub)}</text>'
            )

    # ── Claim nodes ───────────────────────────────────────────────────
    for cid, label in claim_list:
        cy = claim_y[cid]
        if cid in gap_set:
            draw_node(CLAIM_CX, cy, cid, label,
                      fill="#fff7ed", stroke="#f97316",
                      id_color="#c2410c", label_color="#7c2d12",
                      sub="⚠ no evidence")
        else:
            draw_node(CLAIM_CX, cy, cid, label,
                      fill="#eff6ff", stroke="#3b82f6",
                      id_color="#1d4ed8", label_color="#1e3a5f")

    # ── Evidence nodes ────────────────────────────────────────────────
    for eid, label in evidence_list:
        cy = evid_y[eid]
        draw_node(EVID_CX, cy, eid, label,
                  fill="#f0fdf4", stroke="#22c55e",
                  id_color="#15803d", label_color="#14532d")

    defs = (
        '<defs>'
        '<filter id="shadow" x="-10%" y="-10%" width="120%" height="130%">'
        '<feDropShadow dx="0" dy="1" stdDeviation="2" flood-color="#00000018"/>'
        '</filter>'
        '</defs>'
    )

    return (
        f'<svg viewBox="0 0 {SVG_W} {SVG_H}" xmlns="http://www.w3.org/2000/svg" '
        f'style="width:100%;max-width:{SVG_W}px;display:block">'
        + defs
        + "\n".join(parts)
        + "</svg>"
    )


def _render_graph_html(llm_text: str) -> str:
    """Wrap the SVG bipartite graph inside a collapsible <details> block."""
    g = parse_novelty_graph(llm_text)
    if not g["claims"] and not g["evidence"]:
        return ""

    svg = _build_graph_svg(g)

    # Gaps summary below the SVG (text row for accessibility)
    gap_rows = ""
    if g["gaps"]:
        rows = "".join(
            f'<div class="ngraph-gap-row">'
            f'<span class="gap-id">{html.escape(cid)}</span>'
            f'⚠ No supporting evidence — '
            f'{html.escape(g["claims"].get(cid, ""))}'
            f"</div>"
            for cid in g["gaps"]
        )
        gap_rows = (
            f'<div class="ngraph-gaps-header">⚠ Novelty gaps</div>{rows}'
        )

    return (
        f'<details class="graph-details">'
        f"<summary>"
        f"📊 Novelty Gap Graph"
        f'<span class="summary-chevron">▼</span>'
        f"</summary>"
        f'<div class="graph-details-body">'
        f"{svg}{gap_rows}"
        f"</div>"
        f"</details>"
    )


def _render_llm_panel(llm_text: str) -> str:
    """Render AI Prior-Art Analysis as a collapsible <details> block,
    followed by a separate collapsible Novelty Gap Graph block."""
    parsed = _parse_llm_sections(llm_text)
    concepts: list = parsed["concepts"]
    elements: list = parsed["elements"]
    relevance: str = parsed["relevance"]

    def bullet_items(items: list, list_class: str = "") -> str:
        if not items:
            return '<li style="color:#9ca3af;font-style:italic">None identified</li>'
        return "".join(f"<li>{html.escape(item)}</li>" for item in items)

    concepts_html = (
        f'<div class="llm-section">'
        f'<div class="llm-section-label">'
        f'<span class="llm-tag concepts">Matching Concepts</span></div>'
        f'<ul class="llm-bullet-list">{bullet_items(concepts)}</ul>'
        f"</div>"
    )
    elements_html = (
        f'<div class="llm-section">'
        f'<div class="llm-section-label">'
        f'<span class="llm-tag elements">Potential Supported Elements</span></div>'
        f'<ul class="llm-bullet-list elements">{bullet_items(elements)}</ul>'
        f"</div>"
    )
    relevance_html = ""
    if relevance:
        relevance_html = (
            f'<div class="llm-section">'
            f'<div class="llm-section-label">'
            f'<span class="llm-tag relevance">Relevance</span></div>'
            f'<p class="llm-relevance-text">{html.escape(relevance)}</p>'
            f"</div>"
        )

    analysis_block = (
        f'<details class="llm-details">'
        f"<summary>"
        f"🤖 AI Prior-Art Analysis"
        f'<span class="summary-chevron">▼</span>'
        f"</summary>"
        f'<div class="llm-details-body">'
        f"{concepts_html}{elements_html}{relevance_html}"
        f"</div>"
        f"</details>"
    )

    graph_block = _render_graph_html(llm_text) or (
        '<div class="llm-pending">The AI did not return a Novelty Gap Graph for this '
        "result. Please try again; the analysis above is unaffected.</div>"
    )

    return analysis_block + graph_block
