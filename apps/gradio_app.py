"""
Patent Prior-Art Explorer -- prior-art search over 17,622 granted US
patents in AI and machine learning (CPC G06N), with evidence you can check.

Started by the thin app.py wrapper at the repo root (python app.py),
which is also what the Hugging Face Space runs.

Three views:
  Search             paste a claim; results show the matching passage
                     (which claim or the abstract), the highlighted
                     evidence, and optionally whether a hit belongs to
                     your own company.
  Try a real case    a real 2022+ application from the benchmark: the
                     same search, with the patents the examiner and the
                     applicant actually cited marked in the results.
  How it was tested  the benchmark behind the demo.

The search index is built once at startup and shared read-only by every
visitor (a module-level object, not gr.State, which Gradio would copy per
session). gr.State holds only per-visitor data: the last results, so a
visitor can ask for the AI analysis of one of them.
"""

from __future__ import annotations

import html
from pathlib import Path

import gradio as gr

from apps.llm_render import _render_llm_panel
from patentsearch.explain.highlight import highlight_html
from patentsearch.service import SearchService

HOW_IT_WAS_TESTED = Path(__file__).with_name("content") / "how_it_was_tested.md"

EXAMPLE_CLAIMS = [
    "A method comprising: receiving sensor data from a plurality of sensors of a vehicle; "
    "generating, using a neural network, a predicted trajectory for an object near the vehicle; "
    "and controlling the vehicle based on the predicted trajectory.",
    "A computer-implemented method for training a machine learning model, comprising: "
    "identifying training samples that are mislabelled using a confidence score from the model; "
    "removing the identified samples from the training data; and retraining the model on the "
    "remaining training data.",
    "A system comprising a processor configured to: receive a time series of network traffic "
    "from a device; extract features from the time series; and classify a type of the device "
    "using a trained classifier based on the extracted features.",
]

SECTION_NAMES = {
    "independent_claim": "independent claim",
    "dependent_claims": "dependent claims",
    "abstract": "abstract",
}
SOURCE_NAMES = {
    "examiner": "Cited by examiner",
    "applicant": "Cited by applicant",
    "both": "Cited by examiner and applicant",
}
CUSTOM_CSS = """
/* ── base reset ────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }

/* ── result card ───────────────────────────────────────────── */
.result-card {
    border: 1px solid #e3e8ef !important;
    border-radius: 14px !important;
    padding: 16px !important;
    margin-bottom: 16px !important;
    background: #ffffff !important;
    overflow-wrap: break-word !important;
    word-break: break-word !important;
    width: 100% !important;
}
@media (min-width: 640px) {
    .result-card { padding: 20px 22px !important; }
}

/* ── card header ───────────────────────────────────────────── */
.result-header {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
    justify-content: space-between !important;
    align-items: center !important;
    margin-bottom: 6px !important;
}
.result-domain {
    font-size: 10px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: #c2880a !important;
    font-weight: 700 !important;
}
.result-score {
    font-size: 11px !important;
    font-family: monospace !important;
    color: #374151 !important;
    background: #f3f5f8 !important;
    padding: 2px 8px !important;
    border-radius: 999px !important;
    white-space: nowrap !important;
}
.result-title {
    margin: 4px 0 10px 0 !important;
    font-size: 15px !important;
    line-height: 1.4 !important;
    color: #0b1220 !important;
}
@media (min-width: 640px) {
    .result-title { font-size: 16px !important; }
}
.result-id a {
    font-weight: 400 !important;
    font-size: 12px !important;
    color: #4b5b71 !important;
    word-break: break-all !important;
    text-decoration: underline !important;
}

/* ── retrieved passage with highlighted evidence ───────────── */
.result-snippet {
    font-size: 13px !important;
    line-height: 1.65 !important;
    color: #1f2937 !important;
}
@media (min-width: 640px) {
    .result-snippet { font-size: 14px !important; }
}
.result-snippet mark {
    background: #fef3c7 !important;
    color: #0b1220 !important;
    padding: 1px 3px !important;
    border-radius: 3px !important;
    font-style: normal !important;
}

/* ── LLM analysis panel ────────────────────────────────────── */
.llm-panel {
    margin-top: 14px !important;
    border-top: 2px solid #e3e8ef !important;
    padding-top: 14px !important;
}
.llm-panel-header {
    display: flex !important;
    align-items: center !important;
    gap: 6px !important;
    margin-bottom: 12px !important;
    font-size: 10px !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.10em !important;
    color: #6b7280 !important;
}

/* ── individual analysis sections ──────────────────────────── */
.llm-section {
    margin-bottom: 12px !important;
}
.llm-section-label {
    display: flex !important;
    align-items: center !important;
    gap: 5px !important;
    margin-bottom: 7px !important;
}
.llm-tag {
    display: inline-block !important;
    padding: 3px 10px !important;
    border-radius: 5px !important;
    font-size: 10px !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
.llm-tag.concepts  { background: #d1fae5 !important; color: #064e3b !important; }
.llm-tag.elements  { background: #dbeafe !important; color: #1e3a5f !important; }
.llm-tag.relevance { background: #ede9fe !important; color: #4c1d95 !important; }

/* Concept pills — green tinted */
.llm-bullet-list {
    list-style: none !important;
    margin: 0 !important;
    padding: 0 !important;
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
}
.llm-bullet-list li {
    display: inline-flex !important;
    font-size: 12px !important;
    color: #064e3b !important;
    background: #ecfdf5 !important;
    border: 1px solid #6ee7b7 !important;
    border-radius: 6px !important;
    padding: 4px 10px !important;
    line-height: 1.4 !important;
    font-weight: 500 !important;
}
/* Element pills — blue tinted, override the base li rule */
.llm-bullet-list.elements li {
    color: #1e3a5f !important;
    background: #eff6ff !important;
    border: 1px solid #93c5fd !important;
    font-weight: 400 !important;
}

/* Relevance block */
.llm-relevance-text {
    font-size: 13px !important;
    line-height: 1.7 !important;
    color: #1f2937 !important;
    font-style: italic !important;
    background: #f5f3ff !important;
    border-left: 3px solid #7c3aed !important;
    padding: 10px 14px !important;
    border-radius: 0 6px 6px 0 !important;
    margin: 0 !important;
    display: block !important;
}

/* ── collapsible <details> panels ──────────────────────────── */
.llm-details, .graph-details {
    margin-top: 10px !important;
    border-radius: 10px !important;
    overflow: hidden !important;
    border: 1px solid #e3e8ef !important;
}
.llm-details > summary, .graph-details > summary {
    display: flex !important;
    align-items: center !important;
    gap: 8px !important;
    padding: 10px 14px !important;
    font-size: 11px !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.10em !important;
    cursor: pointer !important;
    user-select: none !important;
    list-style: none !important;
}
.llm-details > summary::-webkit-details-marker { display: none !important; }
.llm-details > summary { background: #f8fafc !important; color: #374151 !important; }
.graph-details > summary { background: #f0f9ff !important; color: #075985 !important; }
.llm-details[open] > summary { border-bottom: 1px solid #e3e8ef !important; }
.graph-details[open] > summary { border-bottom: 1px solid #bae6fd !important; }
.summary-chevron {
    margin-left: auto !important;
    font-size: 10px !important;
    color: #9ca3af !important;
}
.llm-details-body, .graph-details-body {
    padding: 14px !important;
    background: #ffffff !important;
}

/* ── Novelty Gap Graph ──────────────────────────────────────── */
.ngraph-columns {
    display: grid !important;
    grid-template-columns: 1fr 1fr !important;
    gap: 12px !important;
    margin-bottom: 14px !important;
}
.ngraph-col-header {
    font-size: 10px !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    margin-bottom: 8px !important;
}
.ngraph-col-header.claim-header   { color: #1d4ed8 !important; }
.ngraph-col-header.evidence-header { color: #15803d !important; }
.ngraph-node {
    border-radius: 8px !important;
    padding: 7px 10px !important;
    margin-bottom: 6px !important;
    font-size: 12px !important;
    line-height: 1.4 !important;
    color: #1e3a5f !important;
}
.ngraph-node .node-id {
    font-weight: 700 !important;
    font-size: 11px !important;
    margin-right: 4px !important;
}
.ngraph-node.claim-node {
    background: #eff6ff !important;
    border: 1px solid #93c5fd !important;
    color: #1e3a5f !important;
}
.ngraph-node.claim-node .node-id { color: #1d4ed8 !important; }
.ngraph-node.gap-node {
    background: #fff7ed !important;
    border: 1px solid #fdba74 !important;
    color: #7c2d12 !important;
}
.ngraph-node.gap-node .node-id { color: #c2410c !important; }
.ngraph-node.evidence-node {
    background: #f0fdf4 !important;
    border: 1px solid #86efac !important;
    color: #14532d !important;
}
.ngraph-node.evidence-node .node-id { color: #15803d !important; }
.ngraph-edges-header, .ngraph-gaps-header {
    font-size: 10px !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    margin: 12px 0 6px 0 !important;
}
.ngraph-edges-header { color: #374151 !important; }
.ngraph-gaps-header  { color: #c2410c !important; }
.ngraph-edge {
    display: flex !important;
    align-items: center !important;
    gap: 6px !important;
    padding: 5px 8px !important;
    border-radius: 6px !important;
    margin-bottom: 5px !important;
    font-size: 12px !important;
    background: #f9fafb !important;
    border: 1px solid #e5e7eb !important;
}
.ngraph-edge .edge-src   { font-weight: 700 !important; color: #1d4ed8 !important; }
.ngraph-edge .edge-tgt   { font-weight: 700 !important; color: #15803d !important; }
.ngraph-edge .edge-arrow { color: #9ca3af !important; }
.edge-weight {
    margin-left: auto !important;
    font-size: 10px !important;
    font-weight: 700 !important;
    padding: 1px 7px !important;
    border-radius: 99px !important;
    text-transform: uppercase !important;
}
.edge-weight.strong { background: #dcfce7 !important; color: #166534 !important; }
.edge-weight.weak   { background: #fef9c3 !important; color: #854d0e !important; }
.ngraph-gap-row {
    display: flex !important;
    align-items: center !important;
    gap: 8px !important;
    padding: 5px 8px !important;
    border-radius: 6px !important;
    margin-bottom: 5px !important;
    font-size: 12px !important;
    background: #fff7ed !important;
    border: 1px solid #fed7aa !important;
    color: #7c2d12 !important;
}
.ngraph-gap-row .gap-id { font-weight: 700 !important; color: #c2410c !important; }

/* ── pending AI analysis placeholder ───────────────────────── */
.llm-pending {
    margin-top: 12px !important;
    padding: 10px 14px !important;
    border-radius: 10px !important;
    background: #f8fafc !important;
    border: 1px dashed #cbd5e1 !important;
    font-size: 12px !important;
    color: #6b7280 !important;
    display: flex !important;
    align-items: center !important;
    gap: 8px !important;
}
.llm-pending-spinner {
    display: inline-block !important;
    animation: llm-pending-pulse 1.4s ease-in-out infinite !important;
}
@keyframes llm-pending-pulse {
    0%, 100% { opacity: 0.35; }
    50%      { opacity: 1; }
}
@media (prefers-reduced-motion: reduce) {
    .llm-pending-spinner { animation: none !important; }
}

/* ── v2: badges, summary boxes, cited-patent table ─────────── */
.result-rank {
    font-weight: 700 !important;
    color: #0b1220 !important;
    margin-right: 6px !important;
}
.badges { display: flex !important; flex-wrap: wrap !important; gap: 6px !important; margin: 2px 0 8px 0 !important; }
.badge {
    display: inline-block !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    padding: 2px 9px !important;
    border-radius: 999px !important;
    border: 1px solid transparent !important;
    line-height: 1.6 !important;
}
.badge.section    { background: #f3f5f8 !important; color: #374151 !important; border-color: #e3e8ef !important; }
.badge.examiner   { background: #dbeafe !important; color: #1e3a8a !important; border-color: #93c5fd !important; }
.badge.applicant  { background: #ede9fe !important; color: #4c1d95 !important; border-color: #c4b5fd !important; }
.badge.both       { background: #ccfbf1 !important; color: #134e4a !important; border-color: #5eead4 !important; }
.badge.own        { background: #f3f4f6 !important; color: #374151 !important; border-color: #d1d5db !important; }
.badge.competitor { background: #ffedd5 !important; color: #7c2d12 !important; border-color: #fdba74 !important; }
.badge.engine     { background: #ffffff !important; color: #4b5b71 !important; border-color: #e3e8ef !important; font-weight: 500 !important; }
.result-meta { font-size: 12px !important; color: #4b5b71 !important; margin: -6px 0 8px 0 !important; }
.summary-box {
    border: 1px solid #e3e8ef !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    margin: 4px 0 16px 0 !important;
    background: #f8fafc !important;
    font-size: 14px !important;
    line-height: 1.6 !important;
    color: #1f2937 !important;
}
.summary-box h4 { margin: 0 0 6px 0 !important; font-size: 15px !important; color: #0b1220 !important; }
.cited-table { width: 100% !important; border-collapse: collapse !important; font-size: 12.5px !important; margin-top: 8px !important; }
.cited-table th, .cited-table td { text-align: left !important; padding: 5px 6px !important; border-bottom: 1px solid #e3e8ef !important; vertical-align: top !important; }
.cited-table th { color: #4b5b71 !important; font-weight: 600 !important; }
.muted { color: #6b7280 !important; }
.case-claim { font-size: 13px !important; line-height: 1.6 !important; color: #1f2937 !important; white-space: pre-wrap !important; }
"""


# ── Service (built once, shared) ──────────────────────────────────────
_SERVICE: SearchService | None = None


def get_service() -> SearchService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = SearchService.from_config()
    return _SERVICE


# ── Rendering ─────────────────────────────────────────────────────────
def _esc(value) -> str:
    return html.escape(str(value or ""))


def _link(doc_id: str, url: str | None) -> str:
    if not url:
        return _esc(doc_id)
    return f'<a href="{_esc(url)}" target="_blank" rel="noreferrer noopener">{_esc(doc_id)} ↗</a>'


def _badge(text: str, kind: str) -> str:
    return f'<span class="badge {kind}">{_esc(text)}</span>'


def render_hit(hit, highlighted: list[str] | None = None, label=None, own: bool = False) -> str:
    """One result card. `label` = (source, same_applicant) for a cited patent
    in a real case; `own` = the hit has the visitor's own applicant name."""
    section = SECTION_NAMES.get(hit.passage_section, hit.passage_section)
    where = hit.passage_label if hit.passage_label.lower().startswith(section) else f"{hit.passage_label} ({section})"
    badges = [_badge(f"Best match: {where}", "section")]
    if label is not None:
        source, same = label
        badges.append(_badge("✓ " + SOURCE_NAMES.get(source, source), source))
        badges.append(_badge("Same applicant as the case" if same else "Competitor prior art", "own" if same else "competitor"))
    if own:
        badges.append(_badge("Your company's patent", "own"))
    engines = []
    if hit.dense_rank:
        engines.append(f"semantic #{hit.dense_rank}")
    if hit.keyword_rank:
        engines.append(f"keyword #{hit.keyword_rank}")
    if engines:
        badges.append(_badge("Found by " + " · ".join(engines), "engine"))

    year = str(hit.filing_date)[:4] if hit.filing_date else "?"
    passage = highlight_html(hit.passage_text, highlighted or [])
    return (
        '<div class="result-card">'
        f'<h3 class="result-title"><span class="result-rank">#{hit.rank}</span>{_esc(hit.title)}'
        f' <span class="result-id">({_link(hit.doc_id, hit.url)})</span></h3>'
        f'<div class="result-meta">{_esc(hit.assignees)} · filed {year} · {_esc(hit.cpc)}</div>'
        f'<div class="badges">{"".join(badges)}</div>'
        f'<p class="result-snippet">{passage}</p>'
        "</div>"
    )


def _highlights(service: SearchService, query: str, hits) -> list[list[str]]:
    return [service.explain(query, h.passage_text)["highlighted"] for h in hits]


def _analysis_choices(hits) -> list[str]:
    return [f"#{h.rank} {h.doc_id}: {h.title[:70]}" for h in hits]


# ── Search view ───────────────────────────────────────────────────────
def do_search(query: str, applicant: str):
    """Generator: results first, then the same results with highlighted evidence."""
    query = (query or "").strip()
    empty = gr.update(choices=[], value=None)
    if not query:
        yield "<p class='muted'>Paste a claim or describe an invention, then press Search.</p>", None, empty
        return
    service = get_service()
    out = service.search(query)
    own = [service.is_same_applicant(applicant, h) for h in out.hits]
    note = ""
    if applicant and applicant.strip():
        note = (f"<p class='muted'>{sum(own)} of the top {len(out.hits)} results have "
                f"“{_esc(applicant.strip())}” as applicant.</p>")
    state = {"query": query, "hits": out.hits}
    choices = gr.update(choices=_analysis_choices(out.hits), value=None)
    yield note + "\n".join(render_hit(h, own=o) for h, o in zip(out.hits, own)), state, choices
    marks = _highlights(service, query, out.hits)
    yield note + "\n".join(render_hit(h, m, own=o) for h, m, o in zip(out.hits, marks, own)), state, choices


def do_analyse(choice: str | None, state: dict | None) -> str:
    if not state or not choice:
        return "<p class='muted'>Run a search, then pick one result to analyse.</p>"
    service = get_service()
    hit = next((h for h in state["hits"] if choice.startswith(f"#{h.rank} ")), None)
    if hit is None:
        return "<p class='muted'>Pick one of the current results.</p>"
    if not service.llm_configured:
        return "<div class='llm-pending'>AI analysis is not available on this deployment (no LLM key configured).</div>"
    text = service.analyse(state["query"], hit.passage_text)
    if not text:
        return "<div class='llm-pending'>The AI service did not respond. The search results are unaffected; please try again later.</div>"
    return (f'<div class="result-card"><h3 class="result-title">AI analysis of #{hit.rank} '
            f'{_esc(hit.title)}</h3>{_render_llm_panel(text)}</div>')


# ── Real case view ────────────────────────────────────────────────────
def _case_label(case: dict) -> str:
    return f"{case['title'][:70]} · {case['assignees'][:40]} · {case['year']}"


def _case_summary(case: dict, cited, top_k: int) -> str:
    in_top = sum(1 for c in cited if c.rank and c.rank <= top_k)
    in_100 = sum(1 for c in cited if c.rank and c.rank <= 100)
    rows = []
    for c in cited:
        where = f"#{c.rank}" if c.rank else "not in the top 100"
        rows.append(
            f"<tr><td>{_link(c.doc_id, c.url)}</td><td>{_esc(c.title[:80])}</td>"
            f"<td>{_badge(SOURCE_NAMES[c.source].replace('Cited by ', ''), c.source)}</td>"
            f"<td>{_badge('same applicant' if c.same_applicant else 'competitor', 'own' if c.same_applicant else 'competitor')}</td>"
            f"<td>{where}</td></tr>"
        )
    return (
        '<div class="summary-box">'
        f"<h4>{_esc(case['title'])}</h4>"
        f"<div class='muted'>{_esc(case['assignees'])} · priority {case['year']} · {_link(case['id'], case.get('url'))}</div>"
        f"<p>The examiner and the applicant cited <b>{len(cited)}</b> patents that are in this corpus. "
        f"This search finds <b>{in_top}</b> of them in the top {top_k} and <b>{in_100}</b> in the top 100.</p>"
        "<details><summary>Query: the first claim as filed</summary>"
        f"<p class='case-claim'>{_esc(case['query'])}</p></details>"
        "<table class='cited-table'><tr><th>Cited patent</th><th>Title</th><th>Cited by</th>"
        "<th>Applicant</th><th>Rank in this search</th></tr>" + "".join(rows) + "</table>"
        "</div>"
    )


def run_case(case_label: str | None):
    empty = gr.update(choices=[], value=None)
    if not case_label:
        yield "<p class='muted'>Choose a case above.</p>", "", None, empty
        return
    service = get_service()
    case = next((c for c in service.real_cases() if _case_label(c) == case_label), None)
    if case is None:
        yield "<p class='muted'>Case not found.</p>", "", None, empty
        return
    out = service.search(case["query"])
    cited = service.cited_patents(case["id"], out.ranking)
    labels = {c.doc_id: (c.source, c.same_applicant) for c in cited}
    summary = _case_summary(case, cited, len(out.hits))
    state = {"query": case["query"], "hits": out.hits}
    choices = gr.update(choices=_analysis_choices(out.hits), value=None)
    yield summary, "\n".join(render_hit(h, label=labels.get(h.doc_id)) for h in out.hits), state, choices
    marks = _highlights(service, case["query"], out.hits)
    yield summary, "\n".join(render_hit(h, m, label=labels.get(h.doc_id)) for h, m in zip(out.hits, marks)), state, choices


# ── Layout ────────────────────────────────────────────────────────────
INTRO = (
    "# Patent Prior-Art Explorer\n"
    "Prior-art search over **17,622 granted US patents in AI and machine learning** "
    "(CPC G06N, filed 2012–2021). Paste a claim, and see which patents match, "
    "**which part** of each patent matched (a claim or the abstract), and the "
    "highlighted evidence. Under *Try a real case* you can check the search on real "
    "applications against the prior art their examiners and applicants actually cited.\n\n"
    "Built by [Renukswamy Chikkamath](https://renukswamy.com) (Hochschule München) as part "
    "of his PhD research on AI for patent retrieval. A research demo: not legal advice, and "
    "not a complete search."
)


def build_app() -> gr.Blocks:
    service = get_service()   # load the corpus and models at startup, not on the first search
    service.warm_up()
    cases = service.real_cases()

    with gr.Blocks(title="Patent Prior-Art Explorer") as demo:
        gr.Markdown(INTRO)

        with gr.Tab("Search"):
            search_state = gr.State(None)
            query_box = gr.Textbox(label="Patent claim or invention description", lines=6,
                                   placeholder="A method comprising: ...")
            applicant_box = gr.Textbox(label="Your company (optional): marks your own patents in the results",
                                       placeholder="e.g. IBM")
            search_button = gr.Button("Search", variant="primary")
            gr.Examples(examples=EXAMPLE_CLAIMS, inputs=query_box, label="Example claims")
            results_html = gr.HTML()
            with gr.Accordion("AI analysis of one result (optional)", open=False):
                pick = gr.Dropdown(label="Result", choices=[])
                analyse_button = gr.Button("Analyse with AI")
                analysis_html = gr.HTML()

            search_button.click(do_search, [query_box, applicant_box], [results_html, search_state, pick])
            query_box.submit(do_search, [query_box, applicant_box], [results_html, search_state, pick])
            analyse_button.click(do_analyse, [pick, search_state], analysis_html)

        with gr.Tab("Try a real case"):
            gr.Markdown(
                "Each case is a real US application filed in 2022 or later. The query is its "
                "first claim as filed, and the search runs live. Patents that the **examiner** "
                "or the **applicant** cited are marked in the results, together with whether "
                "they belong to the same applicant or to a competitor. The cases include good "
                "and poor results."
            )
            case_state = gr.State(None)
            case_pick = gr.Dropdown(label="Case", choices=[_case_label(c) for c in cases])
            case_button = gr.Button("Run this case", variant="primary")
            case_summary = gr.HTML()
            case_results = gr.HTML()
            with gr.Accordion("AI analysis of one result (optional)", open=False):
                case_result_pick = gr.Dropdown(label="Result", choices=[])
                case_analyse_button = gr.Button("Analyse with AI")
                case_analysis = gr.HTML()

            case_button.click(run_case, case_pick, [case_summary, case_results, case_state, case_result_pick])
            case_analyse_button.click(do_analyse, [case_result_pick, case_state], case_analysis)

        with gr.Tab("How it was tested"):
            text = HOW_IT_WAS_TESTED.read_text(encoding="utf-8") if HOW_IT_WAS_TESTED.exists() else ""
            gr.Markdown(text)

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(css=CUSTOM_CSS)
