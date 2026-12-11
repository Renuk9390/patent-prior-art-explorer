from patentsearch.explain.novelty_graph import parse_novelty_graph

PLAIN = """MATCHING CONCEPTS:
- x

NOVELTY GAP GRAPH

GRAPH NODES

CLAIM:
C1: training a model
C2: removing mislabelled samples

EVIDENCE:
E1: the model is trained on labelled data

GRAPH EDGES
C1 -> E1 (strong)

GRAPH GAPS
C2 -> NONE
"""

MARKDOWN = """**MATCHING CONCEPTS:**
- x

### NOVELTY GAP GRAPH

**GRAPH NODES**

**CLAIM nodes:**
- **C1**: training a model
- C2: removing mislabelled samples

**EVIDENCE:**
- E1: the model is trained on labelled data

**GRAPH EDGES:**
- C1 → E1 [strong]

**GRAPH GAPS:**
- C2 -> NONE
"""


def check(text):
    g = parse_novelty_graph(text)
    assert g["claims"] == {"C1": "training a model", "C2": "removing mislabelled samples"}
    assert g["evidence"] == {"E1": "the model is trained on labelled data"}
    assert g["edges"] == [("C1", "E1", "strong")]
    assert g["gaps"] == ["C2"]


def test_plain_format():
    check(PLAIN)


def test_markdown_from_chat_models():
    check(MARKDOWN)


def test_missing_graph_gives_empty_result():
    g = parse_novelty_graph("MATCHING CONCEPTS:\n- x\nRELEVANCE:\ntext")
    assert g == {"claims": {}, "evidence": {}, "edges": [], "gaps": []}
