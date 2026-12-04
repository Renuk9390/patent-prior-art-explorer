---
title: Patent Prior-Art Explorer
emoji: 🔍
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: "6.16.0"
app_file: app.py
pinned: false
license: mit
---

# Patent Prior-Art Explorer

Prior-art search over **17,622 granted US patents in AI and machine
learning** (CPC G06N, filed 2012–2021), built by
[Renukswamy Chikkamath](https://renukswamy.com) as part of his PhD
research on AI for patent retrieval at Hochschule München.

Paste a claim and see which patents match, **which part** of each patent
matched (an independent claim, dependent claims or the abstract), and the
highlighted evidence. Under **Try a real case**, the search runs on real
2022+ applications, and the patents their **examiners** and **applicants**
actually cited are marked in the results, together with whether they
belong to the same applicant or to a competitor.

## How it works

```
claim ─┬─ Qwen3-Embedding-0.6B → best passage per patent (178,786 passages) ─┐
       └─ BM25 over abstract + claims of each patent ─────────────────────────┴─ reciprocal rank fusion
             → top 10 with matched passage, highlighted clauses, badges
             → (on request) LLM analysis and Novelty Gap Graph of one result
```

- **Corpus and index:** the files of the G06N Prior-Art Benchmark
  (below), downloaded from a Hugging Face dataset at start-up. Passage
  embeddings are precomputed, so only the query is embedded live
  (about 3–4 s on a free 2-CPU Space).
- **Semantic search:** `Qwen/Qwen3-Embedding-0.6B` (Apache 2.0) with a
  claim-search instruction; each patent is scored by its best passage.
- **Keyword search:** BM25 ([bm25s](https://github.com/xhluca/bm25s)) with
  stemming, over the whole patent.
- **Fusion:** reciprocal rank fusion (k = 60) of the two top-100 lists.
- **Evidence:** the clauses of the best passage closest to the query are
  highlighted with a small local model (`BAAI/bge-small-en-v1.5`).
- **AI analysis (optional):** only when asked, for one result, via a
  free Groq-hosted open model (needs a `GROQ_API_KEY` secret).

All settings are in `config/demo.yaml`; another deployment points the
`PATENTSEARCH_CONFIG` environment variable at its own file. See
`DOCUMENTATION.md` for the architecture.

## Benchmark for prior-art search

This repository also contains an open benchmark for patent prior-art
search, built from Google Patents Public Data: 17,622 granted US patents
in CPC G06N (machine learning and AI) as the corpus, and 3,643 later US
applications as queries. Every relevance label records **who cited the
document** (examiner or applicant) and whether it belongs to the **same
applicant** as the query.

- [`benchmark/README.md`](benchmark/README.md): how the benchmark was
  built, step by step, with the notebooks
- [`benchmark/LABELLING.md`](benchmark/LABELLING.md): how the labels are made
- [`benchmark/DATASHEET.md`](benchmark/DATASHEET.md): contents, limits, licence
- Evaluation code: `src/patentsearch/eval/` (metrics, labels, statistics)

## Local development

```bash
pip install -r requirements.txt gradio
export PATENTSEARCH_DATASET=<hf-user>/g06n-prior-art-benchmark   # or PATENTSEARCH_DATA_DIR=<folder>
export HF_TOKEN=...            # only while the dataset is private
python app.py
```

Then open the local URL Gradio prints (typically `http://127.0.0.1:7860`).
