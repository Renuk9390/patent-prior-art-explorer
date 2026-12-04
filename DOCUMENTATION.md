# Patent Prior-Art Explorer: Technical Documentation

## What this is

Prior-art search over 17,622 granted US patents in AI and machine
learning (CPC G06N, filed 2012–2021), built on the G06N Prior-Art
Benchmark (`benchmark/`), with views that let a visitor check the results
on real cases.

## Pipeline

```
start-up:  Hugging Face dataset → patents, passages, passage embeddings,
           benchmark queries and labels → BM25 index over whole patents
search:    claim → Qwen3 query embedding → passage scores → best passage per patent ─┐
           claim → BM25 ──────────────────────────────────────────────────────────────┴→ RRF
           → top 10 → matched passage + highlighted clauses + badges
on demand: one result → LLM analysis + Novelty Gap Graph
```

Each stage is its own module in the `patentsearch` package under `src/`:

| Stage | File | What it does |
|---|---|---|
| Settings | `config/demo.yaml`, `src/patentsearch/config.py` | Dataset, models, fusion, number of results, LLM, real cases. Another deployment points `PATENTSEARCH_CONFIG` at its own file. |
| Corpus | `src/patentsearch/corpus.py` | Loads the benchmark files from a Hugging Face dataset (or a local folder), groups passages by patent and keeps the embeddings aligned. |
| Semantic search | `src/patentsearch/retrievers/dense.py` | Exact search over all passage embeddings (one matrix product), best passage per patent (MaxP). |
| Keyword search | `src/patentsearch/retrievers/bm25.py` | BM25 over abstract and claims of each patent (bm25s, stemming, stop words). |
| Fusion | `src/patentsearch/retrievers/fusion.py` | Reciprocal rank fusion of the two rankings. |
| Embeddings | `src/patentsearch/embedders/sentence_transformer.py` | Any sentence-transformers model with a query instruction; float32 on CPU. |
| Evidence | `src/patentsearch/explain/highlight.py` | Splits the matched passage into sentences and claim clauses and highlights those closest to the query (local model, no API). |
| Applicant matching | `src/patentsearch/eval/qrels.py` | Name normalisation used for the "your company" and "same applicant / competitor" badges, the same rules as in the benchmark. |
| LLM analysis | `src/patentsearch/llm/groq.py`, `apps/llm_render.py` | Optional structured analysis and Novelty Gap Graph for one result, via a free Groq-hosted model; returns nothing instead of failing. |
| Search service | `src/patentsearch/service.py` | `SearchService`, the only thing the UI calls: search, real cases, cited patents, highlighting, analysis. |
| Interface | `apps/gradio_app.py`, `apps/content/` | Three tabs: Search, Try a real case, How it was tested. |
| Evaluation | `src/patentsearch/eval/` | Metrics, labels and statistics of the benchmark (see `benchmark/README.md`). |

## Why these choices

- **Qwen3-Embedding-0.6B + BM25.** Chosen from the benchmark results
  (published with the paper): a small model under an open licence
  (Apache 2.0) that runs on a free CPU Space, fused with keyword search.
  The patent model patembed-base was not considered for the demo because
  its licence is non-commercial.
- **Passages, not whole patents.** The query is a claim, so the corpus
  claims are indexed as well as the abstracts. Showing the best passage
  tells the user where to look.
- **Precomputed passage embeddings.** Encoding 178,786 passages takes
  hours on a CPU but minutes on a free GPU; the Space only encodes the
  query.
- **Exact search with NumPy.** At this size one matrix product is fast
  enough and needs no index library. For millions of passages,
  `retrievers/dense.py` is the one place to switch to an approximate
  index (FAISS, Qdrant).
- **Real cases with marked citations.** A demo that only shows good
  results proves little. The real cases show, on applications the visitor
  can look up, which cited patents the engine finds and which it misses.
- **LLM only on request.** The LLM is the slowest and least reliable
  part, and its output must be checked; it runs only for the result the
  user picks.

## Running elsewhere

The same code serves another corpus if it is given the same files
(patents, passages, embeddings) in a Hugging Face dataset or folder,
for example an IP firm's own collection on its own server, with its own
`config/*.yaml`.

## Future direction: the Novelty Gap Explorer

This pipeline is intentionally built so that a more ambitious system —
claim decomposition, claim-to-evidence alignment via natural language
inference, and automated gap detection — could be layered on top
later without rearchitecting anything here. That system needs a
capable LLM for claim decomposition and an NLI model for alignment,
each adding real cost, latency, and failure surface, which is why it's
treated as a deliberate **Phase 2** rather than built into this first
release.

## Deploying

See `README.md` in this folder for local development and Hugging Face
Space deployment instructions, including how to (optionally) configure
the `GROQ_API_KEY` secret for the LLM explanation layer.

## Change log

### November 2026: Groq models replaced
Groq retired the earlier models: it shut down both llama-3.1-8b-instant and llama-3.3-70b-versatile on 16 August 2026, which caused model_not_found errors and stopped the AI analysis. The API key and the app code were fine.

Groq’s official replacements are openai/gpt-oss-20b (the fast one) and openai/gpt-oss-120b. The LLM code was changed (then `pipeline/explain.py`, now `src/patentsearch/llm/groq.py`) in three ways:

New models: it now uses openai/gpt-oss-20b first, then openai/gpt-oss-120b.
Reasoning settings: these models do hidden “thinking” that uses up tokens, so I set reasoning effort to low and raised the token limit from 700 to 1500. Otherwise the answer could be cut off or come back empty.
Self-healing: if both models fail, the code asks Groq which models the key can use and tries those. This keeps the demo from breaking again the next time Groq retires a model.