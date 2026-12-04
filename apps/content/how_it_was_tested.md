## How the search works

1. **Semantic search.** Every patent is split into passages: the abstract, each independent claim, and the dependent claims in groups of about 200 words. All 178,786 passages are embedded once with [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B). Your query is embedded with the same model, and each patent is scored by its **best passage**.
2. **Keyword search.** BM25 over the abstract and all claims of each patent.
3. **Fusion.** The two rankings are combined by reciprocal rank fusion. The result card shows where each patent was found ("semantic #3 · keyword #12").
4. **Evidence.** The best passage of each result is shown with the clauses closest to your query highlighted (a small local model, no external service).
5. **AI analysis (optional).** Only when you ask for it, an open LLM compares your query with one result and draws a Novelty Gap Graph.

## How it was tested

The demo is built on the **G06N Prior-Art Benchmark**:

- **Corpus:** 17,622 granted US patents with a main CPC code in G06N, filed 2012–2021, one per family
- **Queries:** 3,643 US applications with a priority date of 2022 or later; the query is the first independent claim as filed
- **Relevance:** the corpus patents each application's family cites, 13,499 pairs, each labelled by **who cited it** (examiner or applicant) and whether it belongs to the **same applicant** or a competitor

BM25 and four embedding models (two of them trained for patents) were compared with the standard patent retrieval measures (Recall, MAP, nDCG, PRES) and a reading-effort measure: how many patents a user must read to find 80% of the cited prior art. The combination used here was chosen from these results.

Method, labelling rules and code: [benchmark documentation on GitHub](https://github.com/Renuk9390/patent-prior-art-explorer/tree/main/benchmark).

## Limits

- US patents in one field (G06N) only; no non-patent literature, no other offices.
- Citations are an incomplete list of relevant prior art, so a result that was never cited may still be relevant.
- The demo supports a searcher. It is not a complete prior-art search and not legal advice.
