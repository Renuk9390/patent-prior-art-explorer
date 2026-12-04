---
license: cc-by-4.0
language:
  - en
task_categories:
  - text-retrieval
task_ids:
  - document-retrieval
tags:
  - patents
  - prior-art-search
  - patent-retrieval
  - examiner-citations
pretty_name: G06N Prior-Art Benchmark
size_categories:
  - 100K<n<1M
configs:
  - config_name: patents
    data_files: patents.parquet
  - config_name: passages
    data_files: passages.parquet
  - config_name: queries
    data_files: queries.parquet
  - config_name: qrels
    data_files: qrels.parquet
---

# G06N Prior-Art Benchmark

A prior-art search benchmark built from Google Patents Public Data. Every
relevance label records **who cited the document** (examiner or applicant)
and whether the cited patent belongs to the **same applicant** as the query.

| | |
|---|---|
| Corpus | 17,622 granted US patents, main CPC code in G06N, filed 2012–2021, one per family |
| Passages | 178,786: abstract, each independent claim, dependent claims in groups of about 200 words |
| Queries | 3,643 US applications with priority date 2022 or later; query = first independent claim as filed |
| Relevance labels | 13,499 pairs: 9,079 examiner-only, 4,123 applicant-only, 297 both; 1,350 same-applicant |

## Files

| File | Content |
|---|---|
| `patents.parquet` | Corpus patents: `publication_number`, `family_id`, `title`, `assignees`, `filing_date`, `priority_date`, `grant_date`, `first_cpc`, `g06n_codes`, `url` |
| `passages.parquet` | `passage_id`, `publication_number`, `section` (`abstract` / `independent_claim` / `dependent_claims`), `label` (e.g. "Claims 2-5"), `text` |
| `queries.parquet` | `publication_number`, `family_id`, `kind_code`, `priority_date`, `title`, `assignees`, `query`, `url` |
| `qrels.parquet` | `query_id`, `doc_id`, `source` (`examiner` / `applicant` / `both`), `same_applicant` |
| `runs/<system>.parquet` | Top 100 per query for six systems: `query_id`, `rank`, `doc_id`, `best_section` |
| `embeddings/qwen3-0.6b.npy` | Passage embeddings of `Qwen/Qwen3-Embedding-0.6B` (float16, L2-normalised, row order = `passages.parquet`) |

## Quick start

```python
from datasets import load_dataset

repo = "<user>/g06n-prior-art-benchmark"
passages = load_dataset(repo, "passages", split="train").to_pandas()
queries = load_dataset(repo, "queries", split="train").to_pandas()
qrels = load_dataset(repo, "qrels", split="train").to_pandas()
```

Rank the corpus patents for each query (for example by the best passage
score), keep the top 100, and score against `qrels`. The evaluation code
(Recall@k, nDCG, PRES, effort to 80% recall, significance tests) is in the
GitHub repository below.

## How it was built

Step-by-step recipe, labelling rules and datasheet:
<https://github.com/Renuk9390/patent-prior-art-explorer/tree/main/benchmark>

In short: relevance is at family level (any publication of the query
family cites any publication of the patent family). The citation origin
code `SEA` (search report) gives the examiner label and `APP` (applicant)
the applicant label; pairs with both codes are labelled `both`. Applicant
names are normalised (lower case, legal forms removed) to set the
same-applicant flag.

## Limitations

Citations are an incomplete list of relevant documents, so scores are
lower bounds. US documents and one CPC subclass only; non-patent literature
and prior art outside G06N are not in the corpus. Origin codes were not
checked by hand, and applicant matching does not link subsidiaries. Not
intended for legal decisions.

## Licence and credit

CC BY 4.0. The patent data comes from Google Patents Public Data (CC BY
4.0); please credit both. Code: MIT.

## Citation

Paper reference to be added.

Renukswamy Chikkamath and Markus Endres, Hochschule München University of
Applied Sciences.
