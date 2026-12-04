# G06N Prior-Art Benchmark

A prior-art search benchmark built only from public data. Every relevance
label says **who cited the document** (examiner or applicant) and whether
the cited patent belongs to the **same applicant** as the query.

| | |
|---|---|
| Corpus | 17,622 granted US patents, main CPC code in G06N, filed 2012–2021, one per family |
| Passages | 178,786 (abstract, each independent claim, dependent claims in groups of about 200 words) |
| Queries | 3,643 US applications with priority date 2022 or later; query = first independent claim as filed |
| Relevance labels | 13,499 (query, cited corpus patent) pairs: 9,079 examiner-only, 4,123 applicant-only, 297 both |
| Same applicant | 1,350 pairs (10.0%) have the same applicant as the query |
| Source | [Google Patents Public Data](https://console.cloud.google.com/marketplace/product/google_patents_public_datasets/google-patents-public-data) on BigQuery (CC BY 4.0) |

- [`LABELLING.md`](LABELLING.md): how relevance, citation source and same-applicant labels are made
- [`DATASHEET.md`](DATASHEET.md): what is in the data, known biases, licence, intended use
- Data download: Hugging Face Hub (link added at release)
- Paper: link added at release

## Why this benchmark

Prior-art search tools are usually tested with patent citations as
relevance labels, and all citations count the same. For a searcher they
are not the same:

- **Examiner vs applicant.** Examiner citations come from the search
  report and are usually close to the claims. Applicant citations come
  from the applicant's disclosure and include more background and more of
  the applicant's own earlier work.
- **Own patents vs competitors.** An applicant usually knows its own
  earlier patents. The prior art that matters for patentability and
  freedom-to-operate is mostly from other companies.

With both labels on every pair, a system can be scored on each kind of
prior art separately.

## How it was built

Everything runs in free Google Colab notebooks with a free BigQuery
sandbox (1 TB of queries per month). Every BigQuery query is dry-run
first and only runs below a fixed size limit, so nothing can be charged
by mistake. Outputs are saved to Google Drive as Parquet files.

| Step | Notebook | What it does | BigQuery |
|---|---|---|---|
| 1 | [`01_explore_g06n`](../notebooks/01_explore_g06n.ipynb) | Reads metadata (dates, kind, CPC codes) of all US documents with a G06N code filed 2010 or later, and the citation lists of those filed 2020 or later (with the citation origin code). | 2 queries, limits 150 GB and 250 GB |
| 2 | [`02_choose_scope`](../notebooks/02_choose_scope.ipynb) | Compares candidate scopes by corpus size and number of possible test cases. Chosen: granted US patents, **main** CPC code in G06N, filed 2012–2021. | none |
| 3 | [`03_extract_corpus`](../notebooks/03_extract_corpus.ipynb) | Keeps one granted patent per family and extracts title, abstract, claims and harmonised applicant names in one query. (Its first test set was replaced in step 5.) | 1 query, about 375 GB |
| 4 | [`04_build_passages`](../notebooks/04_build_passages.ipynb) | Splits each patent into passages with the tested code in `src/patentsearch/ingest/patents.py`. | none |
| 5 | [`05_build_testset`](../notebooks/05_build_testset.ipynb) | Builds the final query set and relevance labels (see below) and extracts the query claims. | 1 query, 148.8 GB |
| 6 | [`06_benchmark`](../notebooks/06_benchmark.ipynb) | Runs BM25 and four embedding models, saves the top 100 per query and the per-query metrics. Needs a T4 GPU. | none |
| 7 | [`07_analysis`](../notebooks/07_analysis.ipynb) | Significance tests, examiner vs applicant, word overlap, regression, same-applicant checks, index ablation, rank fusion, CPU speed. | none |
| 8 | [`08_export_dataset`](../notebooks/08_export_dataset.ipynb) | Checks the final files and uploads them to a Hugging Face dataset. | none |

### Corpus

- US granted patents (kind B1/B2) whose **first (main) CPC code** starts with G06N
- Filing date 2012-01-01 to 2021-12-31
- One patent per simple family
- Text: English title, abstract and claims; applicant names from `assignee_harmonized`

### Passages

Built by `build_passages` in `src/patentsearch/ingest/patents.py`:

- the abstract
- each independent claim
- the dependent claims, grouped in claim order to about 200 words ("Claims 2–5")
- any passage over 250 words is split again

Each passage keeps its section (`abstract`, `independent_claim`,
`dependent_claims`), so a system can show where the evidence is. Patents
are ranked by their best passage (MaxP).

### Queries

- Every patent family with a priority date of 2022 or later, outside the
  corpus, whose publications cite **at least 2 corpus patents** (any
  citation source, no sampling)
- One query document per family: the pre-grant publication (A1), or the
  granted patent (B1) where no A1 exists
- Query text: the **first independent claim as filed**
  (`first_independent_claim` in `src/patentsearch/ingest/patents.py`)
- Because every corpus patent was filed before 2022 and every query has
  a 2022+ priority date, all corpus patents are possible prior art and
  there is no time leakage

An earlier query set required at least 2 **examiner** citations. That
made examiner citations over-represented, so it was replaced by the rule
above, which has no preference for either source.

### Relevance labels

See [`LABELLING.md`](LABELLING.md). In short: a corpus patent is relevant
to a query if any publication of the query's family cites any
publication of the patent's family. Each pair gets a source label
(`examiner`, `applicant`, `both`) from the citation origin codes, and a
`same_applicant` flag from normalised applicant names.

## Evaluation

Code in `src/patentsearch/eval/`, all covered by tests in `tests/`:

| File | Contents |
|---|---|
| `metrics.py` | Recall@k, Precision@k, reciprocal rank, average precision, nDCG@k, PRES (Magdy & Jones, 2010), effort to reach a recall target |
| `qrels.py` | Citation source from origin codes, applicant name normalisation, building the relevance labels |
| `benchmark.py` | MaxP aggregation, per-query evaluation including per-source and per-applicant subsets, summaries |
| `stats.py` | Paired bootstrap confidence intervals, Holm correction, reciprocal rank fusion, word overlap measures |

Each system returns 100 patents per query. Metrics: Recall@10/50/100,
MAP@100, nDCG@10, MRR, PRES@100 and **effort@80** (patents to read until
80% of the cited patents are found, within the top 100). Systems are
compared on paired per-query values (Wilcoxon signed-rank test, paired
bootstrap 95% CIs with 10,000 resamples, Holm correction).

### Systems evaluated

| System | Model | Licence |
|---|---|---|
| BM25 (document), BM25 (passages) | [bm25s](https://github.com/xhluca/bm25s), English stop words, Snowball stemming | MIT |
| bge-small | `BAAI/bge-small-en-v1.5` | MIT |
| PaECTER | `mpi-inno-comp/paecter` | Apache 2.0 |
| patembed-base | `datalyes/patembed-base` | non-commercial |
| Qwen3-Embedding-0.6B | `Qwen/Qwen3-Embedding-0.6B` | Apache 2.0 |

Embedding settings (prompts, 512-token limit, batch sizes) are in the
`MODELS` cell of notebook 06.

## Reproduce

1. Create a Google Cloud project with the free BigQuery sandbox and put
   its ID in `PROJECT_ID` in notebooks 01, 03 and 05.
2. Run notebooks 01 → 07 in Google Colab, in order. Each notebook clones
   this repository (branch set in its first cell) and saves its outputs
   to `MyDrive/patent-search`.
3. Notebook 06 needs a GPU runtime (Colab's free T4 is enough); the
   others run on CPU.

Or skip steps 1–5 and download the finished files from the Hugging Face
Hub (link added at release).

## Citation

If you use the benchmark, please cite the paper (reference added at
release) and the data source, Google Patents Public Data.
