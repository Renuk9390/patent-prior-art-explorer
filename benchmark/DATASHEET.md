# Datasheet: G06N Prior-Art Benchmark

Following the structure of "Datasheets for Datasets" (Gebru et al.), in
short form.

## Motivation

- **Purpose.** To evaluate prior-art search systems on real US patents,
  and to measure separately how well they find examiner-cited vs
  applicant-cited prior art, and the applicant's own vs other applicants'
  prior art.
- **Creators.** Renukswamy Chikkamath and Markus Endres, Hochschule
  München University of Applied Sciences.
- **Funding.** None; built with free tools (Google Colab, BigQuery sandbox).

## Composition

| File | Rows | Content |
|---|---|---|
| `patents.parquet` | 17,622 | Corpus patents: publication number, family, title, applicants, filing/priority/grant dates, main CPC code, all G06N codes, Google Patents URL |
| `passages.parquet` | 178,786 | Passage ID (`<publication_number>#<n>`), publication number, section (`abstract`, `independent_claim`, `dependent_claims`) and a readable label (e.g. "Claim 1", "Claims 2–5") |
| `queries.parquet` | 3,643 | Query documents: publication number, family, kind code, priority date, title, applicants, query text (first independent claim as filed), URL |
| `qrels.parquet` | 13,499 | Relevance labels with citation source and same-applicant flag (see `LABELLING.md`) |
| `runs/*.parquet` | 364,300 each | Top 100 patents per query for each evaluated system, with the section of the best-matching passage |

- **Language.** English.
- **Time range.** Corpus filed 2012–2021; queries with priority dates
  2022–2026 (2,197 from 2022, 1,056 from 2023, 343 from 2024, 46 from
  2025, 1 from 2026).
- **Largest applicants in the corpus.** IBM (2,150), Microsoft (532),
  Google (475), Samsung (452), Amazon (372).
- **Personal data.** Applicant and inventor names as published in patent
  documents. No other personal data.

## Collection

- **Source.** Google Patents Public Data on BigQuery
  (`patents-public-data.patents.publications`), queried in 2026.
- **Selection.** See `README.md`: corpus = granted US patents with a main
  CPC code in G06N filed 2012–2021, one per family; queries = all later
  US families citing at least 2 corpus patents.
- **Labels.** Derived automatically from citation data; no manual
  annotation.

## Known limitations and biases

1. **Incomplete relevance.** Citations are not a complete list of
   relevant documents. Relevant patents that nobody cited count as
   misses, so absolute scores are lower bounds.
2. **Scope.** US documents only; one CPC subclass (G06N); granted
   patents only in the corpus. Prior art outside G06N, from other
   offices, and non-patent literature is not in the corpus, so many
   citations of a query cannot be found.
3. **Origin codes.** Labels depend on the origin codes in Google
   Patents, which were not checked by hand. US applicant citations can
   include documents first found by an examiner in a related case.
4. **Applicant matching.** Name-based; subsidiaries and renamed
   companies are not linked.
5. **Concentration.** A few large applicants hold a large share of the
   corpus (IBM alone about 12%).
6. **Queries.** Only the first independent claim is used. Real searches
   use more information and are refined by the searcher.

## Intended use

- Evaluating and comparing retrieval systems for patent prior-art search
- Studying differences between examiner and applicant citations, and
  between same-applicant and competitor prior art

Not intended for legal decisions about patentability or infringement.

## Licence

The patent data comes from Google Patents Public Data, licensed under
CC BY 4.0. The benchmark files are released under **CC BY 4.0**; please
credit both this benchmark and Google Patents Public Data. The code in
this repository is under the MIT licence.

## Maintenance

Maintained by Renukswamy Chikkamath (renukswamy.chikkamath@hm.edu).
Corrections and questions: GitHub issues of this repository.
