# How the relevance labels are made

Code: `src/patentsearch/eval/qrels.py` (tested in `tests/test_eval.py`),
used in notebook 05.

## 1. Relevance at family level

A corpus patent *d* is **relevant** to a query *q* if any publication in
the family of *q* cites any publication in the family of *d*.

- Families are the simple families (`family_id`) of Google Patents.
- Family level avoids counting the same invention twice (for example an
  application and its grant) and collects citations from all publications
  of the query family, not only the query document itself.
- Only citations to patent documents are used; non-patent literature has
  no corpus document to point to.

## 2. Citation source: examiner or applicant

Every citation in Google Patents has an origin code (field
`citation.category`). The codes follow the Espacenet citation-origin
definitions:

| Code | Meaning | Used as |
|---|---|---|
| `SEA` | Search report: citation introduced during the search | examiner |
| `APP` | Applicant: citation introduced by the applicant | applicant |
| `PRS` | Pre-search citation (US applications only) | not used |
| `EXA`, `ISR`, `SUP`, `CH2` and others | Other examination or search stages | not used |

For one (query family, cited family) pair there can be several citations
with different codes. All codes of the pair are collected (a code field
can also hold several comma-separated codes), and the pair gets one label:

| Codes present | Label |
|---|---|
| `SEA` and `APP` | `both` |
| `SEA`, no `APP` | `examiner` |
| `APP`, no `SEA` | `applicant` |
| neither | `other` → removed |

Pairs labelled `other` (for example only `PRS`) are dropped from the
benchmark; this concerned very few pairs.

In the analyses, **examiner-only** means label `examiner` and
**applicant-only** means label `applicant`. Pairs labelled `both` count
as relevant in the main evaluation but belong to neither subset.

Notes:

- In the US, the applicant lists known prior art in an information
  disclosure statement. Documents that an examiner found in a related
  application and that the applicant then listed appear as applicant
  citations.
- The origin codes were not checked by hand.

## 3. Same applicant

A pair is marked `same_applicant = True` if the query and the cited
patent share at least one applicant after normalisation
(`normalize_assignee`, `same_applicant`):

1. Applicant names come from `assignee_harmonized` in Google Patents.
2. Each name is lower-cased, punctuation is removed, and common legal
   forms are dropped (`inc`, `corp`, `llc`, `ltd`, `gmbh`, `ag`, `kk`,
   `kabushiki kaisha`, ... — full list in the code).
   Example: `IBM Corp.` → `ibm`.
3. Two documents have the same applicant if their sets of normalised
   names overlap.

Limits: subsidiaries, acquisitions and renamed companies are not linked
(for example a parent company and its subsidiary count as different
applicants), so some same-applicant pairs are missed. Individual inventors
listed as applicants are compared by name in the same way.

## 4. Fields in the label file (`qrels.parquet`)

| Field | Type | Meaning |
|---|---|---|
| `query_id` | string | Publication number of the query document, e.g. `US-12650882-B1` |
| `doc_id` | string | Publication number of the relevant corpus patent |
| `source` | string | `examiner`, `applicant` or `both` |
| `same_applicant` | bool | Query and cited patent share a normalised applicant name |

Every query has at least 2 relevant corpus patents.
