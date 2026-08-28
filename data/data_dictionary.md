# CPRB-15 data dictionary

## `benchmark_items.csv`

One row per question-response source pair (75 rows).

| Field | Meaning |
|---|---|
| `question_id` | Integer question identifier, 1-15 |
| `domain_code` | Psychosocial domain code, D1-D5 |
| `domain` | Full psychosocial domain label |
| `question_text` | Frozen benchmark question |
| `source` | Response source: ChatGPT, Claude, Gemini, DeepSeek, or Physician |
| `source_detail` | Frozen model/version metadata or anonymized physician identifier |
| `response_text` | Verbatim response shown to raters |
| `word_count` | Whitespace-delimited response word count |
| `flesch_kincaid_grade` | Flesch-Kincaid grade level calculated for the response |

## `benchmark_ratings.csv`

One row per question-source-metric-rater rating (1,260 rows).

| Field | Meaning |
|---|---|
| `question_id` | Integer question identifier, 1-15 |
| `source` | Response source |
| `metric` | Accuracy, Empathy, or Helpfulness |
| `rater` | Anonymized clinician identifier, Rater 1-Rater 8 |
| `score` | Integer rating from 1 (very poor) to 5 (excellent) |

## `benchmark_blinding.csv`

One row per question-rater authorship judgment (105 rows).

| Field | Meaning |
|---|---|
| `question_id` | Integer question identifier, 1-15 |
| `rater` | Anonymized clinician identifier |
| `correctly_identified_physician` | 1 if the physician response was correctly identified, otherwise 0 |

Blank response-rater combinations reflect the randomized assignment and are
structurally missing, not zero-valued observations. DeepSeek was intentionally
under-sampled and is exploratory in v1.0.0.
