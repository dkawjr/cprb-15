# Cancer Psychosocial Response Benchmark (CPRB-15)

CPRB-15 is a frozen, expert-rated benchmark of responses to 15 psychosocial
questions raised by people with cancer. It includes five response sources,
eight anonymized clinician raters, three rating dimensions, and a blinded
physician-authorship judgment.

This repository accompanies the manuscript, *A Blinded Multidisciplinary
Evaluation of AI Chatbot Responses to Cancer Patients' Psychosocial Questions*,
prepared for **Palliative & Supportive Care**.

## Release contents

- `data/benchmark_items.csv`: 75 question-response items with frozen text and
  response metadata.
- `data/benchmark_ratings.csv`: 1,260 metric-level ratings from 420
  response-level evaluations.
- `data/benchmark_blinding.csv`: 105 blinded physician-identification judgments.
- `code/validate_release.py`: structural and range checks.
- `code/reproduce_analysis.py`: principal models, sensitivity analyses, and
  descriptive results.
- `results/analysis_results.json`: machine-readable output from the analysis.
- `figures/`: manuscript figures generated from the frozen release.
- `CHECKSUMS.sha256`: SHA-256 manifest for the release files.

DeepSeek received only 21 response-level evaluations and is retained as an
exploratory track. The prespecified primary analysis contains 399 evaluations
of ChatGPT, Claude, Gemini, and physician responses.

## Reproduce

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python code/validate_release.py
python code/reproduce_analysis.py
```

The primary mixed model is intentionally implemented with one top-level group
and separate question and rater variance components. This is the statsmodels
parameterization for crossed random intercepts.

## Provenance and limitations

Chatbot responses were collected on May 17, 2026, in fresh sessions using the
standardized prompt described in the manuscript. Physician comparator responses
were written under the same length instruction. Raters and physician source
identifiers are anonymized in the public files.

CPRB-15 is a small, English-language, text-only benchmark. It does not establish
clinical equivalence, evaluate patient outcomes, or support autonomous clinical
use. Models change over time; later runs should record model name, version,
access date, prompt, and release-specific hashes without altering v1.0.0.

## License and citation

Code is licensed under MIT. The released data are licensed under CC BY 4.0; see
`DATA_LICENSE.md`. Citation metadata are provided in `CITATION.cff`.
