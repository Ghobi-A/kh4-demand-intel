# Current-tree release review

The review tree retains aggregate empirical NLP findings and statistical comparisons,
a forecast demonstration based on a private class-stratified sample, and a simulated
marketing mix experiment. The scoring dashboard and CI use independently authored
synthetic fixtures for software testing and demonstration. Fixture metrics carry no
empirical interpretation.

Original comments, source identifiers, permalinks, row-level predictions and
error records, annotation queues, split manifests and a dashboard screenshot
were removed from the review tree. The public data-quality audit and evaluation
reports retain counts, comparisons and methodological details. The seed-list example
contains only column headers. The MIT copyright attribution is retained.

Historical commits pre-date sanitisation and remain accessible where applicable,
including through public GitHub history, branches, and old PRs. The public
`main` branch at the start of this review still contained the removed material.
No history, branch or visibility changes are part of this pass.

## Reproduce from a clean checkout

```bash
python -m pip install -e '.[ml,app,dev,forecast,api]'
ruff check src/ tests/ scripts/ app.py
pytest -m 'not pymc_smoke'
streamlit run app.py
uvicorn src.api:app
```

Live Inference discloses its rule fallback when a compatible model and the private
labelled corpus are unavailable. The forecast and scenario panels use retained
weekly aggregates and run-stamped posterior draws. The signed-out Streamlit Cloud
URL redirected to authentication on 2026-12-07. That deployment is separate from the
local app verified on this branch.

To exercise model fitting and saved-prediction replay with authored software fixtures,
use the commands in `.github/workflows/ci.yml`. The CI reports write to temporary directories and its trained model is kept in the
ignored artefact directory of the CI checkout. To exercise forecasting baselines from retained aggregates, run

```bash
python scripts/run_forecasting.py --demo --no-bayesian \
  --input data/demo/weekly_demand_signals_demo.csv --report-dir /tmp/kh4-forecast-smoke
```

The original empirical NLP refits require the exact private audit snapshot
(`KH4_AUDIT_PATH`), with matching out-of-fold predictions for replay and the
original encoder for the MiniLM refit. The original temporal aggregation requires
the private 304-row extract and its probability provenance. The checked-in weekly
aggregate supports downstream forecasting, while source-to-aggregate regeneration
requires those private inputs. Full-data forecasting requires the canonical signals
and collection manifest. Regenerate private exports in a private workspace.

The four empirical corpus, split and rule checks skip without an authorised
audit corpus. The synthetic CI corpus is separate. Synthetic marketing data can
be regenerated with `python -m src.mmm.synthetic`.
