# Full-data forecasting readiness

**Status: `ready_to_run`**

No forecasting result is reported until the canonical run completes. The committed reports/demo_forecasting/ results are a demo smoke run over a class-stratified sample and must not be quoted as measured.

## What exists

- Canonical signals (`data\processed\signals_scored.csv`): present, 22,159 rows
- Weekly table: present (status `full_dataset`)
- Full forecasting results: absent
- YouTube fetch manifest: present

## Commands

```bash
cp data/raw/youtube/video_seed_list.example.csv data/raw/youtube/video_seed_list.csv
python -m src.scraper_youtube --seed-list --max-results 100 --fetch-metadata
python -m src.scraper_reddit  # optional; see README section 17
python scripts/run_pipeline.py  # preprocess -> sentiment -> intent -> score
python scripts/check_full_data_readiness.py
python scripts/build_temporal_dataset.py --input data/processed/signals_scored.csv
python scripts/run_forecasting.py --chains 4 --save-posterior
python -m src.forecasting.sensitivity --report-dir reports/forecasting
```
