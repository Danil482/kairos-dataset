# Lab 1: reproduction

Author: Redkin Danil.

Final reports, comparison table and predictions are in [`submission/`](../submission/).
The experiment uses `split_811.json`: train + context posts for training, 409 targets
for validation and 409 for test. Model selection uses validation Macro-F1 only.
The `split` column in labels.csv belongs to the legacy 80/20 benchmark.

## Run

Run from the repository root. The existing external-drive dataset is the default;
pass `--data /path/to/release` to the experiment commands for another location.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lab1.lock.txt

# Reproduce the published baseline on the legacy split.
.venv/bin/python baseline.py --data '/Volumes/DEXP W500C/social media course/lab_1/data/downloaded'
.venv/bin/python evaluate.py --data '/Volumes/DEXP W500C/social media course/lab_1/data/downloaded' --predictions results/predictions/baseline.csv

# Run the predefined candidates on the official split.
.venv/bin/python -m unittest lab1.test_leakage
.venv/bin/python -m lab1.experiment --stage tabular
.venv/bin/python -m lab1.experiment --stage text
.venv/bin/python -m lab1.download_model
.venv/bin/python -m lab1.embed --device mps  # use cpu if MPS is unavailable
.venv/bin/python -m lab1.experiment --stage embedding
.venv/bin/python -m lab1.experiment --stage select
.venv/bin/python -m lab1.finalize
```

Run stages sequentially. All generated files stay under ignored `results/lab1/`;
the code blocks further model selection after final test evaluation. Use a fresh
checkout without those generated files for an independent reproduction.

TF-IDF, scaling and imputation fit train only. New history features use strictly
earlier posts and exclude current-post engagement. MiniLM runs locally with frozen
weights; only public model weights are downloaded. Dataset text and media are not
sent to external services.

## Report and submission

```sh
.venv/bin/python -m pip install -r requirements-report.txt
.venv/bin/python -m lab1.report
# Export results/lab1/Lab1_Report.docx as Lab1_Report.pdf in Word or LibreOffice.
.venv/bin/python -m lab1.export_submission
.venv/bin/python -m lab1.package
```

`submission/` contains the PDF/DOCX reports, `comparison.csv`, `predictions_test.csv`
and `results.json`. The local upload archive is `results/lab1/Lab1_Submission.zip`.
The trained model and caches remain local. To recreate predictions without scoring:

```sh
.venv/bin/python -m lab1.predict --output results/lab1/predictions_recreated.csv
```
