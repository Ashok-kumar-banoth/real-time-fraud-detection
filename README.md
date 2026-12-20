# Real-time fraud detection — streaming ML laboratory

A CPU-compatible, temporal credit-card fraud benchmark with calibrated decisions, stateful event replay, a versioned local model and an interactive dashboard. **Research prototype, not a live fraud service.** No Kafka, cloud services, Redis or deep networks are necessary for the measured workload.

## Results (real data, Linux)

ULB / Worldline European card transactions, September 2013 (two days), 284,807 transactions, 492 frauds (0.173%). After dropping 1,081 exact duplicates, 283,726 rows remain (473 frauds). The original data are anonymized PCA components V1–V28, Amount, Time and Class. No customer, merchant or card IDs exist. Source: [publisher and license](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Open Database License / Database Contents License); [TensorFlow tutorial mirror](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv), verified SHA-256 in fraud.py. Dataset is downloaded, not redistributed. Credit: ULB Machine Learning Group and Worldline. Cite Dal Pozzolo, Caelen, Johnson & Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM 2015.

| Candidate | Selection average precision | Selection ROC-AUC |
|---|---:|---:|
| Prior | .0021 | .5000 |
| Logistic | .6792 | .9459 |
| Logistic, balanced | .7249 | .9619 |
| Logistic, 20:1 under-sampling | .8149 | .9834 |
| Random Forest, balanced subsample | **.8333** | .9823 |
| Histogram gradient boost | .7962 | .9839 |
| Histogram boost, balanced | .7875 | .9767 |
| Isolation Forest, train normals only | .1372 | .9569 |
| Histogram boost, static features only | .7914 | .9778 |

Weighted forest selected by AP on selection window, not test. Separate calibration and policy windows; no test tuning.

| Frozen test | Value |
|---|---:|
| Transactions / frauds | 42,561 / 52 |
| AP (step-wise PR-AUC) / ROC-AUC | .7578 / .9322 |
| Precision / recall / F1 | .6393 / .7500 / .6903 |
| TP / FP / FN / TN | 39 / 22 / 13 / 42,487 |
| False positive rate | .05175% |
| Calibrated threshold | .04172995 |
| Cost (FP=1, FN=25) | 347; 775 at .5; 1,300 never alert |
| Brier before / after calibration | .0005170 / .0005722 (worse) |
| Local replay, 256-event chunks | 65,508 events/s, batch p95 4.817 ms |
| Single-event model+calibration p95 | 2.095 ms |

Timing excludes download, fitting, prehistory warm-up, HTTP, disk persistence, and external traffic, and is not a production SLA. On a rare-event test with only 52 positives, uncertainty is material. Cost units are hypothetical, not money saved. Calibration worsened test Brier; neither calibration nor velocity improvement is claimed. Full raw aggregate evidence, including reliability bins, PSI, feature distributions and timing: [results/real.json](results/real.json). [Fixture](results/fixture.json) is synthetic and solely for offline CI.

## Reproduce on Windows (PowerShell)

```powershell
git clone https://github.com/Ashok-kumar-banoth/real-time-fraud-detection.git
cd real-time-fraud-detection
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe fraud.py --fixture --output results/reproduced_fixture.json
.\.venv\Scripts\python.exe verify.py results/fixture.json results/reproduced_fixture.json
.\.venv\Scripts\python.exe fraud.py --output results/reproduced_real.json
.\.venv\Scripts\python.exe verify.py results/real.json results/reproduced_real.json
.\.venv\Scripts\python.exe serve.py --report results/reproduced_real.json
```

Visit http://127.0.0.1:8000. Choose batch size, process next batches, filter alerts, reset, view model comparison, reliability, feature importances and drift. Linux: use python3 -m venv .venv and .venv/bin/python; export the same environment variables. Download uses curl (curl.exe on modern Windows); no Kaggle account needed. If unavailable, obtain the identical mirror bytes manually and place at data/creditcard.csv; checksum mismatches fail closed. Never load untrusted joblib artifacts.

## Architecture and evaluation

1. Validate schema, finite numeric values, nonnegative amounts and binary labels; audit quantiles, missing values, duplicates, source ordering and amounts by class. Drop exact duplicates; conflicting labels on identical inputs cause failure. Stable chronological sort.
2. Incremental global count and average amount at 60 s and 3,600 s, using strictly earlier timestamps only. Two deques and running sums; same-second events are held pending, excluded from each other's features. No label or future event used. Raw Time is excluded from predictors. No per-user velocity possible.
3. Five non-overlapping global time partitions: fit 50%, model selection 15%, calibration 10%, policy 10%, final test 15%; timestamp ties never cross partitions. Preprocessing fit only on training. Labels used solely on their respective partitions, aside from data integrity audit. Fit and score nine frozen candidates; no exhaustive hyperparameter tuning. Static boosting is a limited velocity ablation.
4. Fit sigmoid calibration on untouched calibration period using logit of model probabilities (or anomaly score). Choose threshold minimizing 25 FN + FP on policy period; sort scores once, group ties and include no-alert option. Report test metrics at frozen threshold and predefined 0.5 / 1/26 comparators; no selection on test.
5. Permutation importance on selection data: decrease in AP when a feature is shuffled; three repeats. Features are anonymized; importance is descriptive, not causal. Correlated predictors can distort attribution.
6. Local registry stores version (source hash, data hash, model, threshold and sklearn runtime), model/calibrator and checksum manifest. Joblib requires trusted local artifacts; checksum detects corruption, not malicious replacement. Explicit version selected via report. Rollback by using older compatible report+artifact.
7. Replay all earlier rows for warm state, then fixed test rows in chunks. Compare replay probabilities against offline feature matrix. Local loopback HTTP serves a dashboard and serialized shared replay state; reset explicitly starts a new simulation. Monitoring compares train decile histograms to current windows using PSI, smoothing empty bins. PSI > .25 flags input shift; alert rate and latency are tracked, no automatic retraining. Test quality requires delayed labels.
8. CI uses fixed synthetic fixture on Linux/Windows Python 3.11/3.12, no internet dataset download required during tests. Real-data reproduction separately requires the dataset mirror.

## Limitations

Two historical days, unknown PCA fitting provenance (possible upstream leakage), unknown timestamp semantics beyond elapsed seconds, no account or merchant identities, unknown delayed-label process. Dedup may also remove genuinely identical independent transactions. No independent external temporal cohort; validation/calibration samples contain few positives. Global aggregates may capture time-of-day confounding, limited histogram-boost ablation is not proof of benefit. No actual money saved, streaming infrastructure, production deployment, guaranteed detection, persistent streaming checkpoints, concurrency SLA, access control or automated retraining. No SHAP dependency: permutation importance is sufficient for a global explanation; a future real investigation needs local attribution and non-anonymized authorized features.
