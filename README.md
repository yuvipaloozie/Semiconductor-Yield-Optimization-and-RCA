# <img src="assets/wafer.svg" width="34" alt=""> Semiconductor yield monitoring

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-class_weighted-1c69d4)
![Streamlit](https://img.shields.io/badge/Streamlit-replay-FF4B4B?logo=streamlit&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-trends-1a2129)

**How many failed tests can a fab flag while sending fewer than 10% of records to inspection?** This historical replay compares two ways to act on the same XGBoost scores from [UCI SECOM](https://doi.org/10.24432/C54305).

[Run the dashboard](#run-locally) · [Notebook](notebook/SECOMGoldenBatch.ipynb) · [Record-level predictions](reports/predictions.csv) · [Model metrics](reports/metrics.json)

## Results

<!-- results -->

| Policy | Alarms | Caught | False alarms | Accuracy | Precision | Recall | Modeled cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adaptive alarm | 81/949 | 8/39 | 73 | 89.04% | 9.88% | 20.51% | $346,500 |
| Fixed cutoff | 57/949 | 6/39 | 51 | 91.15% | 10.53% | 15.38% | $355,500 |

![Review decisions by outcome](assets/review_outcomes.png)

### Adaptive alarms by test period

| Start | Alarms | Caught | False alarms | Accuracy | Precision | Recall | Modeled cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2008-09-01 | 17/240 | 2/6 | 15 | 92.08% | 11.76% | 33.33% | $47,500 |
| 2008-09-16 | 32/350 | 1/11 | 31 | 88.29% | 3.12% | 9.09% | $115,500 |
| 2008-10-01 | 32/359 | 5/22 | 27 | 87.74% | 15.62% | 22.73% | $183,500 |

<!-- end results -->

The adaptive policy caught two more failures with 24 more inspections. It still missed 31 of 39 failures. In late September both policies caught just one failure, and the adaptive rule raised 24 more false alarms. We explored these periods during model development, so these results need confirmation on fresh data.

## Replay

Press **Start** to advance the October preview, or **Reset** to start at record one. The sidebar controls speed and test period. Accuracy and recall accumulate from the start of each period. Recall stays blank until the first failure. The 15-record charts use equal spacing even when timestamps are irregular.

![October replay of three sensor readings, scores and alarms](assets/replay.png)

The black line shows the raw sensor reading on the left axis. Blue shows the uncalibrated score on the right. The dashed line tracks the 11th-highest of the previous 100 scores. A red dot indicates an issued alarm. The log marks a threshold crossing as **Budget held** when another alarm would reach or exceed 10% of records seen. Missing readings break the sensor line.

## Evaluation

1. Align 1,567 records with the [original labels](data/secom_labels.data). The loader corrects 582 month/day swaps without editing the raw CSV. Only the 590 anonymized channels enter preprocessing.
2. Test September 1–15, September 16–30 and October 1–17, 2008. Reserve the preceding 21 days for validation and fit only on earlier rows. Each test starts with a fresh model and a reset alarm counter.
3. Drop constant channels and those over 50% missing using training rows alone. Fit five-neighbor KNN imputation on the original scales. Train 100 XGBoost trees with depth 5, learning rate 0.1, seed 42 and a positive weight equal to training passes divided by failures.
4. **Adaptive** starts with the last 100 validation scores. Each record must exceed the rolling threshold and keep cumulative alarms strictly below 10%. The first ten records cannot trigger an alarm. Every score enters the history after the decision.
5. **Fixed** minimizes validation cost over distinct validation scores and a no-alarm option, subject to at most 10% flagged in validation. Ties favor higher cutoffs. Test workload can drift.

## Inspection economics

The scenario assigns $500 per false alarm, $10,000 per missed failure and zero cost to correct decisions. Never alarming would cost $390,000. The chart varies the miss cost with decisions held fixed. SECOM provides no intervention outcomes or realized savings.

![Cost sensitivity](assets/business_impact.png)

## Model diagnostics

TreeSHAP ranks channels by mean absolute contribution to the log odds across each test period. The replay displays the top three retrospectively. Their ranking does not affect training or alarm decisions.

![Channel contributions](assets/shap_summary.png)

Partial dependence varies channel 103 while holding the remaining inputs fixed. It describes the model response. Anonymous channels cannot establish root causes or safe operating limits.

![Channel 103 sensitivity](assets/operating_103.png)

## Run locally

Use Python 3.12 in a clean environment. The dashboard reads saved results and can launch without training.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To regenerate scores, plots and README tables, then check them against the replay, run

```bash
python -m pip install -r requirements-training.txt
python main.py
python -m unittest discover -s tests
```

## Data and scope

Historical playback assumes measurements are available before inspection and labels are available at each training boundary. SECOM lacks tool, lot and measurement-stage metadata. The dashboard shows recorded test outcomes for evaluation.

McCann & Johnston (2008), [SECOM](https://archive.ics.uci.edu/dataset/179/secom), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original labels via the [SECOM mirror](https://github.com/adityabagchi24/SECOM-Dataset-Analysis). Derived outputs include aligned dates, scores and alarm decisions. [Google Sans license](assets/fonts/OFL.txt).
