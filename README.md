# <img src="assets/wafer.svg" width="34" alt=""> Semiconductor Yield Optimization & Root Cause Analysis

### Screening for failed tests with XGBoost and SHAP

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-E87500?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-A64CA6?style=for-the-badge)

[**Open the Streamlit dashboard**](https://secom-dash.streamlit.app/) · [Analysis notebook](notebook/SECOMGoldenBatch.ipynb) · [Predictions](reports/predictions.csv) · [Metrics](reports/metrics.json)

## The Business Problem

A fab can send fewer than one in ten records for additional inspection. **Which ones should a process engineer review?**

[UCI SECOM](https://doi.org/10.24432/C54305) contains 1,567 semiconductor manufacturing records with 590 anonymous measurements. Only 104 failed the final test. Calling every record a pass gives 93.4% accuracy on the full dataset and catches zero failures. Some channels also have so many missing readings that an engineer would need to check how and when they were recorded.

![Class counts and missing readings per sensor from the original notebook](assets/distribution.png)

## Results

Across three later production periods, the adaptive rule flagged **81 of 949 records (8.54%)** and caught **8 of 39 failures**. Of the 81 inspections, 73 would have turned up a pass.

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

## Virtual Metrology Dashboard

[Launch the historical replay](https://secom-dash.streamlit.app/)

Press **Start** to advance the October preview, or **Reset** to start at record one. The sidebar controls speed and test period. Accuracy and recall accumulate from the start of each period. Recall stays blank until the first failure. The 15-record charts use equal spacing even when timestamps are irregular.

![October replay of three sensor readings, scores and alarms](assets/replay.png)

The black line shows the raw sensor reading on the left axis. Blue shows the uncalibrated score on the right. The dashed line tracks the 11th-highest of the previous 100 scores. A red dot indicates an issued alarm. The log marks a threshold crossing as **Budget held** when another alarm would reach or exceed 10% of records seen. Missing readings break the sensor line.

## Modeling Workflow

### 1. Data cleaning and chronological validation

1. Align 1,567 records with the [original labels](data/secom_labels.data). The loader corrects 582 month/day swaps without editing the raw CSV. Only the 590 anonymized channels enter preprocessing.
2. Test September 1–15, September 16–30 and October 1–17, 2008. Reserve the preceding 21 days for validation and fit only on earlier rows. Each test starts with a fresh model and a reset alarm counter.

### 2. Cost-sensitive XGBoost

Drop constant channels and those over 50% missing using training rows alone. Fit five-neighbor KNN imputation on the original scales. Train 100 XGBoost trees with depth 5, learning rate 0.1, seed 42 and a positive weight equal to training passes divided by failures.

### 3. Alarm selection

- **Adaptive** starts with the last 100 validation scores. Each record must exceed the rolling threshold and keep cumulative alarms strictly below 10%. The first ten records cannot trigger an alarm. Every score enters the history after the decision.
- **Fixed** minimizes validation cost over distinct validation scores and a no-alarm option, subject to at most 10% flagged in validation. Ties favor higher cutoffs. Test workload can drift.

### 4. Model performance

How well does the model rank failures? ROC AUC ranges from 0.643 to 0.692. Average precision (AP) is easier to interpret against each period’s failure rate of 2.5%, 3.1% and 6.1%, respectively. Each curve sweeps a single threshold over one model’s scores.

![ROC and precision-recall curves by test period](assets/ranking.png)

How many failures actually reached inspection? The matrices include the rolling threshold and workload cap. Read across the **Fail** row to compare misses with catches. Percentages are relative to each row.

![Adaptive alarm confusion matrices for each period](assets/confusion.png)

### 5. Inspection economics

The scenario assigns $500 per false alarm, $10,000 per missed failure and zero cost to correct decisions. Never alarming would cost $390,000. The chart varies the miss cost with decisions held fixed. SECOM provides no intervention outcomes or realized savings.

![Cost sensitivity](assets/business_impact.png)

## Engineering Insights and Root Cause Analysis

The original notebook used SHAP to identify sensors worth investigating. In this [original notebook output](https://github.com/yuvipaloozie/Semiconductor-Yield-Optimization-and-RCA/blob/bea90acbe1e61801a005643296bfd3365abd437c/notebook/SECOMGoldenBatch.ipynb), each dot represents one record. Points to the right push the earlier model toward failure. The class distribution above also comes from that notebook.

<img src="assets/original_shap.png" width="580" alt="Original tuned model SHAP beeswarm, historical analysis">

### Do the same sensors stand out over time?

In the current chronological evaluation, channel 0 led both September periods. Channel 59 led in October. An engineer investigating the change would first check instrument history, product mix and tool assignments.

TreeSHAP ranks channels by mean absolute contribution to the log odds across each test period. The replay displays the top three retrospectively. Their ranking does not affect training or alarm decisions.

![Channel contributions](assets/shap_summary.png)

Partial dependence varies channel 103 while holding the remaining inputs fixed. It describes the model response. Anonymous channels cannot establish root causes or safe operating limits.

![Channel 103 sensitivity](assets/operating_103.png)

## Next steps

Freeze the alarm rule and evaluate it on a new production period. With tool and lot identifiers, check whether false alarms cluster on a single tool before considering changes to the process.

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
