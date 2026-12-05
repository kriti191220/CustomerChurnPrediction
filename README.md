# Customer Churn Prediction

Compares **Random Forest, XGBoost and Logistic Regression** for customer-churn prediction on the public Kaggle [Customer Churn Dataset](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset) (505,206 customers after combining the training and testing files), and evaluates the models with calibration, segment analysis and an equal-budget retention-policy analysis.

This repository accompanies the paper *Predicting Customer Churn with Machine Learning: A Side-by-Side Evaluation of Ensemble and Statistical Techniques* (Hetal Thakur, Jayesh Chandola, Kriti Tandon; Goa Institute of Management).

## Reproduce the paper

```bash
git clone https://github.com/kriti191220/CustomerChurnPrediction.git
cd CustomerChurnPrediction
pip install -r requirements.txt
python run_all.py
```

`run_all.py` reads the two CSV files in this folder, rebuilds the combined 505,206-row dataset, applies the 70/15/15 split (`random_state = 42`), tunes on the validation set, scores the test set once, and writes everything to `outputs/`. Every stochastic step uses seed 42 (forests use seeds 42-46). Options: `--data DIR`, `--out DIR`, `--quick` (fewer bootstrap resamples, for a smoke test only).

**Run time and memory:** about 8 minutes on a 2-core machine; peak memory is roughly 5-6 GB because the unlimited-depth forests are large. Close other programs, or use a machine with at least 8 GB of RAM.

| Output file | What it holds |
|---|---|
| `outputs/results_final.json` | test metrics with bootstrap 95% CIs, paired differences, leakage ablation, permutation importance, calibration, segments, retention-policy results |
| `outputs/tuning_results.json` | validation F1 / recall / PR-AUC for every configuration (Table III) |
| `outputs/test_predictions.csv` | test labels and scores of the three models (plus isotonic-calibrated RF score) |
| `outputs/tables.md` | Tables II-VIII in text form |
| `outputs/figures/` | Figures 1-4 |

## Method in brief
1. Combine the training file (one empty row removed) and the testing file; drop `CustomerID`; one-hot encode Gender, Subscription Type and Contract Length (`drop_first=True`, 12 model inputs).
2. Split at random into 70% train / 15% validation / 15% test (`random_state = 42`).
3. Tune on the validation set only: RF (`n_estimators` 100/300/500 x `max_depth` None/10/20; forests above 100 trees average independent 100-tree forests with seeds 42-46), XGBoost (learning rate 0.05/0.10 x depth 4/6, plus the library defaults), Logistic Regression (C = 0.1/1/10, standardised inputs, `max_iter = 1000`).
4. Calibration maps (Platt and isotonic) and the retention-policy threshold are also fitted on the validation set.
5. Report the test set with percentile bootstrap 95% intervals (1,000 resamples; 400 for the AUCs) and paired differences between models.
6. Retention policy: contact cost c = INR 500, customer value V = INR 3,000 (illustrative assumptions); profit = TP x (r x V - c) - FP x c, break-even retention rate r* = c / (V x precision).

## Main results (test set, n = 75,781)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 93.42 | 89.59 | 99.76 | 94.40 | 0.952 |
| XGBoost | 93.25 | 89.61 | 99.38 | 94.24 | 0.953 |
| Logistic Regression | 84.73 | 87.25 | 84.98 | 86.10 | 0.907 |

Because the data are nearly balanced (55.6% churners), labelling every customer a churner already gives recall 100% and F1 71.5%, so precision, AUC and the policy analysis matter more than recall. At r = 0.30 the RF policy earns about INR 14.4 million on the test set versus about zero for random targeting at the same budget; the RF policy breaks even at a retention rate of about 19% and even perfect targeting needs 16.7%.

## Notebook
`Churn_Prediction_Step_by_Step.ipynb` is a step-by-step walkthrough (combine, explore, encode, split, train three models with default-style settings, compare). It is an introduction to the workflow; the tables and figures in the paper come from `run_all.py`, not from the notebook.

## Repository contents
- `run_all.py`: full pipeline behind the paper
- `requirements.txt`: Python libraries
- `customer_churn_dataset-training-master.csv`, `customer_churn_dataset-testing-master.csv`: the two Kaggle files
- `outputs/`: results, predictions, tables and figures produced by `run_all.py`
- `Churn_Prediction_Step_by_Step.ipynb`: walkthrough notebook

## Notes and limitations
Costs, customer value and retention success are assumptions, not estimated from data; one random split is used (no cross-validation or time-based validation); the dataset is public with an unusually high churn share; Support Calls, Payment Delay and Last Interaction carry most of the signal and their timing relative to churn is undocumented. See the paper for details.

## Data source
M. S. Azeem, "Customer Churn Dataset", Kaggle.

## Author
Kriti Tandon - [LinkedIn](https://www.linkedin.com/in/kriti-tandon-b02381229/)
