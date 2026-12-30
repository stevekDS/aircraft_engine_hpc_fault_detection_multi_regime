# Multi-Regime Engine Fault Detection — C-MAPSS FD002

A Databricks portfolio project that predicts whether an engine will experience a fault within **20 cycles**. The final model uses regime-aware feature engineering, leak-aware cross-validation, and calibrated probabilities to support an interpretable alert rule.

## Results at a glance

| Metric | Baseline: 16 features | Final: 21 EDA-curated features |
|---|---:|---:|
| Out-of-fold ROC-AUC | 0.9448 | **0.9838** |
| Out-of-fold PR-AUC | 0.6634 | **0.8993** |
| Test ROC-AUC | 0.9284 | **0.9925** |
| Test PR-AUC | 0.7579 | **0.9711** |

The final configuration also achieved **test F1 = 0.8952** at the calibrated alert threshold of **0.40**, with **precision = 0.904**, **recall = 0.887**, and **52 alerts across 259 engines**. Isotonic calibration improved out-of-fold Brier score from **0.0423 to 0.0246** and log loss from **0.1474 to 0.0821**.

These results were independently reproduced after loading the registered model from Unity Catalog.

## The problem

FD002 contains six operating regimes. Regime changes can dwarf the gradual sensor changes caused by degradation, making raw sensor trends difficult to interpret. A useful model must separate flight-condition effects from genuine engine health signals while avoiding information leakage across validation folds.

The task uses the standard C-MAPSS setup:

* **Training:** full engine trajectories, with a 10.2% positive rate for fault within 20 cycles.
* **Test:** one final recorded cycle per engine; 53 of 259 engines are positive (20.5%).
* **Inputs:** operating conditions, 21 sensor channels, cycle number, and engine identifier.

## EDA-driven feature engineering

The [EDA notebook](/editor/notebooks/3498931760450318) established the signals that drive the final model:

1. **Regime discovery and normalization.** K-Means identifies six operating regimes. Per-regime statistics remove operating-condition jumps so degradation trends become visible.
2. **Engine-relative rolling features.** Fifteen active sensors are standardized per regime and transformed into 15-cycle rolling means and z-scores, capturing recent deviation from each engine's own behavior.
3. **Healthy-baseline drift (`_hz`).** A separate z-score uses only healthy training cycles with at least 100 cycles remaining. This isolates drift from the healthy fleet within each regime. The strongest trio—**s_11, s_4, and s_15**—achieves at least **0.966 direction-aware fault-versus-healthy AUC in every regime**.
4. **Machine wear (`_wear`).** A 10-cycle rolling standard deviation of `_hz` measures instability rather than level shift. **s_8 and s_13** carry this complementary signal and achieve at least **0.94 wear-only AUC in every regime**.
5. **Feature parsimony.** The final model keeps 15 `rolling_z` features plus `regime`, the three strongest `_hz` features, and the two `_wear` features. A 46-feature version using every `_hz` and `_wear` column performed only marginally better, so the 21-feature set was selected for interpretability and simplicity.

Raw-sensor rolling standard deviations were deliberately excluded: EDA showed that they track regime composition within the rolling window rather than wear.

## Model training and honest validation

The [training notebook](/editor/notebooks/1070307336331903) uses:

* **XGBoost** with early stopping and positive-class weighting to handle the relatively rare fault horizon.
* **Five-fold GroupKFold by engine**, preventing trajectories from the same engine from appearing in both training and validation folds.
* **Ensemble averaging** of the five fold models at inference.
* **Out-of-fold evaluation** for model selection and threshold calibration.
* **A held-out last-cycle test split** for final performance reporting.

Two safeguards were especially important:

* **Nested leakage check.** Recomputing healthy-baseline statistics using only each fold's training engines preserved or improved performance (final protocol OOF PR-AUC **0.9326**), supporting the adoption decision.
* **Independent regrouping.** Reassigning engines to folds with a different seed confirmed that the feature-set gain was not an artifact of one split.

A subsequent 40-trial Optuna search produced a higher score on the search folds but failed the unseen-fold guardrail. That winner was rejected, leaving the validated pinned parameters in place.

## Calibration and alerting

Because positive-class weighting inflates raw probabilities, the pipeline applies **isotonic regression** to map scores to observed fault frequencies. Calibration and the alert threshold were re-derived together on the adopted model's out-of-fold predictions.

The resulting threshold is **0.40 on the calibrated scale**—in other words, alert when estimated fault risk within 20 cycles is at least 40%. A nested out-of-fold calibration check supports the generalization of this calibration.

## Packaged model

The complete raw-cycle scoring path—regime assignment, normalization, feature construction, five-model averaging, calibration, and alerting—is wrapped in a self-contained **MLflow PyFunc** model. It is registered in Unity Catalog as:

```text
workspace.default.aircraft_engine_imminent_fault_alert_fd002
version 1
```

An isolated environment validation loaded this registered artifact fresh and reproduced the notebook metrics: **ROC-AUC 0.9925, PR-AUC 0.9711, Brier 0.0453, and F1 0.8952**.

## Portfolio skills demonstrated

* Exploratory data analysis and physically interpretable feature engineering
* XGBoost and grouped, leak-aware cross-validation
* Probability calibration and operating-threshold selection
* MLflow experiment tracking and PyFunc packaging
* Unity Catalog model registration and deployment validation
* SHAP model interpretation

## Scope and next steps

The implemented end-to-end model currently targets **FD002**. Data files for FD001, FD003, and FD004 are present for future extension but are not part of the validated model. Natural next steps are cost-sensitive threshold selection, last-cycle prevalence adjustment, recurring data-quality checks, and monitoring of calibration and alert rates after deployment.

---

*Source data: NASA C-MAPSS turbofan engine simulation datasets. Model results above are from the executed Databricks notebooks and registered-model verification.*