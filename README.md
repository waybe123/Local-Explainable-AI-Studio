# Local Explainable AI Studio

Explore small tabular datasets on a Windows 10/11 x64 CPU. Compare fitted models, inspect individual predictions and test changes without uploading data to a service.

![SHAP analysis of the Iris sample](screen.png)

## Getting started

Extract the entire release to a short local path such as C:\XAI and launch LocalExplainableAIStudio.exe. The browser opens on a random loopback port. Use Exit studio when done.

1. Pick Iris or Friedman in Dataset Studio, or load a trusted UTF-8 CSV, flat JSON record array or first XLSX sheet. The limit is 6 MB, 10,000 rows and 50 columns. Use simple, unique headers. Check inferred types, duplicate rows, missing values and frequencies before fitting.
2. Set the target, predictors, task, seed, split and folds in Data Preprocessing. Deselect IDs, proxies, post-outcome measurements and any audit column you wish to exclude. Use a separate external test set if tuning repeatedly.
3. Train a baseline, then a tree ensemble. Compare runs by dataset hash in Experiment History. Reload matching data to rerun after a restart. The latest 50 summaries appear in the browser. Only the current fitted estimator stays in memory.
4. Inspect error rows by zero-based index. Local Explainability and What-If use the same output as Global Explainability. Change observed categories or numeric values within dataset limits. Recalculate to compare contributions.
5. Load a second dataset in Data Drift. Export the current study as JSON, section-based CSV, HTML or Markdown. Reports include row previews and local values. Inspect before sharing.

## Architecture

~~~mermaid
flowchart TD
 Browser -->|Local session| Console[Python HTTP console]
 Console --> Profile[pandas profile and drift]
 Console -->|JSON pipes| Worker[Single CPU training process]
 Worker --> Split[Holdout split]
 Split --> CV[Training folds with fresh preprocessing]
 CV --> Fit[Final training split fit]
 Fit --> Test[Holdout metrics and diagnostics]
 Fit --> SHAP[Permutation SHAP and what-if]
 Test --> History[Local JSON experiments]
 SHAP --> History
~~~

A Go launcher owns the Windows Job Object. Cancellation terminates the current worker. Training has a five-minute deadline. SVM is capped at 2,500 rows. Encoded width is limited to 200. No pickle or joblib imports of user models. JSON history is stored under %LOCALAPPDATA%/LocalExplainableAIStudio/experiments.

## Methods and metrics

Training-only medians, optional z-scaling and most-frequent category imputation precede one-hot encoding. Unseen categories are ignored. Classification uses stratification, regression uses shuffled folds. These splits assume independent examples. Resolve duplicates and grouped or temporal leakage before importing. Fit time excludes CV, learning curves and explanations.

Accuracy is the correct fraction. Macro precision and recall average class-wise true positive fractions among predicted and actual positives. Macro F1 averages class-wise harmonic means. Undefined precision or recall is scored zero. ROC AUC uses one-vs-rest probabilities when defined. Confusion rows are actual labels. Optional group rates use the last sorted label versus the rest. Selection is predicted-positive share. FPR and FNR divide errors by actual negatives and positives respectively. Small samples are unstable. These are descriptive checks only.

MAE and MSE average absolute and squared residuals. RMSE is the square root of MSE. R² compares squared errors to the mean baseline. CV reports mean and population standard deviation of accuracy or R². The train minus test gap is a diagnostic, not a threshold. Learning curve rows omit invalid folds at a given size.

- Permutation importance measures score loss over three repeats on up to 256 holdout rows. Native tree importance uses transformed columns. Partial dependence replaces one feature at a time and averages the output.
- SHAP PermutationExplainer uses three forward/reverse cycles and up to 16 training background rows. Categories are reversibly coded for masking before invoking the fitted pipeline. Global bars average absolute contributions on up to 12 holdout rows. The heatmap shows sign and within-feature magnitude. Classification explains the probability of the last sorted class even when another class wins. Regression explains the scalar prediction. Each explanation checks base plus contributions against output within 1e-5. Sampling, correlations and unrealistic feature combinations can affect interpretation. No causal conclusions.
- Drift compares missing rates, top category frequencies and numerical empirical distributions. KS is the largest CDF distance. PSI uses reference quantiles and a 1e-6 log offset. Drift alone does not establish performance loss.

## Reproduce and build

See [actual experiment outputs](results.json) for five integration runs, including individual SHAP examples. Iris uses 150 rows, Friedman uses 500 generated rows. The mixed-type fixture deliberately tests missing values and categories, with poor predictive performance. Scores on these examples do not predict production quality.

Build from a clean checkout with Windows x64, Go, PowerShell 7, Python 3.12 with pip and Windows tar. Run ./build.ps1. Optional Archive and Packages arguments accept a verified embedded Python ZIP and an isolated site-packages tree matching requirements.txt. End users need neither pip nor Go. Source runs use Python 3.12 with requirements.txt and python studio.py. The web interface is static and has no bundler. Run python test_pipeline.py and python test.py "CONSOLE_URL_WITH_FRAGMENT" against a fresh test instance with STUDIO_TEST=1 and an isolated STUDIO_HOME. Tests replace the active dataset. Run samples.py to regenerate examples.

## Security and licensing

Use a trusted single-user machine. Protect the console URL, browser storage and local results. HTTP is loopback-only with origin and Host checks and an ephemeral session key. Only open trusted workbooks. Size limits are not a sandbox. Avoid sensitive data. No telemetry. Report security issues privately to the maintainer. MIT covers original code. See NOTICE.txt, NOTICE-Go, NOTICE-OpenSSL and packaged library license files for third-party terms.
