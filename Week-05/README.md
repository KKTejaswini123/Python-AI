# Week 05 — Ensemble and Shopping Groups

## Purpose and limitations
This project demonstrates two separate machine-learning tasks. Classification uses known labels and is evaluated with accuracy or macro F1. Clustering uses unlabeled synthetic shopping points and is interpreted through group sizes, noise and feature-space summaries—not classification accuracy. The generated points are fictional and do not establish real customer types or business behavior. The Wine scores are five-fold development comparisons, not an untouched final test-set estimate.

## Data provenance and reproducibility
- Iris and Wine are built-in datasets bundled with scikit-learn; no network download is needed.
- Shopping data is synthetic and generated in code with NumPy `default_rng(42)`: 14 points around (2 visits, 105 spending), 14 around (8 visits, 305 spending), and 2 deliberately unusual points. All 30 points are generated at runtime from the fixed seed.
- Random seed: `42` for data generation, model randomness and shuffled folds.
- The first walkthrough script reproduces the supplied Sheet 3 `lesson.py` example using Iris.

## Dependencies and setup
Python 3.11 or newer is recommended. The completed run used Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0 and Matplotlib 3.10.8.

### Windows PowerShell
```powershell
cd week-05
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy scikit-learn matplotlib
```

### macOS / Linux
```bash
cd week-05
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy scikit-learn matplotlib
```

## Execution order
Run commands from the `week-05` folder with the virtual environment active:

1. Reproduce the supplied walkthrough and capture its console output:
   ```bash
   python src/lesson.py
   ```
2. Run the independent practical and generate the reports and plots:
   ```bash
   python src/independent_practical.py
   ```

## What a successful run produces
- `outputs/walkthrough_output.txt` — saved actual output from the supplied walkthrough.
- `outputs/independent_practical_output.txt` — saved console output from the independent task.
- `outputs/iris_tree_forest_metrics.csv` — separate Iris tree/forest holdout metrics.
- `outputs/classification_metrics.csv` — Wine five-fold macro-F1 mean, standard deviation, fold scores and elapsed time for tree, forest, AdaBoost and gradient boosting.
- `outputs/shopping_points_and_assignments.csv` — all 30 generated points, assignments from each clustering method and PCA coordinates.
- `outputs/clustering_observations.csv` — cluster counts and mean visits/spending in original units.
- `outputs/parameter_variation_and_pca.json` — DBSCAN parameter variation and PCA information.
- `outputs/test_report.csv` — actual test checks, including a small-epsilon boundary case.
- `plots/` — classification comparison, cluster comparison and PCA plots.

## Experiment settings
- Iris: stratified 75/25 holdout, decision tree `max_depth=4`, random forest `n_estimators=100`.
- Wine: 5-fold `StratifiedKFold(shuffle=True, random_state=42)`, macro F1; tree depth 4, forest 40 estimators, AdaBoost 30 estimators, gradient boosting 30 estimators.
- Shopping: standardize both features; K-means `k=2, n_init=10`; agglomerative clustering `k=2`; DBSCAN `eps=0.45, min_samples=3`. PCA retains two components.
- Controlled variation: DBSCAN `eps` is changed from `0.45` to `0.15` while the generated data, scaling and `min_samples=3` remain fixed. A separate boundary test uses `eps=0.01`.

## Observations to interpret after running
1. Cluster numbers are arbitrary: cluster `0` from one method is not guaranteed to represent the same points as cluster `0` from another.
2. K-means and hierarchical clustering assign every point to one of their requested two groups; DBSCAN can label points `-1` as noise. Check the generated CSV rather than assuming a fixed noise count.
3. Spending has a much larger numeric scale than visits, so standardization is important before distance-based clustering. Means in the cluster report are converted back to original feature units for interpretation.
4. PCA is a representation experiment. It preserves directions of high variance, not necessarily meaningful customer distinctions or predictive information.

## Limitation / failure case
The synthetic data was deliberately generated with two separated clouds and unusual points, so the observed clusters are partly built into the data-generation rule. Real shopping data may overlap, contain skewed spending, have missing values, or require domain-specific scaling. DBSCAN is sensitive to `eps` and `min_samples`; a very small `eps` can classify every point as noise. The test report records that boundary behavior. Do not interpret these exploratory groups as verified customer categories.
