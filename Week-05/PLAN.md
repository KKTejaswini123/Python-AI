# Week 05 implementation plan

## Inputs
- Walkthrough: the built-in Iris dataset from scikit-learn, as supplied in Sheet 3.
- Classification comparison: the built-in Wine dataset from scikit-learn.
- Shopping experiment: 30 reproducibly generated synthetic `(visits, spending)` points; no real customer data.

## Expected outputs
- Walkthrough console output for three classifiers, three clustering methods and the PCA shape.
- Iris decision-tree/random-forest comparison and four-model Wine cross-validation metrics.
- Shopping cluster assignments/counts, DBSCAN noise count, original-unit cluster summaries, PCA variance ratios, controlled DBSCAN parameter variation, CSV reports and plots.
- A test report with actual checks, including a boundary configuration.

## Operation order
1. Create and activate a virtual environment; install only NumPy, scikit-learn and Matplotlib.
2. Run `src/lesson.py` unchanged in structure from the supplied walkthrough and save its output.
3. Run `src/independent_practical.py` to create the separate classification and clustering evidence.
4. Review `outputs/` and `plots/`; then document observed results and limitations.

## Dependencies
Python 3.11+ (Python 3.13 was used for this run), NumPy, scikit-learn and Matplotlib. CSV writing uses Python's standard library. No external model or dataset download is required; scikit-learn supplies Iris and Wine locally.
