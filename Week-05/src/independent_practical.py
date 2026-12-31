"""Week 05 independent practical: ensembles and synthetic shopping groups."""
from pathlib import Path
import csv
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PLOTS = ROOT / "plots"
OUT.mkdir(exist_ok=True)
PLOTS.mkdir(exist_ok=True)
SEED = 42


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def classification_experiments():
    # Separate Iris holdout comparison: one tree versus a forest.
    iris_X, iris_y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        iris_X, iris_y, test_size=0.25, random_state=SEED, stratify=iris_y
    )
    iris_models = {
        "decision_tree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
    }
    iris_rows = []
    for name, model in iris_models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        iris_rows.append({"model": name, "accuracy": round(accuracy_score(y_test, pred), 4),
                          "macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
                          "test_samples": len(y_test)})
    write_csv(OUT / "iris_tree_forest_metrics.csv", iris_rows,
              ["model", "accuracy", "macro_f1", "test_samples"])

    # Four estimators compared with identical stratified development folds on Wine.
    wine_X, wine_y = load_wine(return_X_y=True)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {
        "decision_tree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=40, random_state=SEED),
        "adaboost": AdaBoostClassifier(n_estimators=30, random_state=SEED),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=30, random_state=SEED),
    }
    rows = []
    for name, model in models.items():
        start = time.perf_counter()
        scores = cross_val_score(model, wine_X, wine_y, cv=folds, scoring="f1_macro")
        elapsed = time.perf_counter() - start
        rows.append({"model": name, "mean_macro_f1": round(float(scores.mean()), 4),
                     "std_macro_f1": round(float(scores.std()), 4),
                     "fold_scores": ";".join(f"{v:.4f}" for v in scores),
                     "elapsed_seconds": round(elapsed, 4)})
    write_csv(OUT / "classification_metrics.csv", rows,
              ["model", "mean_macro_f1", "std_macro_f1", "fold_scores", "elapsed_seconds"])

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar([r["model"] for r in rows], [r["mean_macro_f1"] for r in rows],
           yerr=[r["std_macro_f1"] for r in rows], capsize=4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1 (mean ± standard deviation)")
    ax.set_title("Wine: 5-fold development comparison")
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(PLOTS / "classification_macro_f1.png", dpi=160)
    plt.close(fig)
    print("IRIS TREE/FOREST HOLDOUT")
    for row in iris_rows:
        print(row)
    print("WINE 5-FOLD MACRO-F1")
    for row in rows:
        print(row)
    return iris_rows, rows


def make_shopping_data():
    rng = np.random.default_rng(SEED)
    # 14 lower-visit/lower-spend, 14 higher-visit/higher-spend, 2 deliberately unusual points.
    group_a = rng.normal([2.0, 105.0], [0.35, 8.0], size=(14, 2))
    group_b = rng.normal([8.0, 305.0], [0.45, 12.0], size=(14, 2))
    unusual = np.array([[15.0, 20.0], [4.8, 220.0]])
    return np.vstack([group_a, group_b, unusual])


def cluster_summary(labels, X_original):
    result = {}
    for label in sorted(np.unique(labels)):
        points = X_original[labels == label]
        key = "noise" if int(label) == -1 else str(int(label))
        result[key] = {"count": int(len(points)),
                       "mean_visits": round(float(points[:, 0].mean()), 3),
                       "mean_spending": round(float(points[:, 1].mean()), 3)}
    return result


def clustering_experiments():
    X = make_shopping_data()
    scaled = StandardScaler().fit_transform(X)
    algorithms = {
        "kmeans": KMeans(n_clusters=2, n_init=10, random_state=SEED),
        "hierarchical": AgglomerativeClustering(n_clusters=2),
        "dbscan_eps_0_45": DBSCAN(eps=0.45, min_samples=3),
    }
    labels_by_name = {name: model.fit_predict(scaled) for name, model in algorithms.items()}
    pca = PCA(n_components=2, random_state=SEED)
    coords = pca.fit_transform(scaled)
    pca_ratios = [float(v) for v in pca.explained_variance_ratio_]

    # Evidence table includes assignments, with no assumption that IDs match between methods.
    point_rows = []
    for i, (visits, spending) in enumerate(X):
        point_rows.append({"point_id": i + 1, "visits": round(float(visits), 4),
                           "spending": round(float(spending), 4),
                           "kmeans_cluster": int(labels_by_name["kmeans"][i]),
                           "hierarchical_cluster": int(labels_by_name["hierarchical"][i]),
                           "dbscan_cluster": int(labels_by_name["dbscan_eps_0_45"][i]),
                           "pca_1": round(float(coords[i, 0]), 5),
                           "pca_2": round(float(coords[i, 1]), 5)})
    write_csv(OUT / "shopping_points_and_assignments.csv", point_rows,
              list(point_rows[0].keys()))

    summary_rows = []
    for name, labels in labels_by_name.items():
        summary = cluster_summary(labels, X)
        for cluster_id, values in summary.items():
            summary_rows.append({"method": name, "cluster_id": cluster_id, **values})
    write_csv(OUT / "clustering_observations.csv", summary_rows,
              ["method", "cluster_id", "count", "mean_visits", "mean_spending"])

    # Plot clusters in the original, interpretable feature units.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    for ax, (name, labels) in zip(axes, labels_by_name.items()):
        for label in sorted(np.unique(labels)):
            mask = labels == label
            label_name = "noise" if label == -1 else f"cluster {label}"
            ax.scatter(X[mask, 0], X[mask, 1], s=35, label=label_name)
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("Visits")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Spending (fictional units)")
    fig.suptitle("Shopping groups in original feature units")
    fig.tight_layout()
    fig.savefig(PLOTS / "shopping_clusters.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    labels = labels_by_name["dbscan_eps_0_45"]
    for label in sorted(np.unique(labels)):
        mask = labels == label
        ax.scatter(coords[mask, 0], coords[mask, 1], s=38,
                   label="noise" if label == -1 else f"cluster {label}")
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title("PCA representation of scaled shopping points (DBSCAN labels)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(PLOTS / "shopping_pca_dbscan.png", dpi=160)
    plt.close(fig)

    # Controlled variation: change only DBSCAN eps, keep data/scaling/min_samples fixed.
    varied = DBSCAN(eps=0.15, min_samples=3).fit_predict(scaled)
    base_noise = int(np.sum(labels_by_name["dbscan_eps_0_45"] == -1))
    varied_noise = int(np.sum(varied == -1))
    variation = {
        "baseline": {"eps": 0.45, "min_samples": 3,
                     "cluster_counts_including_noise": {str(int(k)): int(v) for k, v in zip(*np.unique(labels_by_name["dbscan_eps_0_45"], return_counts=True))},
                     "noise_points": base_noise},
        "changed": {"eps": 0.15, "min_samples": 3,
                    "cluster_counts_including_noise": {str(int(k)): int(v) for k, v in zip(*np.unique(varied, return_counts=True))},
                    "noise_points": varied_noise},
        "pca_explained_variance_ratio": pca_ratios,
        "pca_shape": list(coords.shape),
        "seed": SEED,
    }
    (OUT / "parameter_variation_and_pca.json").write_text(json.dumps(variation, indent=2), encoding="utf-8")

    # Test report: expected behavior is expressed as properties, not guessed cluster IDs.
    tests = []
    def add(case, input_desc, expected, actual, passed):
        tests.append({"case_id": case, "input": input_desc, "expected_behavior": expected,
                      "actual_behavior": actual, "result": "PASS" if passed else "FAIL"})
    add("CL-01", "30 generated points; scaled; KMeans(k=2)",
        "30 labels, all assigned to one of two clusters",
        f"{len(labels_by_name['kmeans'])} labels; unique={sorted(np.unique(labels_by_name['kmeans']).tolist())}",
        len(labels_by_name["kmeans"]) == 30 and set(np.unique(labels_by_name["kmeans"])) == {0, 1})
    add("CL-02", "30 generated points; DBSCAN(eps=0.45, min_samples=3)",
        "30 labels; noise count is explicitly measurable",
        f"{len(labels_by_name['dbscan_eps_0_45'])} labels; noise={base_noise}",
        len(labels_by_name["dbscan_eps_0_45"]) == 30 and 0 <= base_noise <= 30)
    add("CL-03", "PCA(n_components=2) on 30 scaled points",
        "Coordinate shape is (30, 2); two explained-variance ratios sum approximately to 1",
        f"shape={coords.shape}; ratio_sum={sum(pca_ratios):.8f}",
        coords.shape == (30, 2) and np.isclose(sum(pca_ratios), 1.0, atol=1e-6))
    add("CL-04", "Boundary case: DBSCAN(eps=0.01, min_samples=3) on same scaled points",
        "Very small neighborhoods should mark every point as noise for this separated sample",
        f"noise={int(np.sum(DBSCAN(eps=0.01, min_samples=3).fit_predict(scaled) == -1))}/30",
        int(np.sum(DBSCAN(eps=0.01, min_samples=3).fit_predict(scaled) == -1)) == 30)
    add("CL-05", "Controlled variation: DBSCAN eps 0.45 -> 0.15; min_samples remains 3",
        "Changing eps is reflected in recorded labels/noise counts; labels need not be numerically comparable",
        f"noise changed from {base_noise} to {varied_noise}",
        len(varied) == 30 and np.isfinite(varied).all() and varied_noise > base_noise)
    add("CL-06", "KMeans and hierarchical cluster summaries in original units",
        "Each method's non-noise cluster counts sum to 30",
        "KMeans total=" + str(sum(v["count"] for k, v in cluster_summary(labels_by_name["kmeans"], X).items() if k != "noise")) +
        "; hierarchical total=" + str(sum(v["count"] for k, v in cluster_summary(labels_by_name["hierarchical"], X).items() if k != "noise")),
        sum(v["count"] for k, v in cluster_summary(labels_by_name["kmeans"], X).items() if k != "noise") == 30 and
        sum(v["count"] for k, v in cluster_summary(labels_by_name["hierarchical"], X).items() if k != "noise") == 30)
    write_csv(OUT / "test_report.csv", tests,
              ["case_id", "input", "expected_behavior", "actual_behavior", "result"])

    print("SHOPPING CLUSTERING: 30 SYNTHETIC POINTS; SEED=42; FEATURES SCALED")
    for name, labels in labels_by_name.items():
        print(name, "counts", {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))})
        print(name, "original-unit summaries", cluster_summary(labels, X))
    print("PCA shape", coords.shape, "variance ratios", np.round(pca_ratios, 5))
    print("DBSCAN eps variation: noise", base_noise, "->", varied_noise)
    print("TEST REPORT", [(t["case_id"], t["result"]) for t in tests])
    return tests


if __name__ == "__main__":
    classification_experiments()
    clustering_experiments()
    print(f"Evidence saved under: {ROOT}")
