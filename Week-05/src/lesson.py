"""Reproduction of the Sheet 3 hands-on walkthrough."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X, y = load_iris(return_X_y=True)
a, b, c, d = train_test_split(X, y, random_state=42, stratify=y)
for model in [RandomForestClassifier(random_state=42), AdaBoostClassifier(random_state=42), GradientBoostingClassifier(random_state=42)]:
    model.fit(a, c)
    print(type(model).__name__, model.score(b, d))

Z = StandardScaler().fit_transform(X)
for cluster in [KMeans(3, n_init=10, random_state=42), DBSCAN(eps=.6), AgglomerativeClustering(3)]:
    print(type(cluster).__name__, cluster.fit_predict(Z)[:10])
print(PCA(2).fit_transform(Z).shape)
