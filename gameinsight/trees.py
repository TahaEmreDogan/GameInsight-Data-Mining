"""Small educational trees. Numeric thresholds are learned on training data."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

def entropy(y):
    if not len(y): return 0.
    p = np.bincount(np.asarray(y, dtype=int))
    p = p[p > 0] / len(y)
    return float(-np.sum(p * np.log2(p)))

def gini(y):
    if not len(y): return 0.
    p = np.bincount(np.asarray(y, dtype=int)) / len(y)
    return float(1 - p @ p)

def twoing(y, mask):
    if not mask.any() or mask.all(): return 0.
    n = int(max(y)) + 1
    a, b = np.bincount(y[mask], minlength=n), np.bincount(y[~mask], minlength=n)
    return float((mask.mean() * (~mask).mean()) * np.abs(a/a.sum() - b/b.sum()).sum()**2 / 4)

class TeachingTree(ClassifierMixin, BaseEstimator):
    def __init__(self, criterion="id3", max_depth=4, min_samples_leaf=5):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y = np.unique(y, return_inverse=True)
        self.edges_ = []
        if self.criterion == "id3":
            self.edges_ = [np.unique(np.quantile(X[:, j], [.25,.5,.75])) for j in range(X.shape[1])]
            X = self._bin(X)
        self.tree_ = self._grow(X, y, 0)
        return self

    def _bin(self, X):
        return np.column_stack([np.searchsorted(e, X[:, j], side="left") for j,e in enumerate(self.edges_)])

    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=len(self.classes_))
        node = {"counts": counts, "prediction": int(counts.argmax())}
        if depth >= self.max_depth or len(np.unique(y)) < 2: return node
        best, choice = 1e-12, None
        parent = gini(y) if self.criterion == "gini" else entropy(y)
        for j in range(X.shape[1]):
            col = X[:, j]
            if self.criterion == "id3":
                vals = np.unique(col)
                groups = [col == v for v in vals]
                candidates = [(list(vals), groups)]
            else:
                vals = np.unique(col)
                if len(vals) > 25:
                    vals = np.unique(np.quantile(col, np.linspace(0, 1, 25)))
                cuts = (vals[:-1] + vals[1:]) / 2
                candidates = [(float(t), [col <= t, col > t]) for t in cuts]
            for split, groups in candidates:
                if len(groups) < 2 or any(m.sum() < self.min_samples_leaf for m in groups): continue
                weights = [m.mean() for m in groups]
                if self.criterion == "twoing":
                    score = twoing(y, groups[0])
                else:
                    impurity = gini if self.criterion == "gini" else entropy
                    score = parent - sum(w * impurity(y[m]) for w,m in zip(weights, groups))
                    if self.criterion == "c45":
                        split_info = -sum(w * np.log2(w) for w in weights)
                        score = score / split_info if split_info else 0
                if score > best:
                    best, choice = score, (j, split, groups)
        if choice:
            j, split, groups = choice
            node.update(feature=j, split=split, score=best,
                        children=[self._grow(X[m], y[m], depth+1) for m in groups])
        return node

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if self.criterion == "id3": X = self._bin(X)
        out = []
        for row in X:
            node = self.tree_
            while "children" in node:
                value = row[node["feature"]]
                if self.criterion == "id3":
                    vals = node["split"]
                    if value not in vals: break
                    k = vals.index(value)
                else:
                    k = int(value > node["split"])
                node = node["children"][k]
            c = node["counts"]
            out.append(c / c.sum())
        return np.asarray(out)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
