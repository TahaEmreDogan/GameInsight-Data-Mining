import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from .data import features, tokens
from .models import transformer

def cluster(df, k=4, method="kmeans", limit=1500):
    sample = df.sample(min(len(df), limit), random_state=42).copy()
    if not 2 <= k < len(sample): raise ValueError("Küme sayısı 2 ile örneklem boyutundan küçük olmalı.")
    x = transformer().fit_transform(features(sample))
    if method == "kmeans":
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
        labels = model.labels_
        extra = [(i, KMeans(n_clusters=i,n_init=5,random_state=42).fit(x).inertia_)
                 for i in range(2, min(8,len(sample)-1)+1)]
    else:
        z = linkage(x, method="single", metric="euclidean")
        labels = cut_tree(z, n_clusters=k).ravel()
        extra = z
    score = silhouette_score(x, labels, sample_size=min(1000,len(x)), random_state=42) if 1 < len(set(labels)) < len(x) else np.nan
    coords = PCA(n_components=2, random_state=42).fit_transform(x)
    sample["cluster"] = labels
    sample["x"], sample["y"] = coords[:,0], coords[:,1]
    return sample, score, extra

def rules(df, support=.05, confidence=.6):
    from mlxtend.preprocessing import TransactionEncoder
    from mlxtend.frequent_patterns import apriori, association_rules
    transactions = []
    for _, row in df.iterrows():
        transactions.append(sorted(set(f"{col}:{v}" for col in ["genres","categories","platforms"] for v in tokens(row[col]))))
    if not transactions: raise ValueError("İşlenecek kayıt yok.")
    te = TransactionEncoder()
    matrix = te.fit(transactions).transform(transactions, sparse=True)
    basket = pd.DataFrame.sparse.from_spmatrix(matrix, columns=te.columns_)
    frequent = apriori(basket, min_support=support, use_colnames=True, max_len=3)
    if frequent.empty or not frequent.itemsets.map(len).ge(2).any():
        return pd.DataFrame(columns=["antecedents","consequents","support","confidence","lift"])
    result = association_rules(frequent, metric="confidence", min_threshold=confidence, num_itemsets=len(df))
    return result[["antecedents","consequents","support","confidence","lift"]].sort_values("lift", ascending=False)
