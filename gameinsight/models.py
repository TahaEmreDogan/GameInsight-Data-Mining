import time
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from .data import features
from .trees import TeachingTree

class TokenEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.encoder_ = MultiLabelBinarizer()
        self.encoder_.fit([str(s).split("|") if s else [] for s in np.asarray(X).ravel()])
        self.index_ = {v:i for i,v in enumerate(self.encoder_.classes_)}
        return self
    def transform(self, X):
        result = np.zeros((len(X), len(self.index_)))
        for i,s in enumerate(np.asarray(X).ravel()):
            for v in str(s).split("|"):
                if v in self.index_: result[i,self.index_[v]] = 1
        return result

def transformer():
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                              ("scale", StandardScaler())]), ["price","required_age","achievements"]),
        *[(c, TokenEncoder(), [c]) for c in ["genres","platforms","categories"]]
    ], sparse_threshold=0)

def estimator(name, depth=5, neighbors=5, metric="euclidean", trees=100, learning_rate=.1):
    if name in ["id3","c45","gini","twoing"]:
        return TeachingTree(name, max_depth=depth)
    if name == "knn": return KNeighborsClassifier(n_neighbors=neighbors, metric=metric)
    if name == "rf": return RandomForestClassifier(n_estimators=trees, max_depth=depth, random_state=42, n_jobs=-1)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=trees, max_depth=depth, learning_rate=learning_rate,
                             random_state=42, n_jobs=2, eval_metric="mlogloss")
    raise ValueError("Bilinmeyen algoritma")

def split_data(df):
    df = df[df.rating_class.notna()]
    y = df.rating_class.astype(str)
    if len(y) < 12 or y.value_counts().min() < 2 or y.nunique() < 2:
        raise ValueError("Eğitim için en az iki sınıf ve her sınıfta en az iki güvenilir kayıt gerekir.")
    try:
        return train_test_split(features(df), y, test_size=.25, random_state=42, stratify=y)
    except ValueError as e:
        raise ValueError("Sınıflı bölünme için yeterli kayıt yok.") from e

def train(split, name, params=None):
    xtr, xte, ytr, yte = split
    # Encode labels consistently for XGBoost and all other models.
    classes = sorted(ytr.unique())
    mapping = {v:i for i,v in enumerate(classes)}
    yt = ytr.map(mapping).to_numpy()
    ye = yte.map(mapping).to_numpy()
    model = Pipeline([("features", transformer()), ("model", estimator(name, **(params or {})))])
    start = time.perf_counter()
    model.fit(xtr, yt)
    fit_time = time.perf_counter() - start
    start = time.perf_counter()
    pred = model.predict(xte)
    pred_time = time.perf_counter() - start
    p,r,f,_ = precision_recall_fscore_support(ye, pred, average="macro", zero_division=0)
    metrics = dict(accuracy=accuracy_score(ye,pred), precision=p, recall=r, f1=f,
                   train_seconds=fit_time, predict_seconds=pred_time)
    return model, classes, metrics, confusion_matrix(ye,pred,labels=range(len(classes)))
