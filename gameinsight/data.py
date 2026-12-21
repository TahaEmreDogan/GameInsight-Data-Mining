import ast
import numpy as np
import pandas as pd

REQUIRED = {"appid", "name", "positive_ratings", "negative_ratings", "price", "genres", "platforms", "categories"}
NUMERIC = ["price", "required_age", "achievements", "positive_ratings", "negative_ratings"]

def tokens(value):
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip() for x in value if str(x).strip()]
    if value is None or pd.isna(value):
        return []
    s = str(value).strip()
    if not s:
        return []
    if s.startswith(("[", "{", "(")):
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, dict):
                return [str(k) for k, v in obj.items() if v]
            if isinstance(obj, (list, tuple, set)):
                return [str(x).strip() for x in obj if str(x).strip()]
        except (ValueError, SyntaxError):
            pass
    return [x.strip() for x in s.replace(";", ",").split(",") if x.strip()]

def clean(raw, low=.6, high=.85, min_reviews=20):
    if not 0 <= low < high <= 1 or min_reviews < 1:
        raise ValueError("Eşikler 0 ≤ düşük < yüksek ≤ 1 ve yorum alt sınırı ≥ 1 olmalı.")
    missing = REQUIRED - set(raw.columns)
    if missing:
        raise ValueError("Eksik sütunlar: " + ", ".join(sorted(missing)))
    df = raw.drop_duplicates("appid").copy()
    for col in NUMERIC:
        if col not in df:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] < 0, col] = np.nan
    for col in ["genres", "categories", "platforms"]:
        df[col] = df[col].map(tokens)
    if "release_date" in df:
        df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce", format="mixed")
    total = df.positive_ratings + df.negative_ratings
    df["positive_ratio"] = df.positive_ratings / total.where(total > 0)
    df["rating_class"] = pd.cut(df.positive_ratio, [-np.inf, low, high, np.inf],
                               labels=["Düşük", "Orta", "Yüksek"], right=False).astype(object)
    df.loc[total.isna() | (total < min_reviews), "rating_class"] = None
    return df

def features(df):
    # Only pre-release characteristics are used.
    x = df.reindex(columns=["price", "required_age", "achievements", "genres", "platforms", "categories"]).copy()
    for col in ["price", "required_age", "achievements"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    for col in ["genres", "platforms", "categories"]:
        x[col] = x[col].map(lambda v: "|".join(tokens(v)))
    return x

def sample_input(price, age, achievements, genres, platforms, categories):
    return features(pd.DataFrame([dict(price=price, required_age=age, achievements=achievements,
                                      genres=genres, platforms=platforms, categories=categories)]))
