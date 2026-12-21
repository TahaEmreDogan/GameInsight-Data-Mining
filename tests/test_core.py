import numpy as np
import pandas as pd
import pytest
from gameinsight.data import clean, tokens, features
from gameinsight.trees import entropy, gini, twoing, TeachingTree
from gameinsight.models import split_data, train
from gameinsight.analysis import cluster, rules

@pytest.fixture
def data():
    rows = []
    for i in range(90):
        level = i % 3
        rows.append(dict(appid=i,name=f"Test {i}",price=level*10+1,required_age=0,
                         achievements=level*5,genres=["Action" if level==0 else "RPG"],
                         platforms=["Windows"],categories=["Single-player"],
                         positive_ratings=[30,70,95][level],negative_ratings=[70,30,5][level]))
    return clean(pd.DataFrame(rows))

def test_math():
    y = np.array([0,0,1,1])
    assert entropy(y) == pytest.approx(1)
    assert gini(y) == pytest.approx(.5)
    assert twoing(y, np.array([True,True,False,False])) == pytest.approx(.25)

def test_clean(data):
    assert set(data.rating_class) == {"Düşük","Orta","Yüksek"}
    assert "positive_ratings" not in features(data)
    assert tokens("{'windows': True, 'linux': False}") == ["windows"]
    with pytest.raises(ValueError, match="Eksik"): clean(pd.DataFrame())

def test_low_reviews(data):
    raw = data.iloc[:1].copy()
    raw["positive_ratings"], raw["negative_ratings"] = 0, 0
    assert clean(raw).rating_class.isna().all()

@pytest.mark.parametrize("criterion", ["id3","c45","gini","twoing"])
def test_trees(criterion):
    x = np.array([[0],[0],[1],[1],[2],[2]] * 3)
    y = np.array([0,0,1,1,2,2] * 3)
    model = TeachingTree(criterion, min_samples_leaf=2).fit(x,y)
    assert np.mean(model.predict(x)==y) > .8
    assert np.allclose(model.predict_proba(x).sum(axis=1),1)

@pytest.mark.parametrize("name", ["id3","c45","gini","twoing","knn","rf","xgb"])
def test_training(data,name):
    model, classes, metrics, cm = train(split_data(data), name, dict(depth=3,trees=20))
    assert 0 <= metrics["accuracy"] <= 1
    assert cm.shape == (len(classes),len(classes))

def test_clustering(data):
    for method in ["kmeans","single"]:
        sample, score, extra = cluster(data,2,method,limit=60)
        assert len(sample)==60 and sample.cluster.nunique()==2

def test_rules(data):
    result = rules(data,.1,.5)
    assert len(result)>0
    assert result.confidence.between(0,1).all()
