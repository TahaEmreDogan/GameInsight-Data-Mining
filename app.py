import io
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram
from gameinsight.data import clean, sample_input, tokens
from gameinsight.models import split_data, train
from gameinsight.analysis import cluster, rules
from gameinsight.trees import entropy, gini, twoing

st.set_page_config(page_title="GameInsight", page_icon="🎮", layout="wide")
from gameinsight import ui
ui.styles()
with st.sidebar:
    ui.brand()
    page = st.radio("Çalışma alanı", list(ui.ICONS), label_visibility="collapsed",
                    format_func=lambda v: f"{ui.ICONS[v]}   {v}")
    st.divider()
    ui.html('<div class="gi-side-label">VERİ & AYARLAR</div>')
upload = st.sidebar.file_uploader("Steam CSV yükle", type=["csv"])
with st.sidebar.expander("Sınıflandırma eşikleri"):
    low = st.number_input("Düşük / orta eşiği", 0., .99, .60, .01)
    high = st.number_input("Orta / yüksek eşiği", .01, 1., .85, .01)
    minimum = st.number_input("En az yorum", 1, 100000, 20)
raw = None
try:
    if upload is not None:
        raw = pd.read_csv(upload)
    else:
        from pathlib import Path
        files = sorted(Path("data/raw").glob("*.csv"))
        if files: raw = pd.read_csv(files[0])
    df = clean(raw, low, high, minimum) if raw is not None else None
except (ValueError, pd.errors.ParserError, UnicodeError) as e:
    st.error(str(e))
    df = None

ui.heading(page)
if df is None:
    st.info("Analiz için sol menüden gerçek Steam CSV dosyanızı yükleyin veya data/raw klasörüne ekleyin.")
    st.markdown("[Veri kaynağı · Kaggle Steam Store Games](https://www.kaggle.com/nikdavis/steam-store-games)")
    st.stop()

import hashlib
fingerprint = (hashlib.sha256(pd.util.hash_pandas_object(raw, index=True).values.tobytes()).hexdigest(), low, high, minimum)
if st.session_state.get("fingerprint") != fingerprint:
    for key in ["results", "comparison"]:
        st.session_state.pop(key, None)
    st.session_state["fingerprint"] = fingerprint

def plot(fig):
    st.plotly_chart(ui.chart_style(fig), width="stretch")

names = {"ID3":"id3","C4.5":"c45","Gini":"gini","Twoing":"twoing","KNN":"knn","Random Forest":"rf","XGBoost":"xgb"}
def params():
    depth = st.slider("Maksimum derinlik", 1, 10, 4)
    neighbors = st.slider("Komşu sayısı", 1, 25, 5)
    metric = st.selectbox("Uzaklık", ["euclidean","manhattan"])
    trees = st.slider("Ağaç sayısı", 20, 300, 100)
    rate = st.slider("Öğrenme oranı", .01, .5, .1)
    return dict(depth=depth,neighbors=neighbors,metric=metric,trees=trees,learning_rate=rate)

def experiment(name, p):
    # Cap expensive educational trees using a reproducible stratified sample.
    from sklearn.model_selection import train_test_split
    eligible = df[df.rating_class.notna()]
    if len(eligible) > 3000:
        eligible, _ = train_test_split(eligible, train_size=3000, stratify=eligible.rating_class, random_state=42)
    return train(split_data(eligible), names[name], p)

def feature_labels(model):
    t = model.named_steps["features"]
    labels = ["price", "required_age", "achievements"]
    for col in ["genres","platforms","categories"]:
        labels.extend(f"{col}: {v}" for v in t.named_transformers_[col].encoder_.classes_)
    return labels

def show_tree(root, labels, classes):
    nodes, edges = [], []
    def visit(node, depth, parent=None):
        idx = len(nodes)
        nodes.append(dict(depth=depth, label=labels[node["feature"]] if "feature" in node else classes[node["prediction"]]))
        if parent is not None: edges.append((parent,idx))
        if depth < 3:
            for child in node.get("children",[]): visit(child,depth+1,idx)
    visit(root,0)
    levels = {}
    for i,n in enumerate(nodes): levels.setdefault(n["depth"],[]).append(i)
    xy = {}
    for depth, ids in levels.items():
        for j,i in enumerate(ids): xy[i] = ((j+1)/(len(ids)+1),-depth)
    fig = go.Figure()
    for a,b in edges:
        fig.add_trace(go.Scatter(x=[xy[a][0],xy[b][0]],y=[xy[a][1],xy[b][1]],mode="lines",line=dict(color="#64748b"),showlegend=False))
    fig.add_trace(go.Scatter(x=[xy[i][0] for i in range(len(nodes))],y=[xy[i][1] for i in range(len(nodes))],
        text=[n["label"] for n in nodes],mode="markers+text",textposition="top center",marker=dict(size=12,color="#8b5cf6"),showlegend=False))
    fig.update_layout(title="Karar ağacı · ilk 3 seviye",xaxis_visible=False,yaxis_visible=False,height=400)
    plot(fig)

if page == "Genel Bakış":
    genres = sorted({g for row in df.genres for g in row})
    selected = st.multiselect("Tür filtresi", genres)
    view = df[df.genres.map(lambda x: bool(set(x) & set(selected)))] if selected else df
    platforms = sorted({v for row in df.platforms for v in row})
    chosen = st.multiselect("Platform filtresi", platforms)
    if chosen:
        view = view[view.platforms.map(lambda x: bool(set(x) & set(chosen)))]
    counts = pd.Series([g for row in view.genres for g in row], dtype=str).value_counts().head(12)
    a,b,c,d = st.columns(4)
    with a: ui.stat("Toplam oyun", f"{len(view):,}".replace(",","."), "Filtrelenen kayıtlar", "▤")
    with b: ui.stat("Ortalama fiyat", f"${view.price.mean():.2f}" if view.price.notna().any() else "—", "USD · geçerli fiyatlar", "$")
    with c: ui.stat("En yaygın tür", counts.index[0] if len(counts) else "—", "Tür dağılımı", "◈")
    with d: ui.stat("Etiketli oyun", f"{view.rating_class.notna().sum():,}".replace(",","."), "Yorum eşiğini geçen", "✦")
    ui.section("Dağılımlar")
    l,r = st.columns([1.15,1])
    with l:
        with st.container(border=True):
            st.markdown("**Oyun türleri**")
            st.caption("En sık görülen 12 tür")
            if len(counts):
                fig = px.bar(x=counts.values,y=counts.index,orientation="h",labels={"x":"Oyun","y":"Tür"},color_discrete_sequence=["#9675ff"])
                fig.update_yaxes(categoryorder="total ascending")
                fig.update_layout(height=410, showlegend=False)
                plot(fig)
    with r:
        with st.container(border=True):
            st.markdown("**Beğeni sınıfları**")
            st.caption("Pozitif yorum oranına göre dağılım")
            dist = view.rating_class.fillna("Yetersiz yorum").value_counts()
            fig = px.pie(names=dist.index,values=dist.values,hole=.68,color_discrete_sequence=["#9675ff","#43d9cf","#4da8ff","#687795"])
            fig.update_traces(textinfo="percent",marker=dict(line=dict(color="#111a2d",width=3)))
            fig.update_layout(height=410,legend=dict(orientation="h",y=-.12))
            plot(fig)
elif page == "Veri Seti":
    a,b = st.columns(2)
    with a: ui.stat("Ham kayıt", f"{len(raw):,}", "Kaynak CSV", "▤")
    with b: ui.stat("Temiz kayıt", f"{len(df):,}", "Tekrarlar kaldırıldı", "✦")
    st.dataframe(df, width="stretch")
    st.download_button("Temiz CSV indir", df.to_csv(index=False), "clean.csv", "text/csv")
elif page == "Veri Ön İşleme":
    st.write("AppID tekrarları kaldırılır, sayılar ve tarihler dönüştürülür, liste alanları ayrıştırılır. Yorum sayısı sınırın altındaki kayıtlar sınıflandırmadan çıkarılır.")
    st.dataframe(pd.DataFrame({"Ham eksik":raw.isna().sum(),"Temiz eksik":df.isna().sum()}).fillna(0).astype(int))
    st.write(f"Kaldırılan tekrar: {len(raw)-len(df)}")
    st.dataframe(df[["name","positive_ratio","rating_class"]].head(30))
    st.write("Sayısal medyan ve ölçekleme ile çoklu etiket kodlama yalnızca eğitim verisine uydurulur.")
elif page in ["Başarı Tahmini","Algoritma Laboratuvarı"]:
    name = st.selectbox("Algoritma", list(names))
    if page == "Algoritma Laboratuvarı":
        descriptions = {"ID3":"Entropi azalması · H(Y) − Σ pᵢH(Yᵢ). Sayılar eğitim çeyreklikleriyle ayrıklaştırılır.",
        "C4.5":"Kazanç oranı · IG / H(bölünme). Sürekli eşikler denenir, budama uygulanmaz.",
        "Gini":"Safsızlık · 1 − Σ pᵢ².",
        "Twoing":"Bölünme skoru · P(L)P(R)/4 × (Σ |p(k|L) − p(k|R)|)².",
        "KNN":"Ölçeklenmiş özelliklerde en yakın komşuların oyu.",
        "Random Forest":"Rastgele örnek ve özelliklerle eğitilen ağaçların oyu.",
        "XGBoost":"Ardışık ağaçlarla çok sınıflı kaybın azaltılması."}
        st.info(descriptions[name])
        demo = np.array([0,0,1,1,2,2])
        mask = np.array([True,True,True,False,False,False])
        st.write(f"Örnek entropi {entropy(demo):.3f} · Gini {gini(demo):.3f} · Twoing {twoing(demo,mask):.3f}")
        if name == "ID3":
            left = np.array([0,0,1])
            right = np.array([1,2,2])
            gain = entropy(demo) - (entropy(left) + entropy(right))/2
            st.write(f"Örnek bilgi kazancı: {gain:.3f} bit")
    with st.expander("Model parametreleri", expanded=True):
        p = params()
    if page == "Başarı Tahmini":
        price = st.number_input("Fiyat", 0., 1000., 19.99)
        age = st.number_input("Yaş sınırı", 0, 99, 0)
        ach = st.number_input("Başarım sayısı", 0, 10000, 50)
        def choices(col):
            return sorted({v for row in df[col] for v in row})
        genre = st.multiselect("Türler", choices("genres"))
        platform = st.multiselect("Platformlar", choices("platforms"))
        category = st.multiselect("Kategoriler", choices("categories"))
        compare = st.multiselect("Tahmin için ek algoritmalar", [n for n in names if n != name])
    if st.button("Eğit ve çalıştır", type="primary"):
        try:
            model, classes, metrics, cm = experiment(name,p)
            st.json(metrics)
            plot(px.imshow(cm, x=classes,y=classes,labels={"x":"Tahmin","y":"Gerçek"},text_auto=True))
            if name == "Random Forest":
                labels = feature_labels(model)
                importance = pd.DataFrame({"özellik":labels,"önem":model[-1].feature_importances_}).nlargest(15,"önem")
                plot(px.bar(importance,x="önem",y="özellik",orientation="h"))
            if page == "Algoritma Laboratuvarı" and hasattr(model[-1], "tree_"):
                show_tree(model[-1].tree_, feature_labels(model), classes)
            if page == "Başarı Tahmini":
                x = sample_input(price,age,ach,genre,platform,category)
                st.success("Tahmin: " + classes[int(model.predict(x)[0])])
                st.write(dict(zip(classes,model.predict_proba(x)[0].round(3))))
                predictions = [{"Algoritma":name,"Tahmin":classes[int(model.predict(x)[0])]}]
                for other in compare:
                    other_model, other_classes, _, _ = experiment(other,p)
                    predictions.append({"Algoritma":other,"Tahmin":other_classes[int(other_model.predict(x)[0])]})
                st.dataframe(pd.DataFrame(predictions))
            st.session_state.setdefault("results", {})[name] = metrics
        except (ValueError, ImportError) as e: st.error(str(e))
elif page == "Oyun Kümeleme":
    method = st.selectbox("Yöntem", ["kmeans","single"])
    k = st.slider("Küme sayısı", 2, 10, 4)
    if st.button("Kümele", type="primary"):
        try:
            sample, score, extra = cluster(df,k,method)
            st.write(f"Örneklem: {len(sample)} · Silhouette: {score:.3f}")
            plot(px.scatter(sample,x="x",y="y",color=sample.cluster.astype(str),hover_name="name",labels={"color":"Küme"}))
            st.dataframe(sample.groupby("cluster").agg(oyun=("appid","size"),ortalama_fiyat=("price","mean")))
            st.dataframe(sample.groupby("cluster").genres.apply(lambda rows: pd.Series([v for row in rows for v in row],dtype=str).value_counts().head(3).to_dict()))
            if method == "kmeans":
                plot(px.line(pd.DataFrame(extra,columns=["k","inertia"]),x="k",y="inertia",title="Elbow"))
            else:
                d = dendrogram(extra,no_plot=True,truncate_mode="lastp",p=30)
                fig = go.Figure()
                for xs,ys in zip(d["icoord"],d["dcoord"]):
                    fig.add_trace(go.Scatter(x=xs,y=ys,mode="lines",showlegend=False))
                plot(fig)
        except ValueError as e: st.error(str(e))
elif page == "Birliktelik Analizi":
    s = st.slider("Minimum support", .01, .5, .05)
    c = st.slider("Minimum confidence", .1, 1., .6)
    if st.button("Kuralları hesapla", type="primary"):
        try:
            sample = df.sample(min(10000,len(df)),random_state=42)
            st.caption(f"Analiz edilen kayıt: {len(sample)} · En fazla 3 öğeli birliktelikler")
            result = rules(sample,s,c)
            for col in ["antecedents","consequents"]:
                result[col] = result[col].map(lambda x: ", ".join(sorted(x)))
            st.write(f"Kural sayısı: {len(result)}")
            st.dataframe(result)
            if len(result): plot(px.scatter(result,x="support",y="confidence",size="lift",hover_data=["antecedents","consequents"]))
            st.download_button("Kuralları indir", result.to_csv(index=False),"rules.csv")
        except (ValueError, ImportError) as e: st.error(str(e))
elif page == "Algoritma Karşılaştırma":
    selected = st.multiselect("Algoritmalar", list(names), default=["Gini","KNN","Random Forest"])
    with st.expander("Model parametreleri", expanded=True):
        p = params()
    if st.button("Ortak bölünmede karşılaştır", type="primary"):
        results = {}
        for name in selected:
            try:
                _,_,m,_ = experiment(name,p)
                results[name] = m
            except (ValueError, ImportError) as e: st.error(f"{name}: {e}")
        st.session_state["comparison"] = results
    if st.session_state.get("comparison"):
        table = pd.DataFrame(st.session_state["comparison"]).T
        st.caption("Precision, recall ve F1 için macro ortalama. Sabit rastgele tohum ve en fazla 3000 kayıt.")
        st.dataframe(table)
        plot(px.bar(table.reset_index().melt(id_vars="index",value_vars=["accuracy","precision","recall","f1"]),x="index",y="value",color="variable",barmode="group"))
        st.download_button("Karşılaştırmayı indir",table.to_csv(),"comparison.csv")
elif page == "Raporlar":
    results = st.session_state.get("comparison") or st.session_state.get("results",{})
    if results:
        st.dataframe(pd.DataFrame(results).T)
        st.download_button("Deney raporu indir",json.dumps(results,ensure_ascii=False,indent=2),"report.json","application/json")
    else: st.info("Rapor için önce bir sınıflandırma deneyi çalıştırın.")
