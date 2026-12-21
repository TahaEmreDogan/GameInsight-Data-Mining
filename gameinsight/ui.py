from html import escape
from pathlib import Path
import streamlit as st

LOGO = '<svg width="25" height="25" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M8 7h8c3 0 4 3 5 7s-1 5-3 3l-3-3H9l-3 3c-2 2-4 1-3-3s2-7 5-7Z"/><path d="M7 10v4m-2-2h4m6-1h.1m3 2h.1"/></svg>'
ART = '''<svg class="gi-art" viewBox="0 0 300 180" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
<defs><linearGradient id="orb" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#ae81ff"/><stop offset="1" stop-color="#44d9dc"/></linearGradient><pattern id="grid" width="22" height="22" patternUnits="userSpaceOnUse"><path d="M22 0H0V22" fill="none" stroke="#748ac0" stroke-opacity=".19"/></pattern></defs>
<rect width="300" height="180" fill="url(#grid)"/>
<g transform="translate(165 92) rotate(-22)" fill="none" stroke="url(#orb)">
<ellipse rx="92" ry="43" stroke-opacity=".45"/><ellipse rx="76" ry="36" stroke-opacity=".65"/><ellipse rx="57" ry="28"/><ellipse rx="38" ry="19" stroke-opacity=".7"/>
<ellipse rx="43" ry="58" stroke-opacity=".4"/><path d="M-95 0H95M0-64V64" stroke-opacity=".35" stroke-dasharray="3 5"/>
<circle cx="57" cy="-25" r="4" fill="#67e3dc" stroke="none"/><circle cx="-71" cy="15" r="4" fill="#b68aff" stroke="none"/>
<path d="M-15 7V-2m10 9V-12m10 19V-7m10 14V-19" stroke-width="4" stroke-linecap="round"/>
</g></svg>'''
ICONS = {"Genel Bakış":"◈","Veri Seti":"▤","Veri Ön İşleme":"⚙","Başarı Tahmini":"✦",
         "Algoritma Laboratuvarı":"⌘","Oyun Kümeleme":"◉","Birliktelik Analizi":"⛓",
         "Algoritma Karşılaştırma":"▥","Raporlar":"▧"}
DESCRIPTIONS = {
    "Veri Seti":"Steam kayıtlarını inceleyin ve temizlenmiş veriyi dışa aktarın.",
    "Veri Ön İşleme":"Verinin nasıl hazırlandığını ve eksik değerleri inceleyin.",
    "Başarı Tahmini":"Oyun özelliklerinden kullanıcı beğeni sınıfını tahmin edin.",
    "Algoritma Laboratuvarı":"Algoritmaların hesaplarını ve karar yapılarını keşfedin.",
    "Oyun Kümeleme":"Benzer oyunları gruplandırın ve kümeleri görselleştirin.",
    "Birliktelik Analizi":"Oyun özellikleri arasındaki ilişkileri keşfedin.",
    "Algoritma Karşılaştırma":"Modelleri ortak test verisi üzerinde karşılaştırın.",
    "Raporlar":"Deney sonuçlarını inceleyin ve indirin."}

def html(content):
    st.markdown(content, unsafe_allow_html=True)

def styles():
    html(Path(__file__).with_name("theme.html").read_text(encoding="utf-8"))

def brand():
    html(f'<div class="gi-brand"><div class="gi-logo">{LOGO}</div><div><b>GameInsight</b><small>STEAM ANALYTICS</small></div></div><div class="gi-side-label">ÇALIŞMA ALANI</div>')

def heading(page):
    if page == "Genel Bakış":
        html(f'<div class="gi-hero">{ART}<div class="gi-hero-content"><span class="gi-pill">● &nbsp; STEAM ANALYTICS</span><h1>Genel Bakış</h1><p>Steam oyun dünyasının veriye dayalı görünümü.</p></div></div>')
    else:
        html(f'<div class="gi-heading"><span class="gi-eyebrow">GAMEINSIGHT / ÇALIŞMA ALANI</span><h1>{escape(page)}</h1><p>{escape(DESCRIPTIONS.get(page,""))}</p></div>')

def section(text):
    html(f'<div class="gi-section">{escape(text)}</div>')

def stat(label, value, note, icon):
    html(f'<div class="gi-stat"><div class="gi-stat-top">{escape(label)}<span class="gi-stat-icon">{escape(icon)}</span></div><div class="gi-stat-value">{escape(str(value))}</div><div class="gi-stat-note">{escape(note)}</div></div>')

def chart_style(fig):
    fig.update_layout(template="plotly_dark",paper_bgcolor="#111a2d",plot_bgcolor="#111a2d",
        font=dict(family="Segoe UI, sans-serif",color="#dbe4f4",size=12),
        colorway=["#9675ff","#43d9cf","#4da8ff","#f3ad69"],
        margin=dict(l=22,r=22,t=42,b=28),legend=dict(orientation="h",y=-.15),
        hoverlabel=dict(bgcolor="#202b43"))
    fig.update_xaxes(gridcolor="#25324b",zerolinecolor="#25324b")
    fig.update_yaxes(gridcolor="#25324b",zerolinecolor="#25324b")
    return fig
