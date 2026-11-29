"""
Dashboard Analisis Pelanggan - PT Santapan Nusantara Retail
Jalankan : streamlit run dashboard_statistik.py
Prasyarat: output_stat/clean_dataset.csv (dari analisis_statistik.py), aturan_rekomendasi.py,
           dan .streamlit/config.toml di folder yang sama.
"""
import inspect
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Dashboard Pelanggan", layout="wide")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

try:
    from aturan_rekomendasi import CAT_LABEL, CHANNELS, MIN_N, aturan_tabel, hasilkan, ringkas
except ImportError as e:
    st.warning(f"File aturan_rekomendasi.py tidak ditemukan atau gagal dimuat: {e}")
    st.stop()

DATA = HERE / "output_stat" / "clean_dataset.csv"

SEG = ["S1 Premium Tanpa Anak", "S2 Keluarga Premium", "S3 Profesional Muda", "S4 Rumah Tangga Terawas"]
# Palet nada tengah: terbaca di latar gelap maupun terang, tanpa merah
BLUE, TEAL, GREEN, AMBER, LAV, SLATE = "#4F8FD6", "#2FB5A3", "#8AB17D", "#E9C46A", "#B8A9C9", "#94A3B8"
SEG_COLOR = dict(zip(SEG, [BLUE, TEAL, AMBER, SLATE]))
CAT_COLOR = [BLUE, TEAL, GREEN, AMBER, LAV, SLATE]
CH_COLOR = [BLUE, TEAL, AMBER]
QUARTILES = ["Q1", "Q2", "Q3", "Q4"]
Q_LABEL = {"Q1": "Q1 (terendah)", "Q2": "Q2", "Q3": "Q3", "Q4": "Q4 (tertinggi)"}
CATS = list(CAT_LABEL)
EDU_ORDER = ["Basic", "2n Cycle", "Graduation", "Master", "PhD"]
AGE_BINS = [0, 30, 40, 50, 60, 70, 200]
AGE_LABELS = ["< 30", "30-39", "40-49", "50-59", "60-69", "70+"]
DARK_TXT = "#0F172A"
# Ukuran font seragam untuk semua plot
FS_TITLE, FS_AXIS, FS_TICK = 16, 13, 12   # judul plot, judul sumbu, label tick/angka


# ----------------------------------------------------------------- tema (terang/gelap)
def tema() -> dict:
    try:
        tipe = st.context.theme.type
    except Exception:
        tipe = None
    if tipe == "dark":
        return dict(ink="#E5E7EB", grid="rgba(148,163,184,0.22)", hover_bg="#1F2937", hover_ink="#F9FAFB")
    if tipe == "light":
        return dict(ink="#1F2937", grid="rgba(100,116,139,0.25)", hover_bg="#FFFFFF", hover_ink="#1F2937")
    return dict(ink="#8794A7", grid="rgba(135,148,167,0.25)", hover_bg="#FFFFFF", hover_ink="#1F2937")


T = tema()
OUT_FONT = dict(color=T["ink"], size=FS_TICK)  # label di luar batang

st.markdown(
    """
    <style>
    div[data-testid="stMetricValue"] {font-size: 1.9rem;}
    /* Tab: font lebih besar, tidak memotong tab lain */
    div[role="tablist"] {overflow-x: auto; gap: 0.25rem;}
    div[role="tablist"] button[role="tab"] {padding: 0.5rem 1rem; white-space: nowrap; flex-shrink: 0;}
    div[role="tablist"] button[role="tab"] p {font-size: 1.25rem !important; font-weight: 700 !important;}
    /* Tab Rekomendasi (terakhir) di-highlight */
    div[role="tablist"] button[role="tab"]:last-of-type {
    background-color: #E9C46A; border-radius: 8px 8px 0 0; margin-left: 12px;}
    div[role="tablist"] button[role="tab"]:last-of-type p {color: #1F2937 !important;}
    </style>
    """,
    unsafe_allow_html=True,
)


def kontras(hex_color: str) -> str:
    """Warna teks yang terbaca di atas warna batang tertentu."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return DARK_TXT if (0.299 * r + 0.587 * g + 0.114 * b) / 255 >= 0.40 else "#FFFFFF"


def _lebar(fn):
    params = inspect.signature(fn).parameters
    return {"width": "stretch"} if "width" in params else {"use_container_width": True}


PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def _wrap(teks, lebar: int = 16) -> str:
    """Pecah teks panjang jadi beberapa baris (<br>) agar tidak terpotong."""
    return "<br>".join(textwrap.wrap(str(teks), lebar)) or str(teks)


def tampil(fig, judul, key, height=400, wrap_y=False, **layout_extra):
    """Render figure dengan ukuran judul, label sumbu, dan margin yang konsisten.

    wrap_y=True : label kategori sumbu-y dipecah ke beberapa baris (untuk bar horizontal).
    """
    n_legend = sum(1 for t in fig.data if getattr(t, "name", None) and t.showlegend is not False)
    fig.update_layout(
        template="none",
        title=dict(text=_wrap(judul, 40), x=0, xref="container", xanchor="left",
                   y=0.97, yref="container", yanchor="top", pad=dict(l=8, t=4),
                   font=dict(size=FS_TITLE, color=T["ink"])),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=20, r=50, t=85, b=110 if n_legend > 1 else 30),
        font=dict(size=FS_TICK, color=T["ink"]),
        hoverlabel=dict(bgcolor=T["hover_bg"], font=dict(size=FS_TICK, color=T["hover_ink"])),
        legend=dict(orientation="h", yanchor="top", y=-0.32, x=0, font=dict(size=FS_TICK, color=T["ink"])),
        colorway=[BLUE, TEAL, AMBER, SLATE, GREEN, LAV],
    )
    sumbu = dict(gridcolor=T["grid"], zerolinecolor=T["grid"], linecolor=T["grid"],
                 automargin=True,                                   # margin menyesuaikan label
                 tickfont=dict(size=FS_TICK, color=T["ink"]),
                 title_font=dict(size=FS_AXIS, color=T["ink"]),
                 title_standoff=12)                                 # jarak judul sumbu ke label tick
    fig.update_xaxes(**sumbu)
    fig.update_yaxes(**sumbu)
    if wrap_y:
        kat = list(dict.fromkeys(str(v) for tr in fig.data if tr.y is not None for v in tr.y))
        fig.update_yaxes(tickmode="array", tickvals=kat, ticktext=[_wrap(c, 16) for c in kat])
    if layout_extra:
        fig.update_layout(**layout_extra)
    kw = {"config": PLOT_CONFIG, **_lebar(st.plotly_chart)}
    if "theme" in inspect.signature(st.plotly_chart).parameters:
        kw["theme"] = None  # warna diatur sendiri, bukan tema Streamlit
    st.plotly_chart(fig, key=key, **kw)


# ----------------------------------------------------------------- data
@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["Segmen"] = pd.Categorical(d["Segmen"], categories=SEG, ordered=True)
    d["Income_Q"] = d["Income_Q"].astype(str)
    d["KidsTotal"] = pd.to_numeric(d["KidsTotal"], errors="coerce").fillna(0)
    for c in ("Education", "Marital_Status"):
        d[c] = d[c].fillna("Tidak diketahui")
    if "Age" not in d.columns:
        d["Age"] = 2014 - d["Year_Birth"]
    return d


if not DATA.exists():
    st.warning(f"Data tidak ditemukan: {DATA}. Jalankan analisis_statistik.py terlebih dahulu.")
    st.stop()

df = load_data(DATA)

# ----------------------------------------------------------------- filter
edu_opts = sorted(df["Education"].unique())
mar_opts = sorted(df["Marital_Status"].unique())
kid_opts = sorted(int(x) for x in df["KidsTotal"].unique())
FILTER_OPTS = {"f_seg": SEG, "f_inc": QUARTILES, "f_edu": edu_opts, "f_mar": mar_opts, "f_kid": kid_opts}

# Semua checkbox tercentang secara default (disimpan di session_state agar bisa di-reset)
for _pre, _opts in FILTER_OPTS.items():
    for _o in _opts:
        st.session_state.setdefault(f"{_pre}_{_o}", True)


def reset_filter():
    for pre, opts in FILTER_OPTS.items():
        for o in opts:
            st.session_state[f"{pre}_{o}"] = True


def filter_cb(label, opts, prefix, fmt=str, expanded=False):
    """Satu grup filter: daftar checkbox di dalam expander. Mengembalikan opsi yang dicentang."""
    with st.sidebar.expander(label, expanded=expanded):
        return [o for o in opts if st.checkbox(fmt(o), key=f"{prefix}_{o}")]


st.sidebar.header("Filter")
sel_seg = filter_cb("Segmen", SEG, "f_seg", expanded=True)
sel_inc = filter_cb("Kelompok pendapatan", QUARTILES, "f_inc", fmt=lambda q: Q_LABEL[q], expanded=True)
sel_edu = filter_cb("Pendidikan", edu_opts, "f_edu")
sel_mar = filter_cb("Status pernikahan", mar_opts, "f_mar")
sel_kid = filter_cb("Jumlah anak", kid_opts, "f_kid")
st.sidebar.button("Reset filter", on_click=reset_filter)

sub = df[df["Segmen"].isin(sel_seg) & df["Income_Q"].isin(sel_inc)
         & df["Education"].isin(sel_edu) & df["Marital_Status"].isin(sel_mar)
         & df["KidsTotal"].isin(sel_kid)]
st.sidebar.caption(f"{len(sub):,} dari {len(df):,} pelanggan")

# ----------------------------------------------------------------- header
st.title("Dashboard Analisis Pelanggan")
st.caption("PT Santapan Nusantara Retail")

if len(sub) == 0:
    st.warning("Tidak ada pelanggan yang cocok dengan filter.")
    st.stop()

# ----------------------------------------------------------------- KPI (3)
k = ringkas(sub, df)
base_web = df["NumWebPurchases"].sum() / max(df["TotalPurchases"].sum(), 1) * 100

c1, c2, c3 = st.columns(3)
...
tot_kat = sub[CATS].sum()
top_cat = tot_kat.idxmax()
share_top = tot_kat[top_cat] / max(tot_kat.sum(), 1) * 100
share_top_all = df[top_cat].sum() / max(df[CATS].sum().sum(), 1) * 100   # kategori yang sama, semua pelanggan

with c3, st.container(border=True):
    st.metric("Kategori Produk Dominan", CAT_LABEL[top_cat],
              f"{share_top:.1f}% dari belanja ({share_top - share_top_all:+.1f} poin vs semua pelanggan)",
              delta_color="off")
with c2, st.container(border=True):
    st.metric("Tingkat Respons Kampanye", f"{k['response']:.1f}%",
              f"{k['response'] - k['response_base']:+.1f} poin vs semua pelanggan", delta_color="off")
with c3, st.container(border=True):
    st.metric("Porsi Pembelian via Web", f"{k['web_share']:.1f}%",
              f"{k['web_share'] - base_web:+.1f} poin vs semua pelanggan", delta_color="off")


# ----------------------------------------------------------------- agregasi
def per_segmen(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("Segmen", observed=True)
    t = g.agg(n=("ID", "size"), total=("TotalSpend", "sum"), avg=("TotalSpend", "mean"),
              med=("TotalSpend", "median"), resp=("Response", "mean"), resp_n=("Response", "sum"),
              visits=("NumWebVisitsMonth", "mean"), web=("NumWebPurchases", "mean")).reset_index()
    t["Segmen"] = t["Segmen"].astype(str)
    return t


segs = per_segmen(sub)

# ----------------------------------------------------------------- Profil pelanggan (3 plot)
st.header("Profil Pelanggan")
p1, p2, p3 = st.columns(3)
with p1:
    fig = go.Figure(go.Pie(
        labels=segs["Segmen"], values=segs["n"], hole=0.55, sort=False, direction="clockwise",
        marker=dict(colors=[SEG_COLOR[s] for s in segs["Segmen"]]),
        textinfo="percent", textposition="inside", insidetextfont=dict(color=DARK_TXT, size=FS_TICK),
        customdata=segs["avg"],
        hovertemplate=("<b>%{label}</b><br>Jumlah pelanggan: %{value:,}<br>Porsi: %{percent}"
                       "<br>Rata-rata belanja: %{customdata:,.0f}<extra></extra>")))
    tampil(fig, "Komposisi Pelanggan per Segmen", "prof_segmen",
           legend=dict(orientation="h", yanchor="top", y=-0.02, x=0, font=dict(size=FS_TICK, color=T["ink"])),
           margin=dict(l=20, r=20, t=85, b=110))
with p2:
    grp = pd.cut(sub["Age"], bins=AGE_BINS, labels=AGE_LABELS, right=False)
    ag = sub.assign(grp=grp).groupby("grp", observed=False).agg(n=("ID", "size"), avg=("TotalSpend", "mean")).reset_index()
    ag["avg"] = ag["avg"].fillna(0)
    fig = go.Figure(go.Bar(
        x=ag["grp"].astype(str), y=ag["n"], marker_color=BLUE,
        text=[f"{v:,}" for v in ag["n"]], textposition="outside", outsidetextfont=OUT_FONT, cliponaxis=False,
        customdata=np.c_[ag["n"] / max(ag["n"].sum(), 1) * 100, ag["avg"]],
        hovertemplate=("<b>Usia %{x}</b><br>Jumlah pelanggan: %{y:,}"
                       "<br>Porsi: %{customdata[0]:.1f}%<br>Rata-rata belanja: %{customdata[1]:,.0f}<extra></extra>")))
    fig.update_xaxes(title="Kelompok usia (tahun)")
    fig.update_yaxes(title="Jumlah pelanggan")
    tampil(fig, "Distribusi Kelompok Usia", "prof_usia")
with p3:
    ed = sub.groupby("Education").agg(n=("ID", "size"), avg=("TotalSpend", "mean")).reset_index()
    ed["o"] = ed["Education"].map({e: i for i, e in enumerate(EDU_ORDER)}).fillna(99)
    ed = ed.sort_values("o")
    fig = go.Figure(go.Bar(
        x=ed["n"], y=ed["Education"], orientation="h", marker_color=TEAL,
        text=[f"{v:,}" for v in ed["n"]], textposition="outside", outsidetextfont=OUT_FONT, cliponaxis=False,
        customdata=np.c_[ed["n"] / max(ed["n"].sum(), 1) * 100, ed["avg"]],
        hovertemplate=("<b>%{y}</b><br>Jumlah pelanggan: %{x:,}"
                       "<br>Porsi: %{customdata[0]:.1f}%<br>Rata-rata belanja: %{customdata[1]:,.0f}<extra></extra>")))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Jumlah pelanggan")
    tampil(fig, "Distribusi Tingkat Pendidikan", "prof_edu", wrap_y=True)

# ----------------------------------------------------------------- Tab 4P + Rekomendasi
tab_people, tab_product, tab_promo, tab_place, tab_rek = st.tabs(
    ["People", "Product", "Promotion", "Place", "💡 Rekomendasi Tindakan"])

# ================================================================= PEOPLE
with tab_people:
    a, b = st.columns(2)
    with a:
        tot_all, n_all = max(segs["total"].sum(), 1), segs["n"].sum()
        fig = go.Figure(go.Bar(
            x=segs["avg"], y=segs["Segmen"], orientation="h",
            marker_color=[SEG_COLOR[s] for s in segs["Segmen"]],
            text=[f"{v:,.0f}" for v in segs["avg"]], textposition="outside", outsidetextfont=OUT_FONT,
            cliponaxis=False,
            customdata=np.c_[segs["n"], segs["total"] / tot_all * 100, segs["n"] / n_all * 100, segs["med"]],
            hovertemplate=("<b>%{y}</b><br>Rata-rata belanja per pelanggan: %{x:,.0f}"
                           "<br>Belanja tipikal (median): %{customdata[3]:,.0f}"
                           "<br>Jumlah pelanggan: %{customdata[0]:,.0f} (%{customdata[2]:.1f}%)"
                           "<br>Kontribusi ke total belanja: %{customdata[1]:.1f}%<extra></extra>")))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Rata-rata belanja per pelanggan")
        tampil(fig, "Rata-rata Belanja per Segmen", "chart_nilai_segmen", wrap_y=True)
    with b:
        q = sub.groupby("Income_Q").agg(n=("ID", "size"), avg=("TotalSpend", "mean"), med=("TotalSpend", "median"),
                                        inc=("Income", "median")).reindex(QUARTILES).dropna(subset=["n"]).reset_index()
        fig = go.Figure(go.Bar(
            x=[Q_LABEL[x] for x in q["Income_Q"]], y=q["avg"], marker_color=BLUE,
            text=[f"{v:,.0f}" for v in q["avg"]], textposition="outside", outsidetextfont=OUT_FONT,
            cliponaxis=False, customdata=np.c_[q["n"], q["med"], q["inc"]],
            hovertemplate=("<b>%{x}</b><br>Rata-rata belanja: %{y:,.0f}"
                           "<br>Belanja tipikal (median): %{customdata[1]:,.0f}"
                           "<br>Pendapatan tipikal: %{customdata[2]:,.0f}"
                           "<br>Jumlah pelanggan: %{customdata[0]:,.0f}<extra></extra>")))
        fig.update_yaxes(title="Rata-rata belanja per pelanggan")
        tampil(fig, "Rata-rata Belanja menurut Kelompok Pendapatan", "chart_nilai_pendapatan")

    with st.expander("Sebaran Pendapatan vs Belanja per Pelanggan"):
        sc = sub.assign(Segmen=sub["Segmen"].astype(str))
        fig = px.scatter(sc, x="Income", y="TotalSpend", color="Segmen", color_discrete_map=SEG_COLOR,
                         category_orders={"Segmen": SEG}, opacity=0.7,
                         hover_data={"ID": True, "Income": ":,.0f", "TotalSpend": ":,.0f", "Segmen": False},
                         labels={"Income": "Pendapatan tahunan", "TotalSpend": "Total belanja 2 tahun",
                                 "ID": "ID pelanggan"})
        fig.update_traces(marker=dict(size=6))
        tampil(fig, "Pendapatan vs Total Belanja", "chart_scatter")

# ================================================================= PRODUCT
with tab_product:
    a, b = st.columns(2)
    with a:
        sh = sub.groupby("Segmen", observed=True)[CATS].sum()
        pct = sh.div(sh.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
        names = sh.index.astype(str)
        fig = go.Figure()
        for i, cat in enumerate(CATS):
            fig.add_bar(name=CAT_LABEL[cat], y=names, x=pct[cat], orientation="h", marker_color=CAT_COLOR[i],
                        text=[f"{v:.0f}%" if v >= 8 else "" for v in pct[cat]], textposition="inside",
                        insidetextanchor="middle", insidetextfont=dict(color=kontras(CAT_COLOR[i]), size=12),
                        customdata=sh[cat],
                        hovertemplate=("<b>%{y}</b><br>" + CAT_LABEL[cat] + ": %{x:.1f}% dari belanja segmen"
                                       "<br>Nilai belanja: %{customdata:,.0f}<extra></extra>"))
        fig.update_layout(barmode="stack")
        fig.update_xaxes(range=[0, 100], title="Porsi belanja (%)")
        fig.update_yaxes(autorange="reversed")
        tampil(fig, "Komposisi Belanja per Segmen", "chart_komposisi", wrap_y=True)
    with b:
        tot = sub[CATS].sum().sort_values(ascending=True)
        share = tot.values / max(tot.sum(), 1) * 100
        fig = go.Figure(go.Bar(
            x=tot.values, y=[CAT_LABEL[x] for x in tot.index], orientation="h", marker_color=BLUE,
            text=[f"{v:.1f}%" for v in share], textposition="outside", outsidetextfont=OUT_FONT, cliponaxis=False,
            customdata=share,
            hovertemplate=("<b>%{y}</b><br>Total belanja: %{x:,.0f}"
                           "<br>Porsi dari seluruh belanja: %{customdata:.1f}%<extra></extra>")))
        fig.update_xaxes(title="Total belanja 2 tahun")
        tampil(fig, "Total Belanja per Kategori", "chart_kategori", wrap_y=True)

# ================================================================= PROMOTION
with tab_promo:
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Bar(
            x=segs["resp"] * 100, y=segs["Segmen"], orientation="h",
            marker_color=[SEG_COLOR[s] for s in segs["Segmen"]],
            text=[f"{v * 100:.1f}%" for v in segs["resp"]], textposition="outside", outsidetextfont=OUT_FONT,
            cliponaxis=False, customdata=np.c_[segs["resp_n"], segs["n"]],
            hovertemplate=("<b>%{y}</b><br>Tingkat respons: %{x:.1f}%"
                           "<br>%{customdata[0]:,.0f} dari %{customdata[1]:,.0f} pelanggan menerima<extra></extra>")))
        fig.add_vline(x=k["response_base"], line_dash="dash", line_color=SLATE,
                      annotation_text=f"Semua pelanggan: {k['response_base']:.1f}%",
                      annotation_position="top", annotation_font=dict(color=T["ink"], size=12))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Tingkat respons (%)")
        tampil(fig, "Tingkat Respons per Segmen", "chart_respons_segmen", wrap_y=True)
    with b:
        rc = sub.groupby("CampaignCount").agg(resp=("Response", "mean"), n=("ID", "size")).reset_index()
        small = (rc["n"] < MIN_N).to_numpy()
        fig = go.Figure(go.Bar(
            x=rc["CampaignCount"].astype(int).astype(str), y=rc["resp"] * 100, marker_color=BLUE,
            marker_opacity=np.where(small, 0.4, 1.0),
            text=[f"{v * 100:.1f}%" for v in rc["resp"]], textposition="outside", outsidetextfont=OUT_FONT,
            cliponaxis=False,
            customdata=np.c_[rc["n"], np.where(small, "<br>Sampel kecil, baca dengan hati-hati", "")],
            hovertemplate=("<b>Pernah menerima %{x} kampanye</b><br>Tingkat respons: %{y:.1f}%"
                           "<br>Jumlah pelanggan: %{customdata[0]:,}%{customdata[1]}<extra></extra>")))
        fig.update_xaxes(title="Jumlah kampanye yang pernah diterima")
        fig.update_yaxes(title="Tingkat respons (%)")
        tampil(fig, "Tingkat Respons menurut Riwayat Kampanye", "chart_respons_riwayat")

# ================================================================= PLACE
with tab_place:
    a, b = st.columns(2)
    with a:
        ch = sub.groupby("Segmen", observed=True)[list(CHANNELS)].sum()
        chp = ch.div(ch.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
        fig = go.Figure()
        for i, cname in enumerate(CHANNELS):
            fig.add_bar(name=CHANNELS[cname], y=ch.index.astype(str), x=chp[cname], orientation="h",
                        marker_color=CH_COLOR[i], text=[f"{v:.0f}%" if v >= 8 else "" for v in chp[cname]],
                        textposition="inside", insidetextanchor="middle",
                        insidetextfont=dict(color=kontras(CH_COLOR[i]), size=12), customdata=ch[cname],
                        hovertemplate=("<b>%{y}</b><br>" + CHANNELS[cname] + ": %{x:.1f}% dari pembelian"
                                       "<br>Jumlah pembelian: %{customdata:,.0f}<extra></extra>"))
        fig.update_layout(barmode="stack")
        fig.update_xaxes(range=[0, 100], title="Porsi pembelian (%)")
        fig.update_yaxes(autorange="reversed")
        tampil(fig, "Porsi Kanal Pembelian per Segmen", "chart_kanal", wrap_y=True)
    with b:
        ratio = np.where(segs["visits"] > 0, segs["web"] / segs["visits"], 0)
        fig = go.Figure()
        fig.add_bar(name="Kunjungan web per bulan", y=segs["Segmen"], x=segs["visits"], orientation="h",
                    marker_color=SLATE, text=[f"{v:.1f}" for v in segs["visits"]], textposition="outside",
                    outsidetextfont=OUT_FONT, cliponaxis=False, customdata=ratio,
                    hovertemplate=("<b>%{y}</b><br>Rata-rata kunjungan web: %{x:.1f} per bulan"
                                   "<br>Pembelian web per kunjungan: %{customdata:.2f}<extra></extra>"))
        fig.add_bar(name="Pembelian web per pelanggan", y=segs["Segmen"], x=segs["web"], orientation="h",
                    marker_color=BLUE, text=[f"{v:.1f}" for v in segs["web"]], textposition="outside",
                    outsidetextfont=OUT_FONT, cliponaxis=False, customdata=ratio,
                    hovertemplate=("<b>%{y}</b><br>Rata-rata pembelian web: %{x:.1f} per pelanggan"
                                   "<br>Pembelian web per kunjungan: %{customdata:.2f}<extra></extra>"))
        fig.update_layout(barmode="group")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Rata-rata per pelanggan")
        tampil(fig, "Kunjungan vs Pembelian Web per Segmen", "chart_web", wrap_y=True)

# ================================================================= REKOMENDASI
with tab_rek:
    rek = hasilkan(sub, df)
    if rek is None or len(rek) == 0:
        st.info(f"Tidak ada aturan yang terpenuhi untuk kelompok ini (minimal {MIN_N} pelanggan).")
    else:
        cols = st.columns(2)
        for i, (_, r) in enumerate(rek.iterrows()):
            with cols[i % 2], st.container(border=True):
                st.markdown(f"**{r['kode']}. {r['aksi']}**")
                st.markdown(f"- **Kondisi data:** {r['kondisi']}\n"
                            f"- **Sasaran:** {r['target']}\n"
                            f"- **Indikator keberhasilan:** {r['indikator']}\n"
                            f"- **Risiko dan mitigasi:** {r['risiko']}")
                st.caption(f"Dasar data: {r['bukti']}")
        st.download_button("Unduh rekomendasi (CSV)", rek.to_csv(index=False).encode("utf-8"),
                           file_name="rekomendasi_terfilter.csv", mime="text/csv")
    with st.expander("Ambang aturan"):
        st.dataframe(aturan_tabel(), hide_index=True, **_lebar(st.dataframe))
