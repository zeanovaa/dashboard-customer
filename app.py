import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Dashboard Customer Personality Analysis", layout="wide")

# ---------------------------------------------------------------- konstanta
MNT = {"MntWines": "Wine", "MntFruits": "Buah", "MntMeatProducts": "Daging",
       "MntFishProducts": "Ikan", "MntSweetProducts": "Manisan", "MntGoldProds": "Gold"}
CMP = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]
KANAL = {"NumWebPurchases": "Web", "NumCatalogPurchases": "Katalog", "NumStorePurchases": "Toko"}
URUT_INCOME = ["Q1 (terendah)", "Q2", "Q3", "Q4 (tertinggi)", "Tidak diketahui"]
URUT_ANAK = ["0", "1", "2", "3+"]
URUT_SEGMEN = ["S1 Premium Tanpa Anak", "S2 Mapan Berkeluarga", "S3 Hemat Tanpa Anak",
               "S4 Keluarga Anggaran Terbatas", "Tidak terklasifikasi"]


# ---------------------------------------------------------------- data
@st.cache_data
def muat_data():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clean_dataset.csv")
    d = pd.read_csv(path, dtype={"ID": str}, parse_dates=["Dt_Customer"])

    # variabel turunan (definisi sama dengan Modul 3 dan 5)
    d["Total_Spend"] = d[list(MNT)].sum(axis=1, min_count=len(MNT))
    d["Kelompok_Income"] = (pd.qcut(d["Income"], 4, labels=URUT_INCOME[:4])
                            .astype(object).fillna("Tidak diketahui"))
    d["Anak_total"] = (d["Kidhome"] + d["Teenhome"]).clip(upper=3).astype(int).astype(str).replace({"3": "3+"})
    d["Pernah_Kampanye"] = (d[CMP] > 0).any(axis=1).map({True: "Pernah menerima", False: "Tidak pernah"})

    # segmentasi berbasis aturan (5b)
    tinggi = d["Kelompok_Income"] == "Q4 (tertinggi)"
    tanpa_anak = d["Anak_total"] == "0"
    d["Segmen"] = np.select(
        [d["Kelompok_Income"] == "Tidak diketahui", tinggi & tanpa_anak, tinggi & ~tanpa_anak, ~tinggi & tanpa_anak],
        ["Tidak terklasifikasi", URUT_SEGMEN[0], URUT_SEGMEN[1], URUT_SEGMEN[2]],
        default=URUT_SEGMEN[3])
    return d


df = muat_data()

# ---------------------------------------------------------------- filter
st.sidebar.header("Filter")
f_segmen = st.sidebar.multiselect("Segmen", URUT_SEGMEN, default=URUT_SEGMEN)
f_income = st.sidebar.multiselect("Kelompok pendapatan", URUT_INCOME, default=URUT_INCOME)
f_anak = st.sidebar.multiselect("Jumlah anak di rumah", URUT_ANAK, default=URUT_ANAK)
f_edu = st.sidebar.multiselect("Pendidikan", sorted(df["Education"].unique()), default=sorted(df["Education"].unique()))
f_mar = st.sidebar.multiselect("Status pernikahan", sorted(df["Marital_Status"].unique()), default=sorted(df["Marital_Status"].unique()))

f = df[df["Segmen"].isin(f_segmen) & df["Kelompok_Income"].isin(f_income) & df["Anak_total"].isin(f_anak)
       & df["Education"].isin(f_edu) & df["Marital_Status"].isin(f_mar)]

st.title("Customer Personality Analysis — PT Santapan Nusantara Retail")
st.caption("Dashboard menghubungkan People, Product, Promotion, dan Place. Sumber: clean_dataset.csv "
           "(2.240 pelanggan; belanja mencakup 2 tahun terakhir). Seluruh hubungan bersifat asosiatif.")

if f.empty:
    st.warning("Tidak ada pelanggan yang cocok dengan filter. Longgarkan filter di sidebar.")
    st.stop()

# ---------------------------------------------------------------- KPI
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Jumlah pelanggan", f"{len(f):,}")
k2.metric("Total belanja", f"{f['Total_Spend'].sum():,.0f}")
k3.metric("Median belanja / pelanggan", f"{f['Total_Spend'].median():,.0f}")
k4.metric("Response rate (kampanye terakhir)", f"{f['Response'].mean() * 100:.1f}%")
k5.metric("Pernah menerima kampanye 1–5", f"{(f['Pernah_Kampanye'] == 'Pernah menerima').mean() * 100:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs(["People → Product", "Promotion", "Place", "Data"])

# ---------------------------------------------------------------- People -> Product
with tab1:
    st.subheader("Siapa yang berbelanja paling besar, dan apa yang dibeli?")

    st.markdown("**1. Median total belanja menurut kelompok pendapatan dan jumlah anak**")
    st.caption("Pertanyaan: profil mana yang bernilai belanja terbesar? (PA1)")
    g = (f.groupby(["Kelompok_Income", "Anak_total"])["Total_Spend"]
         .agg(median="median", n="count").reset_index())
    fig = px.bar(g, x="Kelompok_Income", y="median", color="Anak_total", barmode="group",
                 hover_data={"n": True}, labels={"median": "Median total belanja",
                                                 "Kelompok_Income": "Kelompok pendapatan",
                                                 "Anak_total": "Jumlah anak"},
                 category_orders={"Kelompok_Income": URUT_INCOME, "Anak_total": URUT_ANAK})
    st.plotly_chart(fig)
    st.caption("Kombinasi dengan n kecil (lihat hover) kurang stabil.")

    st.markdown("**2. Kontribusi kategori produk terhadap total belanja per segmen**")
    st.caption("Pertanyaan: kategori apa yang dominan pada tiap segmen? (PA2)")
    s = f.groupby("Segmen")[list(MNT)].sum()
    kon = (s.div(s.sum(axis=1), axis=0) * 100).rename(columns=MNT).reset_index().melt(
        id_vars="Segmen", var_name="Kategori", value_name="Persen")
    fig = px.bar(kon, x="Persen", y="Segmen", color="Kategori", orientation="h", barmode="stack",
                 labels={"Persen": "% dari total belanja segmen"},
                 category_orders={"Segmen": URUT_SEGMEN})
    st.plotly_chart(fig)

# ---------------------------------------------------------------- Promotion
with tab2:
    st.subheader("Siapa yang responsif terhadap kampanye, dan apakah belanjanya lebih tinggi?")

    st.markdown("**3. Response rate kampanye terakhir per segmen**")
    st.caption("Pertanyaan: segmen mana yang paling responsif? (PA3)")
    g = (f.groupby("Segmen")["Response"].agg(rate="mean", n="count").reset_index())
    g["rate"] = g["rate"] * 100
    fig = px.bar(g, x="Segmen", y="rate", text=g["rate"].round(1).astype(str) + "%", hover_data={"n": True},
                 labels={"rate": "Response rate (%)"}, category_orders={"Segmen": URUT_SEGMEN})
    fig.add_hline(y=f["Response"].mean() * 100, line_dash="dash",
                  annotation_text="rata-rata data terfilter")
    st.plotly_chart(fig)

    st.markdown("**4. Median total belanja: pernah vs tidak pernah menerima kampanye 1–5, per kelompok pendapatan**")
    st.caption("Pertanyaan: apakah selisih belanja tetap ada pada pendapatan yang sama? "
               "Pendapatan adalah calon confounder (PA3).")
    g = (f.groupby(["Kelompok_Income", "Pernah_Kampanye"])["Total_Spend"]
         .agg(median="median", n="count").reset_index())
    fig = px.bar(g, x="Kelompok_Income", y="median", color="Pernah_Kampanye", barmode="group",
                 hover_data={"n": True}, labels={"median": "Median total belanja",
                                                 "Kelompok_Income": "Kelompok pendapatan"},
                 category_orders={"Kelompok_Income": URUT_INCOME})
    st.plotly_chart(fig)
    st.caption("Data observasional: selisih tidak membuktikan bahwa kampanye menaikkan belanja.")

# ---------------------------------------------------------------- Place
with tab3:
    st.subheader("Kanal mana yang berkaitan dengan belanja tinggi, dan bagaimana perilaku web?")

    st.markdown("**5. Rata-rata jumlah pembelian per kanal menurut segmen**")
    st.caption("Pertanyaan: kanal apa yang dipakai tiap segmen? (PA4)")
    g = f.groupby("Segmen")[list(KANAL)].mean().rename(columns=KANAL).reset_index().melt(
        id_vars="Segmen", var_name="Kanal", value_name="Rata-rata pembelian")
    fig = px.bar(g, x="Segmen", y="Rata-rata pembelian", color="Kanal", barmode="group",
                 category_orders={"Segmen": URUT_SEGMEN})
    st.plotly_chart(fig)

    st.markdown("**6. Kunjungan web bulan terakhir vs jumlah pembelian web**")
    st.caption("Pertanyaan: apakah lebih banyak kunjungan berarti lebih banyak pembelian web? (PA4)")
    fig = px.scatter(f, x="NumWebVisitsMonth", y="NumWebPurchases", color="Segmen", opacity=0.45,
                     labels={"NumWebVisitsMonth": "Kunjungan web bulan terakhir",
                             "NumWebPurchases": "Jumlah pembelian web"},
                     category_orders={"Segmen": URUT_SEGMEN})
    st.plotly_chart(fig)
    r = f["NumWebVisitsMonth"].corr(f["NumWebPurchases"])
    st.caption(f"Korelasi Pearson pada data terfilter: r = {r:.2f}.")

# ---------------------------------------------------------------- Data
with tab4:
    st.subheader("Data terfilter")
    st.caption(f"{len(f):,} baris dari {len(df):,}")
    st.dataframe(f)