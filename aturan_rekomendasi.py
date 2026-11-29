"""
aturan_rekomendasi.py
Aturan mitigasi dan rekomendasi untuk dashboard_statistik.py.

Setiap aturan membandingkan subset yang sedang difilter dengan baseline seluruh pelanggan.
Kolom "jenis" pada aturan_tabel() menandai dasar ambang:
  - "Dari analisis"  : arah/ukuran efek berasal dari output_analisis_statistik.txt
  - "Kebijakan"      : ambang adalah pilihan manajerial (bisa diubah di blok KONFIGURASI)
Semua hubungan adalah asosiasi pada data observasional, bukan bukti kausal.
"""
import math

import numpy as np
import pandas as pd

# ================================================================= KONFIGURASI
MIN_N = 30            # sampel minimum agar aturan berlaku
ALPHA = 0.05          # taraf signifikansi uji proporsi satu arah vs baseline

LIFT_RESPON = 1.25    # R1: respons subset >= 1,25 x baseline (dan signifikan)
LIFT_RIWAYAT = 2.0    # R3: respons penerima kampanye sebelumnya >= 2 x baseline
RECENCY_HARI = 30     # R4: batas "pembelian baru" (hari)
LIFT_RECENCY = 1.25   # R4: respons pelanggan recency <= RECENCY_HARI >= 1,25 x baseline
RASIO_MEDIAN = 1.5    # R2: median belanja >= 1,5 x baseline
RASIO_WEB = 0.8       # R5: pembelian web per kunjungan <= 0,8 x baseline
PORSI_ANAK = 0.6      # R6: porsi rumah tangga beranak >= 60% subset
RASIO_DISKON = 1.3    # R7: rasio pembelian diskon >= 1,3 x baseline
PORSI_KATEGORI = 0.40 # R8: satu kategori >= 40% total belanja subset

CAT_LABEL = {
    "MntWines": "Anggur",
    "MntFruits": "Buah",
    "MntMeatProducts": "Daging",
    "MntFishProducts": "Ikan",
    "MntSweetProducts": "Manisan",
    "MntGoldProds": "Produk Gold",
}
CHANNELS = {
    "NumWebPurchases": "Web",
    "NumCatalogPurchases": "Katalog",
    "NumStorePurchases": "Toko",
}

COLS = ["kode", "aksi", "kondisi", "target", "indikator", "risiko", "bukti"]

_TABEL = [
    ("R1", "Respons subset lebih tinggi dari baseline", "Dari analisis",
     f"respons >= {LIFT_RESPON}x baseline, uji proporsi satu arah p < {ALPHA}, n >= {MIN_N}",
     "Respons berbeda nyata antarsegmen: chi2=138, p=1e-29, Cramer V=0,248"),
    ("R2", "Nilai belanja tinggi tetapi respons tidak di atas baseline", "Kebijakan",
     f"median belanja >= {RASIO_MEDIAN}x baseline dan respons <= baseline",
     "Belanja naik dengan pendapatan (Wald blok pendapatan p=4,6e-05)"),
    ("R3", "Riwayat menerima kampanye sebelumnya", "Dari analisis",
     f"respons pelanggan CampaignCount >= 1 adalah >= {LIFT_RIWAYAT}x baseline, n >= {MIN_N}",
     "Logit: OR per kampanye sebelumnya = 4,51 (p<0,0001)"),
    ("R4", "Pembelian baru (recency rendah)", "Dari analisis",
     f"respons pelanggan recency <= {RECENCY_HARI} hari adalah >= {LIFT_RECENCY}x baseline, n >= {MIN_N}",
     "Logit: OR per hari = 0,970 (p<0,0001), kira-kira odds x0,40 per 30 hari"),
    ("R5", "Konversi web lemah", "Kebijakan",
     f"pembelian web per kunjungan <= {RASIO_WEB}x baseline",
     "NB2: IRR kunjungan web = 1,098; interaksi kunjungan x pendapatan IRR = 1,161"),
    ("R6", "Rumah tangga dengan anak", "Dari analisis",
     f"porsi pelanggan beranak >= {PORSI_ANAK:.0%} subset, n >= {MIN_N}",
     "OLS ln-belanja: beta anak = -0,376 (p<0,0001), kira-kira belanja 31% lebih rendah per anak"),
    ("R7", "Ketergantungan diskon", "Kebijakan",
     f"rasio pembelian diskon >= {RASIO_DISKON}x baseline",
     "Logit: NumDealsPurchases tidak signifikan (p=0,10), diskon bukan pendorong respons yang terbukti"),
    ("R8", "Konsentrasi kategori", "Kebijakan",
     f"satu kategori >= {PORSI_KATEGORI:.0%} total belanja subset, n >= {MIN_N}",
     "Deskriptif (komposisi kategori per segmen)"),
]


def aturan_tabel() -> pd.DataFrame:
    return pd.DataFrame(_TABEL, columns=["kode", "aturan", "jenis", "ambang", "dasar"])


# ================================================================= util
def _z_lebih_tinggi(k: int, n: int, p0: float) -> float:
    """p-value satu arah uji proporsi (aproksimasi normal) bahwa laju subset > p0."""
    if n == 0 or p0 <= 0 or p0 >= 1:
        return 1.0
    z = (k / n - p0) / math.sqrt(p0 * (1 - p0) / n)
    return 0.5 * math.erfc(z / math.sqrt(2))


def _row(kode, aksi, kondisi, target, indikator, risiko, bukti):
    return {"kode": kode, "aksi": aksi, "kondisi": kondisi, "target": target,
            "indikator": indikator, "risiko": risiko, "bukti": bukti}


def _bagi(a, b):
    return a / b if b else 0.0


# ================================================================= ringkasan KPI
def ringkas(sub: pd.DataFrame, base: pd.DataFrame) -> dict:
    tp = sub["TotalPurchases"].sum()
    return {
        "n": len(sub),
        "share_n": _bagi(len(sub), len(base)) * 100,
        "total_spend": float(sub["TotalSpend"].sum()),
        "med_spend": float(sub["TotalSpend"].median()),
        "med_spend_base": float(base["TotalSpend"].median()),
        "response": float(sub["Response"].mean() * 100),
        "response_base": float(base["Response"].mean() * 100),
        "campaign_pct": float(sub["AnyCampaign"].mean() * 100),
        "web_share": float(_bagi(sub["NumWebPurchases"].sum(), tp) * 100),
    }


def _baseline(base: pd.DataFrame) -> dict:
    tp = base["TotalPurchases"].sum()
    visits = base["NumWebVisitsMonth"].sum()
    return {
        "resp": base["Response"].mean(),
        "med": base["TotalSpend"].median(),
        "web_per_visit": _bagi(base["NumWebPurchases"].sum(), visits),
        "deal_ratio": _bagi(base["NumDealsPurchases"].sum(), tp),
    }


# ================================================================= aturan
def _r1(sub, b):
    n = len(sub)
    if n < MIN_N or b["resp"] <= 0:
        return None
    k = int(sub["Response"].sum())
    r = k / n
    p = _z_lebih_tinggi(k, n, b["resp"])
    if r >= LIFT_RESPON * b["resp"] and p < ALPHA:
        return _row(
            "R1", "Prioritaskan subset ini pada kampanye berikutnya",
            f"Respons {r*100:.1f}% vs baseline {b['resp']*100:.1f}% ({r/b['resp']:.2f}x)",
            "Pelanggan pada subset yang sedang ditampilkan",
            "Response rate kampanye berikutnya tetap >= baseline dengan biaya per respons turun",
            "Segmen ini sudah menjadi sasaran historis sehingga bisa jenuh; batasi frekuensi kontak dan pantau respons",
            f"n={n}, uji proporsi satu arah p={p:.2g}; asosiasi, bukan kausal")
    return None


def _r2(sub, b):
    n = len(sub)
    if n < MIN_N or b["med"] <= 0:
        return None
    med, r = sub["TotalSpend"].median(), sub["Response"].mean()
    if med >= RASIO_MEDIAN * b["med"] and r <= b["resp"]:
        return _row(
            "R2", "Pertahankan lewat program loyalitas dan cross-sell non-diskon",
            f"Median belanja {med:,.0f} ({med/b['med']:.2f}x baseline), respons {r*100:.1f}% (baseline {b['resp']*100:.1f}%)",
            "Pelanggan bernilai tinggi yang kurang responsif terhadap kampanye",
            "Pertumbuhan belanja per pelanggan dan retensi pada periode berikutnya",
            "Program bisa menyasar pelanggan yang sudah loyal tanpa menambah belanja; gunakan kelompok kontrol",
            f"n={n}, median {med:,.0f} vs {b['med']:,.0f}")
    return None


def _r3(sub, b):
    s = sub[sub["CampaignCount"] >= 1]
    n = len(s)
    if n < MIN_N or b["resp"] <= 0:
        return None
    r = s["Response"].mean()
    if r >= LIFT_RIWAYAT * b["resp"]:
        return _row(
            "R3", "Jadikan riwayat menerima kampanye sebagai kriteria penargetan",
            f"Pelanggan dengan riwayat kampanye: respons {r*100:.1f}% vs baseline {b['resp']*100:.1f}% ({r/b['resp']:.2f}x)",
            f"{n:,} pelanggan dengan minimal 1 kampanye diterima",
            "Respons per kontak dan biaya per respons pada daftar target berbasis riwayat",
            "Riwayat bisa mencerminkan preferensi bawaan, bukan efek kampanye; uji dengan A/B test sebelum "
            "mengklaim kampanye meningkatkan pembelian",
            f"n={n}; logit OR per kampanye = 4,51")
    return None


def _r4(sub, b):
    s = sub[sub["Recency"] <= RECENCY_HARI]
    n = len(s)
    if n < MIN_N or b["resp"] <= 0:
        return None
    r = s["Response"].mean()
    if r >= LIFT_RECENCY * b["resp"]:
        return _row(
            "R4", f"Kirim penawaran dalam {RECENCY_HARI} hari setelah pembelian terakhir",
            f"Recency <= {RECENCY_HARI} hari: respons {r*100:.1f}% vs baseline {b['resp']*100:.1f}% ({r/b['resp']:.2f}x)",
            f"{n:,} pelanggan dengan pembelian terakhir <= {RECENCY_HARI} hari",
            "Response rate kampanye pemicu waktu dibanding jadwal massal",
            "Pelanggan dengan recency tinggi mungkin tidak aktif; pisahkan strategi reaktivasi dari akuisisi ulang",
            f"n={n}; logit OR per hari recency = 0,970")
    return None


def _r5(sub, b):
    n = len(sub)
    visits = sub["NumWebVisitsMonth"].sum()
    if n < MIN_N or visits == 0 or b["web_per_visit"] <= 0:
        return None
    wpv = sub["NumWebPurchases"].sum() / visits
    if wpv <= RASIO_WEB * b["web_per_visit"]:
        return _row(
            "R5", "Perbaiki konversi dari kunjungan web ke pembelian",
            f"Pembelian web per kunjungan {wpv:.2f} vs baseline {b['web_per_visit']:.2f} ({wpv/b['web_per_visit']:.2f}x)",
            "Pelanggan yang sering berkunjung tetapi jarang membeli lewat web",
            "Rasio pembelian web per kunjungan",
            "Kunjungan tinggi bisa berarti membandingkan harga atau kesulitan navigasi; validasi dengan A/B test halaman",
            f"n={n}; NB2 IRR kunjungan web = 1,098")
    return None


def _r6(sub, b):
    n = len(sub)
    if n < MIN_N:
        return None
    porsi = (sub["KidsTotal"] > 0).mean()
    if porsi >= PORSI_ANAK:
        return _row(
            "R6", "Tawarkan paket keluarga dan harga per porsi yang efisien",
            f"{porsi*100:.1f}% pelanggan subset punya anak di rumah",
            "Rumah tangga dengan anak",
            "Belanja per pelanggan beranak dan adopsi paket",
            "Efek anak bisa tercampur dengan pendapatan dan usia; interpretasi sebagai asosiasi terkontrol",
            f"n={n}; OLS ln-belanja beta anak = -0,376 (kira-kira 31% lebih rendah per anak)")
    return None


def _r7(sub, b):
    n = len(sub)
    tp = sub["TotalPurchases"].sum()
    if n < MIN_N or tp == 0 or b["deal_ratio"] <= 0:
        return None
    ratio = sub["NumDealsPurchases"].sum() / tp
    if ratio >= RASIO_DISKON * b["deal_ratio"]:
        return _row(
            "R7", "Kurangi ketergantungan diskon, uji bundling sebagai alternatif",
            f"Rasio pembelian diskon {ratio:.2f} vs baseline {b['deal_ratio']:.2f} ({ratio/b['deal_ratio']:.2f}x)",
            "Pelanggan dengan porsi pembelian diskon tinggi",
            "Porsi pembelian diskon dan margin per transaksi",
            "Mengurangi diskon bisa menurunkan frekuensi belanja; turunkan bertahap dan uji",
            f"n={n}; NumDealsPurchases tidak signifikan pada logit respons (p=0,10)")
    return None


def _r8(sub, b):
    n = len(sub)
    if n < MIN_N:
        return None
    tot = sub[list(CAT_LABEL)].sum()
    grand = tot.sum()
    if grand == 0:
        return None
    top = tot.idxmax()
    share = tot[top] / grand
    if share >= PORSI_KATEGORI:
        return _row(
            "R8", f"Dorong cross-sell kategori selain {CAT_LABEL[top]}",
            f"{CAT_LABEL[top]} menyumbang {share*100:.1f}% total belanja subset",
            "Pelanggan dengan belanja terkonsentrasi pada satu kategori",
            "Porsi kategori lain dalam total belanja",
            "Konsentrasi bisa mencerminkan preferensi kuat; jangan memaksakan kategori yang tidak relevan",
            f"n={n}; porsi {share*100:.1f}%")
    return None


RULES = [_r1, _r2, _r3, _r4, _r5, _r6, _r7, _r8]


def hasilkan(sub: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Evaluasi semua aturan pada subset terhadap baseline. Mengembalikan DataFrame rekomendasi."""
    if len(sub) == 0:
        return pd.DataFrame(columns=COLS)
    b = _baseline(base)
    rows = [r for rule in RULES if (r := rule(sub, b)) is not None]
    return pd.DataFrame(rows, columns=COLS)
