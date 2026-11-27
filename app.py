import json, pathlib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Dashboard Keamanan Pangan Chicago", page_icon="🍽️", layout="wide")
DATA = pathlib.Path(__file__).parent / "data"
EVAL = ["PASS", "PASS W/ CONDITIONS", "FAIL"]
RISK_ORDER = ["High", "Medium", "Low", "Unknown"]


@st.cache_data
def load():
    cube = pd.read_csv(DATA / "cube.csv.gz")
    zips = pd.read_csv(DATA / "zip_cube.csv.gz", dtype={"zip": str})
    cand = pd.read_csv(DATA / "candidates.csv", dtype={"zip": str})
    metrics = pd.read_csv(DATA / "model_metrics.csv")
    meta = json.loads((DATA / "meta.json").read_text())
    return cube, zips, cand, metrics, meta


cube, zips, cand, metrics, meta = load()


def rate(d, by):
    d = d.assign(ev=d["n"].where(d["results_std"].isin(EVAL), 0),
                 fl=d["n"].where(d["results_std"] == "FAIL", 0))
    g = d.groupby(by, as_index=False)[["n", "ev", "fl"]].sum()
    g["fail_rate"] = (g["fl"] / g["ev"].where(g["ev"] > 0) * 100).round(2)   # NaN jika tidak ada inspeksi evaluable
    return g


def get_password():
    try:
        return st.secrets["APP_PASSWORD"]
    except Exception:
        return None


# ---------------- Sidebar ----------------
st.sidebar.header("Filter")
y_min, y_max = int(cube["year"].min()), int(cube["year"].max())
yr = st.sidebar.slider("Rentang tahun", y_min, y_max, (max(y_min, y_max - 5), y_max))
risks = st.sidebar.multiselect("Tingkat risiko", RISK_ORDER, default=RISK_ORDER)
all_fac = sorted(cube["facility_group"].unique())
facs = st.sidebar.multiselect("Jenis fasilitas", all_fac, default=all_fac)
st.sidebar.caption(f"Data: {meta['data_min']} s/d {meta['data_max']}  \nDiperbarui: {meta['updated']}")

f = cube[cube["year"].between(*yr) & cube["risk_level"].isin(risks) & cube["facility_group"].isin(facs)]

st.title("🍽️ Dashboard Pengawasan Keamanan Pangan — Chicago")
st.caption("Sumber: Chicago Food Inspections (data.cityofchicago.org). Fail rate = FAIL ÷ inspeksi evaluable "
           "(Pass, Pass w/ Conditions, Fail). Hasil bersifat deskriptif dan asosiatif, bukan penilaian kausal.")

if f.empty:
    st.warning("Tidak ada data untuk kombinasi filter ini.")
    st.stop()

# ---------------- KPI ----------------
tot = int(f["n"].sum())
ev = int(f.loc[f["results_std"].isin(EVAL), "n"].sum())
fl = int(f.loc[f["results_std"] == "FAIL", "n"].sum())
hi = int(f.loc[f["risk_level"] == "High", "n"].sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total inspeksi", f"{tot:,}")
c2.metric("Inspeksi evaluable", f"{ev:,}")
c3.metric("Fail rate", f"{(fl / ev * 100):.1f}%" if ev else "n/a")
c4.metric("Porsi Risk 1 (High)", f"{(hi / tot * 100):.1f}%")

t1, t2, t3, t4, t5 = st.tabs(["Tren", "Risiko & Hasil", "Fasilitas & Wilayah", "Kandidat Prioritas", "Tentang & Tata Kelola"])

# ---------------- Tab 1: Tren ----------------
with t1:
    m = rate(f, ["year", "month"])
    m["ym"] = pd.to_datetime(dict(year=m["year"], month=m["month"], day=1))
    m = m.sort_values("ym")
    a, b = st.columns(2)
    a.plotly_chart(px.line(m, x="ym", y="n", title="Jumlah inspeksi per bulan", labels={"ym": "Bulan", "n": "Inspeksi"}),
                   use_container_width=True)
    b.plotly_chart(px.line(m, x="ym", y="fail_rate", title="Fail rate per bulan (%)", labels={"ym": "Bulan", "fail_rate": "%"}),
                   use_container_width=True)
    st.caption("Jumlah inspeksi mencerminkan kebijakan alokasi dan kapasitas, bukan tingkat masalah. "
               "Fail rate pada bulan dengan inspeksi sedikit kurang stabil.")

# ---------------- Tab 2: Risiko ----------------
with t2:
    rr = f.groupby(["risk_level", "results_std"], as_index=False)["n"].sum()
    rr["persen"] = rr["n"] / rr.groupby("risk_level")["n"].transform("sum") * 100
    fig = px.bar(rr, x="risk_level", y="persen", color="results_std", barmode="stack",
                 category_orders={"risk_level": RISK_ORDER}, title="Komposisi hasil inspeksi menurut tingkat risiko (%)",
                 labels={"risk_level": "Risiko", "persen": "%", "results_std": "Hasil"})
    st.plotly_chart(fig, use_container_width=True)
    pv = rr.pivot(index="risk_level", columns="results_std", values="n").fillna(0).astype(int)
    st.dataframe(pv.reindex([r for r in RISK_ORDER if r in pv.index]), use_container_width=True)

# ---------------- Tab 3: Fasilitas & Wilayah ----------------
with t3:
    fr = rate(f, "facility_group")
    st.subheader("Lima jenis fasilitas dengan jumlah FAIL terbanyak")
    top5 = fr.nlargest(5, "fl")
    st.plotly_chart(px.bar(top5, x="facility_group", y="fl", text="fail_rate",
                           labels={"facility_group": "Fasilitas", "fl": "Jumlah FAIL", "fail_rate": "Fail rate (%)"}),
                    use_container_width=True)
    st.caption("Label batang = fail rate (%). Jumlah FAIL besar belum tentu berarti fail rate tinggi.")

    a, b = st.columns(2)
    with a:
        min_n = st.slider("Minimal inspeksi evaluable (jenis fasilitas)", 10, 1000, 100, step=10)
        r1 = fr[fr["ev"] >= min_n].sort_values("fail_rate", ascending=False).head(15)
        st.plotly_chart(px.bar(r1, x="fail_rate", y="facility_group", orientation="h", title="Fail rate per jenis fasilitas (%)",
                               labels={"fail_rate": "%", "facility_group": ""}).update_yaxes(autorange="reversed"),
                        use_container_width=True)
    with b:
        it = rate(f, "inspection_type")
        it = it[it["ev"] >= 100].sort_values("fail_rate", ascending=False).head(15)
        st.plotly_chart(px.bar(it, x="fail_rate", y="inspection_type", orientation="h", title="Fail rate per jenis inspeksi (%)",
                               labels={"fail_rate": "%", "inspection_type": ""}).update_yaxes(autorange="reversed"),
                        use_container_width=True)

    st.subheader("ZIP Code dengan proporsi FAIL tertinggi")
    min_z = st.slider("Minimal inspeksi evaluable (ZIP)", 30, 1000, 100, step=10)
    z = rate(zips[zips["year"].between(*yr)], "zip")
    z = z[z["ev"] >= min_z].sort_values("fail_rate", ascending=False).head(15)
    st.plotly_chart(px.bar(z, x="zip", y="fail_rate", hover_data=["ev", "fl"], labels={"zip": "ZIP", "fail_rate": "Fail rate (%)"}),
                    use_container_width=True)
    st.caption("Filter risiko dan fasilitas tidak berlaku untuk grafik ZIP. ZIP dapat mencerminkan campuran jenis usaha "
               "dan intensitas inspeksi, bukan semata kualitas pengelolaan.")

# ---------------- Tab 4: Kandidat prioritas ----------------
with t4:
    pw = get_password()
    if pw and not st.session_state.get("auth"):
        entered = st.text_input("Kata sandi untuk melihat daftar kandidat (data internal)", type="password")
        if entered and entered == pw:
            st.session_state["auth"] = True
            st.rerun()
        elif entered:
            st.error("Kata sandi salah.")
        st.stop()

    st.warning("Skor ini **alat bantu** untuk meninjau jadwal inspeksi, bukan bukti pelanggaran dan bukan dasar sanksi. "
               "Keputusan akhir ada pada petugas. Skor dihitung pada inspeksi terakhir tiap lisensi (proxy); "
               "pada operasional, skor perlu dihitung ulang dengan data terbaru.")
    k = st.slider("Jumlah kandidat ditampilkan", 10, 200, 30, step=10)
    c = cand[cand["risk_level"].isin(risks) & cand["facility_group"].isin(facs)].head(k).copy()

    def alasan(r):
        a = []
        if r["prev_fail"] == 1: a.append("gagal pada inspeksi terakhir")
        if r["prior_fail_rate"] >= 0.3: a.append(f"riwayat gagal {r['prior_fail_rate']:.0%}")
        if r["risk_level"] == "High": a.append("risiko tinggi")
        if r["has_history"] == 0: a.append("belum ada riwayat")
        return "; ".join(a) if a else "kombinasi fitur lain"

    c["alasan_utama"] = c.apply(alasan, axis=1)
    show = c[["dba_name", "address", "zip", "facility_group", "risk_level", "inspection_type",
              "inspeksi_terakhir", "skor_gagal", "alasan_utama"]]
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.download_button("Unduh daftar (CSV)", show.to_csv(index=False).encode("utf-8"), "kandidat_prioritas.csv", "text/csv")

# ---------------- Tab 5: Tentang ----------------
with t5:
    st.subheader("Kinerja model pada data uji (periode terbaru)")
    st.caption(f"Model: {meta['model']} · ambang {meta['threshold']} · uji {meta['test_start']} s/d {meta['test_end']}")
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    st.markdown("""
**Keterbatasan**
- Inspeksi tidak dipilih secara acak (berbasis risiko dan keluhan), sehingga data mencerminkan proses seleksi.
- Hasil asosiatif, bukan kausal; kelompok kecil menghasilkan persentase tidak stabil.
- Model dapat bias terhadap jenis fasilitas atau wilayah tertentu dan dapat menurun kinerjanya seiring waktu.

**Prinsip tata kelola**
- *Transparansi*: definisi indikator dan keterbatasan ditampilkan; skor disertai alasan utama.
- *Akuntabilitas*: keputusan inspeksi dan sanksi oleh petugas, bukan model.
- *Keadilan*: audit berkala per jenis fasilitas dan wilayah; sebagian inspeksi tetap acak.
- *Perlindungan data*: hanya data publik usaha; daftar kandidat dapat dilindungi kata sandi.
""")
