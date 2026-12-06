"""
Tahap 8 Checklist Tech-Stack ASAH: Dasbor Interaktif Persediaan Warung Sembako Mbak Hesti
Capstone Project Asah 2026 - Tim A26-CS153

Teknologi: Streamlit + Plotly + Pandas + NumPy
Cara menjalankan:
    python -m pip install -r requirements_dashboard.txt
    streamlit run dashboard_streamlit.py
"""

from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MASTER_PATH = BASE_DIR / "master_produk_persediaan.csv"
MOV_PATH = BASE_DIR / "riwayat_pergerakan_stok_sintetis.csv"

REQUIRED_MASTER_COLS = [
    "product_id",
    "nama_produk",
    "kategori",
    "satuan",
    "pemasok_referensi",
    "jenis_pengelolaan",
    "harga_beli_satuan_aktual",
    "harga_jual",
    "batas_minimum",
    "jumlah_stok",
]

REQUIRED_MOV_COLS = [
    "movement_id",
    "tanggal",
    "product_id",
    "nama_produk",
    "jenis_pergerakan",
    "jumlah",
    "stok_sebelum",
    "stok_sesudah",
    "pengguna",
    "peran_pengguna",
]

COLOR_MAP = {
    "Normal": "#2E7D32",
    "Menipis": "#F59E0B",
    "Habis": "#DC2626",
    "Non-Fisik": "#64748B",
}

st.set_page_config(
    page_title="Dashboard Persediaan — Warung Sembako Mbak Hesti (A26-CS153)",
    page_icon="📦",
    layout="wide",
)


def validate_and_enrich_master(df: pd.DataFrame) -> pd.DataFrame:
    """Memvalidasi skema master produk & menghitung ulang kolom turunan + aturan status stok."""
    missing = [c for c in REQUIRED_MASTER_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan pada file master: {missing}")

    out = df.copy()
    out["jenis_pengelolaan"] = out["jenis_pengelolaan"].astype(str).str.strip().str.lower()

    for col in ["harga_beli_satuan_aktual", "harga_jual", "batas_minimum", "jumlah_stok"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    fisik_mask = out["jenis_pengelolaan"] == "fisik"
    if fisik_mask.sum() == 0:
        raise ValueError("Tidak ditemukan baris dengan jenis_pengelolaan == 'fisik'.")

    if (out.loc[fisik_mask, "jumlah_stok"] < 0).any():
        raise ValueError("Terdapat nilai jumlah_stok negatif pada produk fisik.")
    if (out.loc[fisik_mask, "batas_minimum"] <= 0).any():
        raise ValueError("Terdapat nilai batas_minimum <= 0 pada produk fisik.")

    # Hitung ulang seluruh fitur turunan secara konsisten (anti inkonsistensi saat upload/API)
    out["selisih_stok"] = np.where(fisik_mask, out["jumlah_stok"] - out["batas_minimum"], np.nan)
    out["rasio_stok_minimum"] = np.where(
        fisik_mask, np.round(out["jumlah_stok"] / out["batas_minimum"], 2), np.nan
    )
    out["margin_rp"] = np.where(
        fisik_mask & out["harga_beli_satuan_aktual"].notna(),
        out["harga_jual"] - out["harga_beli_satuan_aktual"],
        np.nan,
    )
    out["margin_persen"] = np.where(
        fisik_mask & out["harga_beli_satuan_aktual"].gt(0),
        np.round(out["margin_rp"] / out["harga_beli_satuan_aktual"] * 100, 2),
        np.nan,
    )
    out["nilai_persediaan"] = np.where(
        fisik_mask & out["harga_beli_satuan_aktual"].notna(),
        out["jumlah_stok"] * out["harga_beli_satuan_aktual"],
        np.nan,
    )

    def _status(row):
        if row["jenis_pengelolaan"] != "fisik":
            return "Non-Fisik"
        if pd.isna(row["jumlah_stok"]) or pd.isna(row["batas_minimum"]):
            return "Normal"
        if row["jumlah_stok"] == 0:
            return "Habis"
        return "Menipis" if row["jumlah_stok"] <= row["batas_minimum"] else "Normal"

    out["status_stok"] = out.apply(_status, axis=1)
    if "sumber_data_produk" not in out.columns:
        out["sumber_data_produk"] = "data_eksternal_diunggah"
    if "catatan_validasi" not in out.columns:
        out["catatan_validasi"] = ""
    return out


def validate_movements(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_MOV_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan pada file riwayat: {missing}")
    out = df.copy()
    out["tanggal_dt"] = pd.to_datetime(out["tanggal"], errors="coerce")
    if out["tanggal_dt"].isna().any():
        raise ValueError("Format kolom tanggal pada riwayat tidak valid (gunakan YYYY-MM-DD).")
    if "keterangan" not in out.columns:
        out["keterangan"] = ""
    return out


@st.cache_data
def load_default_data():
    master = validate_and_enrich_master(pd.read_csv(MASTER_PATH))
    mov = validate_movements(pd.read_csv(MOV_PATH))
    return master, mov


def fetch_from_url(url: str, bearer_token: str = "") -> pd.DataFrame:
    """Mengambil data dari URL CSV publik (GitHub/Google Sheets) atau REST API JSON Express.js."""
    url_clean = url.strip()
    headers = {"User-Agent": "A26-CS153-Dashboard/1.0"}
    if bearer_token.strip():
        headers["Authorization"] = f"Bearer {bearer_token.strip()}"

    req = Request(url_clean, headers=headers)
    try:
        with urlopen(req, timeout=10) as resp:
            content_type = resp.headers.get("Content-Type", "").lower()
            raw_bytes = resp.read()
    except (HTTPError, URLError, TimeoutError) as exc:
        raise ConnectionError(f"Gagal mengakses sumber data ({exc})") from exc

    text = raw_bytes.decode("utf-8-sig")
    if "json" in content_type or text.lstrip().startswith(("[", "{")):
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            # Mendukung struktur umum Express.js: { data: [...] } atau { products: [...] }
            for key in ("data", "products", "items", "results"):
                if isinstance(parsed.get(key), list):
                    parsed = parsed[key]
                    break
        if not isinstance(parsed, list):
            raise ValueError("Format JSON API harus berupa array objek produk atau objek dengan key 'data'.")
        return pd.DataFrame(parsed)

    from io import StringIO
    return pd.read_csv(StringIO(text))


def format_rp(val: float) -> str:
    return f"Rp{int(round(val)):,}".replace(",", ".")


def main():
    default_master, default_mov = load_default_data()

    # =========================================================================
    # PEMBARUAN DATA: UNGGAH FILE ATAU KONEKSI SUMBER DATA (CHECKLIST #9B)
    # =========================================================================
    st.sidebar.header("Sumber & Pembaruan Data")
    data_mode = st.sidebar.selectbox(
        "Pilih Sumber Data",
        options=[
            "File Lokal Default (Dataset Proyek)",
            "Unggah File CSV Baru",
            "Koneksi API Backend / URL CSV Online",
        ],
    )

    master = default_master
    mov = default_mov
    active_source_label = "File Lokal Default (`master_produk_persediaan.csv`)"

    if data_mode == "Unggah File CSV Baru":
        st.sidebar.download_button(
            label="⬇️ Unduh Template Master CSV",
            data=default_master.to_csv(index=False).encode("utf-8"),
            file_name="template_master_produk_persediaan.csv",
            mime="text/csv",
        )
        uploaded_master = st.sidebar.file_uploader(
            "Unggah Master Produk (.csv)", type=["csv"], key="upload_master"
        )
        uploaded_mov = st.sidebar.file_uploader(
            "Unggah Riwayat Pergerakan (.csv, opsional)", type=["csv"], key="upload_mov"
        )

        if uploaded_master is not None:
            try:
                master = validate_and_enrich_master(pd.read_csv(uploaded_master))
                active_source_label = f"File Unggahan: `{uploaded_master.name}` ({len(master)} baris)"
                st.sidebar.success("Master CSV valid & berhasil dimuat (fitur turunan dihitung ulang otomatis).")
            except Exception as exc:
                st.sidebar.error(f"Validasi master CSV gagal: {exc}. Menggunakan data default.")

        if uploaded_mov is not None:
            try:
                mov = validate_movements(pd.read_csv(uploaded_mov))
                st.sidebar.success(f"Riwayat CSV valid: {uploaded_mov.name} ({len(mov)} baris).")
            except Exception as exc:
                st.sidebar.error(f"Validasi riwayat CSV gagal: {exc}. Menggunakan riwayat default.")

    elif data_mode == "Koneksi API Backend / URL CSV Online":
        source_url = st.sidebar.text_input(
            "URL Endpoint REST API JSON / Raw CSV",
            placeholder="https://backend-tim.vercel.app/api/products atau URL CSV",
        )
        api_token = st.sidebar.text_input(
            "Bearer Token (Opsional jika endpoint terproteksi JWT)",
            type="password",
        )
        refresh_btn = st.sidebar.button("🔄 Muat / Segarkan Data dari Sumber")

        if source_url.strip() and (refresh_btn or "remote_master_df" not in st.session_state or st.session_state.get("remote_url") != source_url.strip()):
            try:
                fetched = fetch_from_url(source_url, api_token)
                st.session_state["remote_master_df"] = validate_and_enrich_master(fetched)
                st.session_state["remote_url"] = source_url.strip()
                st.sidebar.success(f"Koneksi berhasil! {len(fetched)} produk dimuat dari sumber eksternal.")
            except Exception as exc:
                st.sidebar.error(f"Koneksi gagal: {exc}. Menampilkan data default.")

        if "remote_master_df" in st.session_state and st.session_state.get("remote_url") == source_url.strip():
            master = st.session_state["remote_master_df"]
            active_source_label = f"Koneksi Eksternal: `{source_url.strip()}` ({len(master)} baris)"

    st.sidebar.divider()

    fisik_all = master[master["jenis_pengelolaan"] == "fisik"].copy()
    non_fisik_all = master[master["jenis_pengelolaan"] == "non_fisik"].copy()

    # =========================================================================
    # HEADER & DISCLAIMER TRANSPARANSI DATA
    # =========================================================================
    st.title("📦 Dasbor Analisis Persediaan & Daftar Restock")
    st.caption(
        f"**Warung Sembako Mbak Hesti** — Capstone Project Asah 2026 | **Tim A26-CS153** | Sumber aktif: {active_source_label}"
    )
    st.info(
        "**Transparansi Sumber Data & Batasan:** Katalog produk dan referensi harga beli berasal dari **data aktual UMKM** "
        "(buku catatan kulakan & 5 faktur distributor), sedangkan angka stok, batas minimum, harga jual, dan riwayat pergerakan "
        "merupakan **data sintetis terstruktur** untuk pembelajaran & pengujian MVP. "
        "Dasbor ini menyajikan profil kondisi persediaan snapshot, **bukan** data POS, **bukan** laporan laba rugi aktual, "
        "dan **bukan** prediksi pasti kehabisan stok."
    )

    # =========================================================================
    # SIDEBAR FILTER INTERAKTIF BERBASIS SKENARIO BISNIS (CHECKLIST #9)
    # =========================================================================
    st.sidebar.header("Filter Kondisi Bisnis")

    preset = st.sidebar.radio(
        "Mode Tampilan Cepat (Skenario Bisnis)",
        options=[
            "Semua Produk Fisik",
            "Fokus Belanja Hari Ini (Habis & Menipis)",
            "Stok Kritis (Habis / Rasio ≤ 0.25x)",
            "Barang Menumpuk (Overstock)",
            "Modal Bernilai Tinggi (Harga Beli ≥ Rp15.000)",
        ],
        index=0,
    )

    search_query = st.sidebar.text_input("Cari Nama Produk", placeholder="Contoh: Indomie, Telur, Rokok...")

    all_categories = sorted(fisik_all["kategori"].unique().tolist())
    selected_categories = st.sidebar.multiselect(
        "Kategori Produk Fisik", options=all_categories, default=all_categories
    )

    all_suppliers = sorted(fisik_all["pemasok_referensi"].unique().tolist())
    selected_suppliers = st.sidebar.multiselect(
        "Pemasok Referensi", options=all_suppliers, default=all_suppliers
    )

    all_statuses = ["Habis", "Menipis", "Normal"]
    selected_statuses = st.sidebar.multiselect(
        "Status Stok", options=all_statuses, default=all_statuses
    )

    all_sources = sorted(fisik_all["sumber_data_produk"].unique().tolist())
    selected_sources = st.sidebar.multiselect(
        "Sumber Katalog Produk", options=all_sources, default=all_sources
    )

    valid_prices = fisik_all["harga_beli_satuan_aktual"].dropna()
    min_p = int(valid_prices.min()) if len(valid_prices) > 0 else 0
    max_p = int(valid_prices.max()) if len(valid_prices) > 0 else 1000
    if min_p < max_p:
        price_range = st.sidebar.slider(
            "Rentang Harga Beli Satuan Aktual (Rp)",
            min_value=min_p,
            max_value=max_p,
            value=(min_p, max_p),
            step=500,
        )
    else:
        price_range = (min_p, max_p)

    overstock_threshold = st.sidebar.slider(
        "Ambang Indikasi Overstock (Rasio Stok / Batas Minimum)",
        min_value=2.0,
        max_value=4.5,
        value=3.0,
        step=0.25,
    )

    # Terapkan filter dasar + preset skenario bisnis
    filtered = fisik_all[
        fisik_all["kategori"].isin(selected_categories)
        & fisik_all["pemasok_referensi"].isin(selected_suppliers)
        & fisik_all["status_stok"].isin(selected_statuses)
        & fisik_all["sumber_data_produk"].isin(selected_sources)
        & (fisik_all["harga_beli_satuan_aktual"] >= price_range[0])
        & (fisik_all["harga_beli_satuan_aktual"] <= price_range[1])
    ].copy()

    if preset == "Fokus Belanja Hari Ini (Habis & Menipis)":
        filtered = filtered[filtered["status_stok"].isin(["Habis", "Menipis"])]
    elif preset == "Stok Kritis (Habis / Rasio ≤ 0.25x)":
        filtered = filtered[filtered["rasio_stok_minimum"] <= 0.25]
    elif preset == "Barang Menumpuk (Overstock)":
        filtered = filtered[filtered["rasio_stok_minimum"] >= overstock_threshold]
    elif preset == "Modal Bernilai Tinggi (Harga Beli ≥ Rp15.000)":
        filtered = filtered[filtered["harga_beli_satuan_aktual"] >= 15000]

    if search_query.strip():
        filtered = filtered[
            filtered["nama_produk"].str.contains(search_query.strip(), case=False, na=False)
        ]

    # =========================================================================
    # INDIKATOR BISNIS UTAMA — BARIS 1 & BARIS 2 (CHECKLIST #9)
    # =========================================================================
    total_sku = len(filtered)
    cnt_habis = int((filtered["status_stok"] == "Habis").sum())
    cnt_menipis = int((filtered["status_stok"] == "Menipis").sum())
    cnt_normal = int((filtered["status_stok"] == "Normal").sum())
    cnt_restock = cnt_habis + cnt_menipis
    pct_normal = (cnt_normal / total_sku * 100) if total_sku > 0 else 0.0
    pct_restock = (cnt_restock / total_sku * 100) if total_sku > 0 else 0.0
    total_nilai = float(filtered["nilai_persediaan"].sum()) if total_sku > 0 else 0.0

    # Estimasi biaya tutup defisit hingga mencapai batas minimum (bukan rekomendasi pembelian optimal AI)
    deficit_units = np.maximum(0, filtered["batas_minimum"] - filtered["jumlah_stok"])
    est_biaya_defisit = float((deficit_units * filtered["harga_beli_satuan_aktual"]).sum()) if total_sku > 0 else 0.0

    over_slice = filtered[filtered["rasio_stok_minimum"] >= overstock_threshold]
    cnt_overstock = len(over_slice)
    nilai_overstock = float(over_slice["nilai_persediaan"].sum()) if cnt_overstock > 0 else 0.0
    median_rasio = float(filtered["rasio_stok_minimum"].median()) if total_sku > 0 else 0.0

    st.caption(f"Filter aktif: **{preset}** | Menampilkan **{total_sku}** dari {len(fisik_all)} SKU fisik (+ {len(non_fisik_all)} layanan digital non-fisik terpisah).")

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Tingkat Kesehatan Stok", f"{pct_normal:.1f}%", f"{cnt_normal} dari {total_sku} SKU Normal")
    r1c2.metric("Perlu Restock Aktif", f"{cnt_restock} SKU ({pct_restock:.1f}%)", f"{cnt_habis} Habis • {cnt_menipis} Menipis", delta_color="inverse")
    r1c3.metric("Nilai Modal Persediaan", format_rp(total_nilai), f"Median rasio stok {median_rasio:.2f}x")
    r1c4.metric(
        "Est. Tutup Defisit Minimum",
        format_rp(est_biaya_defisit),
        f"Acuan belanja {cnt_restock} SKU (keputusan tetap di Pemilik)",
        delta_color="off",
    )

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("Stok Habis (0 Unit)", f"{cnt_habis} SKU", "Prioritas Belanja #1", delta_color="inverse")
    r2c2.metric("Stok Menipis (≤ Min)", f"{cnt_menipis} SKU", "Prioritas Belanja #2", delta_color="off")
    r2c3.metric(f"Indikasi Overstock (≥{overstock_threshold:.2f}x)", f"{cnt_overstock} SKU", "Tahan pembelian ulang", delta_color="off")
    r2c4.metric("Modal Tertahan di Overstock", format_rp(nilai_overstock), f"{(nilai_overstock/total_nilai*100) if total_nilai>0 else 0:.1f}% dari total modal", delta_color="off")

    if total_sku == 0:
        st.warning("Tidak ada produk fisik yang sesuai dengan kombinasi filter saat ini. Ubah filter di sidebar.")
        return

    # =========================================================================
    # TABS ANALISIS INTERAKTIF (PB-1 s.d. PB-5)
    # =========================================================================
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Status & Prioritas (PB-1 & PB-2)",
            "2. Daftar Restock & Overstock (PB-3)",
            "3. Nilai Modal Persediaan (PB-4)",
            "4. Pergerakan Stok Sampel (PB-5)",
            "5. Katalog & Info Data",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: PB-1 & PB-2
    # -------------------------------------------------------------------------
    with tab1:
        col_a, col_b = st.columns([1, 1.5])

        with col_a:
            status_df = (
                filtered["status_stok"]
                .value_counts()
                .reindex(["Normal", "Menipis", "Habis"], fill_value=0)
                .reset_index()
            )
            status_df.columns = ["Status Stok", "Jumlah SKU"]
            fig_pie = px.pie(
                status_df,
                names="Status Stok",
                values="Jumlah SKU",
                hole=0.48,
                color="Status Stok",
                color_discrete_map=COLOR_MAP,
                title="PB-1: Proporsi Status Persediaan Fisik",
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label+value")
            fig_pie.update_layout(showlegend=False, margin=dict(t=45, b=10, l=10, r=10))
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_b:
            cat_ct = (
                filtered.groupby(["kategori", "status_stok"])
                .size()
                .reset_index(name="Jumlah SKU")
            )
            cat_order = (
                filtered.assign(is_restock=filtered["status_stok"].isin(["Habis", "Menipis"]))
                .groupby("kategori")["is_restock"]
                .sum()
                .sort_values(ascending=True)
                .index.tolist()
            )
            fig_cat = px.bar(
                cat_ct,
                y="kategori",
                x="Jumlah SKU",
                color="status_stok",
                orientation="h",
                category_orders={"kategori": cat_order, "status_stok": ["Habis", "Menipis", "Normal"]},
                color_discrete_map=COLOR_MAP,
                title="PB-2A: Distribusi Status Stok per Kategori (Diurutkan berdasarkan Kebutuhan Restock)",
                labels={"kategori": "Kategori", "status_stok": "Status"},
            )
            fig_cat.update_layout(barmode="stack", margin=dict(t=45, b=10, l=10, r=10))
            st.plotly_chart(fig_cat, use_container_width=True)

        st.subheader("PB-2B: Prioritas Pemasok Referensi untuk Belanja Restock")
        restock_only = filtered[filtered["status_stok"].isin(["Habis", "Menipis"])].copy()
        if len(restock_only) > 0:
            sup_df = (
                restock_only.groupby("pemasok_referensi")
                .agg(
                    jumlah_sku_restock=("product_id", "count"),
                    habis=("status_stok", lambda s: int((s == "Habis").sum())),
                    menipis=("status_stok", lambda s: int((s == "Menipis").sum())),
                )
                .sort_values(["jumlah_sku_restock", "habis"], ascending=[True, True])
                .reset_index()
            )
            fig_sup = px.bar(
                sup_df,
                y="pemasok_referensi",
                x="jumlah_sku_restock",
                orientation="h",
                text="jumlah_sku_restock",
                hover_data=["habis", "menipis"],
                color_discrete_sequence=["#1D4ED8"],
                title="Jumlah SKU Perlu Restock (Habis + Menipis) per Pemasok",
                labels={"pemasok_referensi": "Pemasok Referensi", "jumlah_sku_restock": "SKU Perlu Restock"},
            )
            fig_sup.update_traces(textposition="outside")
            fig_sup.update_layout(margin=dict(t=45, b=10, l=10, r=30))
            st.plotly_chart(fig_sup, use_container_width=True)
        else:
            st.success("Tidak ada produk berstatus Habis atau Menipis pada filter terpilih.")

    # -------------------------------------------------------------------------
    # TAB 2: PB-3 (Daftar Restock Prioritas + Defisit vs Overstock)
    # -------------------------------------------------------------------------
    with tab2:
        st.subheader("Daftar Restock Aktif (Prioritas: Habis → Menipis, Defisit Terdalam)")
        restock_list = (
            filtered[filtered["status_stok"].isin(["Habis", "Menipis"])]
            .assign(urutan_status=lambda d: d["status_stok"].map({"Habis": 0, "Menipis": 1}))
            .sort_values(["urutan_status", "selisih_stok", "rasio_stok_minimum"])
            .drop(columns=["urutan_status"])
        )

        if len(restock_list) > 0:
            show_cols = [
                "product_id", "nama_produk", "kategori", "pemasok_referensi",
                "satuan", "jumlah_stok", "batas_minimum", "selisih_stok",
                "rasio_stok_minimum", "status_stok", "harga_beli_satuan_aktual",
            ]
            st.dataframe(restock_list[show_cols], use_container_width=True, hide_index=True)
            st.download_button(
                label="⬇️ Unduh Daftar Restock Aktif (.csv)",
                data=restock_list[show_cols].to_csv(index=False).encode("utf-8"),
                file_name="daftar_restock_warung_mbak_hesti.csv",
                mime="text/csv",
            )
        else:
            st.success("Seluruh produk pada filter terpilih berada pada status Normal.")

        st.divider()
        col_d, col_o = st.columns(2)
        with col_d:
            top_def = (
                filtered.sort_values(["selisih_stok", "rasio_stok_minimum"])
                .head(10)
                .sort_values("selisih_stok", ascending=False)
            )
            fig_def = px.bar(
                top_def,
                y="nama_produk",
                x="selisih_stok",
                orientation="h",
                color="status_stok",
                color_discrete_map=COLOR_MAP,
                text="selisih_stok",
                title="PB-3A: Top-10 Produk Defisit Stok Terdalam",
                labels={"nama_produk": "Produk", "selisih_stok": "Selisih (Stok - Minimum)"},
            )
            fig_def.update_layout(margin=dict(t=45, b=10, l=10, r=10))
            st.plotly_chart(fig_def, use_container_width=True)

        with col_o:
            over_df = (
                filtered[filtered["rasio_stok_minimum"] >= overstock_threshold]
                .sort_values(["rasio_stok_minimum", "selisih_stok"], ascending=False)
                .head(10)
                .sort_values("rasio_stok_minimum", ascending=True)
            )
            if len(over_df) > 0:
                fig_ovr = px.bar(
                    over_df,
                    y="nama_produk",
                    x="rasio_stok_minimum",
                    orientation="h",
                    text="rasio_stok_minimum",
                    hover_data=["jumlah_stok", "batas_minimum", "kategori"],
                    color_discrete_sequence=["#0F766E"],
                    title=f"PB-3B: Top-10 Indikasi Overstock (Rasio ≥ {overstock_threshold:.2f}x)",
                    labels={"nama_produk": "Produk", "rasio_stok_minimum": "Rasio Stok / Minimum"},
                )
                fig_ovr.update_traces(texttemplate="%{text:.2f}x", textposition="outside")
                fig_ovr.update_layout(margin=dict(t=45, b=10, l=10, r=30))
                st.plotly_chart(fig_ovr, use_container_width=True)
            else:
                st.info(f"Tidak ada produk dengan rasio ≥ {overstock_threshold:.2f}x pada filter terpilih.")

    # -------------------------------------------------------------------------
    # TAB 3: PB-4 (Nilai Modal Persediaan)
    # -------------------------------------------------------------------------
    with tab3:
        val_cat = (
            filtered.groupby("kategori")["nilai_persediaan"]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )
        val_total = val_cat["nilai_persediaan"].sum()
        val_cat["kontribusi_%"] = (val_cat["nilai_persediaan"] / val_total * 100).round(2) if val_total > 0 else 0
        val_cat["kumulatif_%"] = val_cat["kontribusi_%"].cumsum().round(2)

        fig_pareto = go.Figure()
        fig_pareto.add_trace(
            go.Bar(
                x=val_cat["kategori"],
                y=val_cat["nilai_persediaan"],
                name="Nilai Persediaan (Rp)",
                marker_color="#1D4ED8",
                hovertemplate="%{x}<br>Nilai: Rp%{y:,.0f}<extra></extra>",
            )
        )
        fig_pareto.add_trace(
            go.Scatter(
                x=val_cat["kategori"],
                y=val_cat["kumulatif_%"],
                name="Kontribusi Kumulatif (%)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#DC2626", width=2.5),
                hovertemplate="%{x}<br>Kumulatif: %{y:.1f}%<extra></extra>",
            )
        )
        fig_pareto.update_layout(
            title="PB-4A: Pareto Konsentrasi Nilai Modal Persediaan per Kategori",
            yaxis=dict(title="Nilai Persediaan (Rp)"),
            yaxis2=dict(title="Kumulatif (%)", overlaying="y", side="right", range=[0, 108]),
            legend=dict(orientation="h", y=1.12),
            margin=dict(t=60, b=30, l=20, r=20),
        )
        st.plotly_chart(fig_pareto, use_container_width=True)

        fig_scatter = px.scatter(
            filtered,
            x="rasio_stok_minimum",
            y="nilai_persediaan",
            color="status_stok",
            size="harga_beli_satuan_aktual",
            hover_name="nama_produk",
            hover_data=["kategori", "jumlah_stok", "batas_minimum", "harga_beli_satuan_aktual"],
            color_discrete_map=COLOR_MAP,
            title="PB-4B: Peta Posisi Produk (Rasio Stok vs Nilai Modal Persediaan)",
            labels={
                "rasio_stok_minimum": "Rasio Stok terhadap Batas Minimum (x)",
                "nilai_persediaan": "Nilai Persediaan (Rp)",
                "status_stok": "Status Stok",
            },
        )
        fig_scatter.add_vline(x=1.0, line_dash="dash", line_color="#F59E0B", annotation_text="Batas Minimum (1.0x)")
        st.plotly_chart(fig_scatter, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 4: PB-5 (Riwayat Pergerakan Stok Sampel 30 SKU)
    # -------------------------------------------------------------------------
    with tab4:
        st.caption(
            "Menampilkan 117 catatan pergerakan stok pada **30 SKU sampel** (01–27 Nov 2026) yang saldo akhirnya "
            "terekonsiliasi 100% dengan tabel master. Catatan `barang_keluar` bukan merupakan data kasir (POS) penuh."
        )

        m_col1, m_col2 = st.columns([1.2, 1.8])
        with m_col1:
            min_d, max_d = mov["tanggal_dt"].min().date(), mov["tanggal_dt"].max().date()
            date_range = st.date_input("Rentang Tanggal Pengamatan", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        with m_col2:
            sample_products = ["Semua 30 SKU Sampel"] + sorted(mov["nama_produk"].unique().tolist())
            chosen_prod = st.selectbox("Filter Produk Sampel", options=sample_products)

        mov_f = mov.copy()
        if isinstance(date_range, tuple) and len(date_range) == 2:
            mov_f = mov_f[(mov_f["tanggal_dt"].dt.date >= date_range[0]) & (mov_f["tanggal_dt"].dt.date <= date_range[1])]
        if chosen_prod != "Semua 30 SKU Sampel":
            mov_f = mov_f[mov_f["nama_produk"] == chosen_prod]

        col_t1, col_t2 = st.columns([1.7, 1])
        with col_t1:
            daily = (
                mov_f[mov_f["jenis_pergerakan"].isin(["barang_masuk", "barang_keluar"])]
                .groupby(["tanggal_dt", "jenis_pergerakan"])["jumlah"]
                .sum()
                .reset_index()
            )
            if len(daily) > 0:
                fig_trend = px.line(
                    daily,
                    x="tanggal_dt",
                    y="jumlah",
                    color="jenis_pergerakan",
                    markers=True,
                    color_discrete_map={"barang_masuk": "#2E7D32", "barang_keluar": "#1D4ED8"},
                    title="PB-5A: Tren Harian Barang Masuk vs Barang Keluar",
                    labels={"tanggal_dt": "Tanggal", "jumlah": "Total Unit", "jenis_pergerakan": "Jenis"},
                )
                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.info("Tidak ada pencatatan masuk/keluar pada rentang dan produk terpilih.")

        with col_t2:
            keluar = mov_f[mov_f["jenis_pergerakan"] == "barang_keluar"].copy()
            if len(keluar) > 0:
                keluar["tipe_hari"] = np.where(
                    keluar["tanggal_dt"].dt.dayofweek >= 5, "Akhir Pekan (Sab-Min)", "Hari Kerja (Sen-Jum)"
                )
                hari_df = keluar.groupby("tipe_hari")["jumlah"].mean().round(2).reset_index()
                fig_hari = px.bar(
                    hari_df,
                    x="tipe_hari",
                    y="jumlah",
                    text="jumlah",
                    color="tipe_hari",
                    color_discrete_sequence=["#F59E0B", "#0F766E"],
                    title="PB-5B: Rata-rata Unit Keluar per Pencatatan",
                    labels={"tipe_hari": "Tipe Hari", "jumlah": "Rata-rata Unit"},
                )
                fig_hari.update_traces(texttemplate="%{text:.2f} unit", textposition="outside")
                fig_hari.update_layout(showlegend=False)
                st.plotly_chart(fig_hari, use_container_width=True)
            else:
                st.info("Tidak ada pencatatan barang_keluar pada filter ini.")

        st.subheader("PB-5C: Audit Penyesuaian Stok Fisik (Khusus Pemilik Warung — RBAC)")
        adj_df = mov_f[mov_f["jenis_pergerakan"] == "penyesuaian_stok"][
            ["movement_id", "tanggal", "nama_produk", "jumlah", "stok_sebelum", "stok_sesudah", "pengguna", "peran_pengguna", "keterangan"]
        ]
        if len(adj_df) > 0:
            st.dataframe(adj_df, use_container_width=True, hide_index=True)
        else:
            st.info("Tidak ada catatan penyesuaian stok pada rentang/produk terpilih.")

    # -------------------------------------------------------------------------
    # TAB 5: KATALOG LENGKAP & TRANSPARANSI DATA
    # -------------------------------------------------------------------------
    with tab5:
        st.subheader("Katalog Produk Fisik Terfilter")
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        st.subheader("Produk Layanan Digital (`non_fisik` — Dikecualikan dari Daftar Restock Fisik)")
        st.dataframe(
            non_fisik_all[["product_id", "nama_produk", "kategori", "satuan", "harga_jual", "status_stok", "catatan_validasi"]],
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
