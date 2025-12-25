import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.integrate import odeint

# =========================
# PAGE CONFIG + CSS
# =========================
st.set_page_config(page_title="Lotka–Volterra BTC", page_icon="📈", layout="wide")

CUSTOM_CSS = """
<style>
:root{
  /* === BLUE DOMINANT THEME === */
  --bg0: #060B1A;          /* very dark navy */
  --bg1: #0B1226;          /* dark navy */
  --bg2: #0F1B38;          /* navy */
  --card: rgba(255,255,255,0.06);
  --card2: rgba(255,255,255,0.09);
  --border: rgba(255,255,255,0.10);
  --text: rgba(255,255,255,0.92);
  --muted: rgba(255,255,255,0.70);

  --primary: #3B82F6;      /* blue-500 */
  --primary2:#2563EB;      /* blue-600 */
  --accent:  #22D3EE;      /* cyan-400 */
  --shadow:  0 18px 40px rgba(0,0,0,0.35);
}

/* ===== Overall Background (blue dominant) ===== */
.stApp{
  color: var(--text);
  background:
    radial-gradient(900px circle at 12% 10%, rgba(59,130,246,0.35) 0%, rgba(59,130,246,0.0) 55%),
    radial-gradient(900px circle at 85% 18%, rgba(34,211,238,0.22) 0%, rgba(34,211,238,0.0) 55%),
    linear-gradient(180deg, var(--bg0) 0%, var(--bg1) 55%, var(--bg2) 100%);
}

/* ===== Make Streamlit default text/labels light ===== */
html, body, [class*="css"]  { color: var(--text) !important; }
p, li, span, label { color: var(--text) !important; }

/* ===== Sidebar ===== */
section[data-testid="stSidebar"]{
  background:
    linear-gradient(180deg, rgba(59,130,246,0.20) 0%, rgba(37,99,235,0.14) 45%, rgba(6,11,26,0.92) 100%);
  border-right: 1px solid rgba(255,255,255,0.10);
}
section[data-testid="stSidebar"] *{
  color: var(--text) !important;
}

/* ===== Hero ===== */
.hero{
  padding: 18px 18px;
  border-radius: 18px;
  background: linear-gradient(120deg, rgba(37,99,235,0.95), rgba(59,130,246,0.85), rgba(34,211,238,0.45));
  color: white;
  box-shadow: var(--shadow);
  margin-bottom: 14px;
  border: 1px solid rgba(255,255,255,0.14);
  position: relative;
  overflow: hidden;
}
.hero:before{
  content:"";
  position:absolute;
  inset:-120px -140px auto auto;
  width:360px;
  height:360px;
  background: radial-gradient(circle, rgba(255,255,255,0.14) 0%, rgba(255,255,255,0.0) 65%);
  transform: rotate(10deg);
}
.hero h1{ margin: 0; font-size: 28px; letter-spacing: 0.2px; }
.hero p{ margin: 6px 0 0 0; opacity: 0.92; }

/* ===== Cards ===== */
.card{
  border-radius: 16px;
  padding: 14px;
  background: var(--card);
  border: 1px solid var(--border);
  box-shadow: 0 10px 26px rgba(0,0,0,0.25);
  backdrop-filter: blur(10px);
}
.card b{ color: rgba(255,255,255,0.95) !important; }
.card small{ color: var(--muted) !important; }

/* ===== Tabs ===== */
div[data-baseweb="tab-list"]{
  gap: 8px;
}
button[data-baseweb="tab"]{
  border-radius: 12px !important;
  padding: 10px 14px !important;
  background: rgba(255,255,255,0.06) !important;
  border: 1px solid rgba(255,255,255,0.10) !important;
  color: var(--text) !important;
}
button[data-baseweb="tab"][aria-selected="true"]{
  background: linear-gradient(120deg, rgba(59,130,246,0.22), rgba(34,211,238,0.16)) !important;
  border: 1px solid rgba(59,130,246,0.35) !important;
}

/* ===== Buttons ===== */
.stButton>button{
  border-radius: 12px;
  padding: 0.60rem 0.95rem;
  border: 1px solid rgba(255,255,255,0.18);
  background: linear-gradient(120deg, var(--primary2), var(--primary), rgba(34,211,238,0.70));
  color: white !important;
  font-weight: 800;
  box-shadow: 0 16px 30px rgba(37,99,235,0.30);
}
.stButton>button:hover{
  transform: translateY(-1px);
  box-shadow: 0 22px 40px rgba(34,211,238,0.18);
}

/* ===== Inputs / Select / Slider backgrounds ===== */
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input,
div[data-testid="stDateInput"] input{
  background: rgba(255,255,255,0.06) !important;
  border-radius: 12px !important;
  border: 1px solid rgba(255,255,255,0.12) !important;
  color: var(--text) !important;
}

/* ===== Dataframe ===== */
div[data-testid="stDataFrame"]{
  border-radius: 14px;
  overflow: hidden;
  border: 1px solid rgba(255,255,255,0.12);
  box-shadow: 0 10px 26px rgba(0,0,0,0.25);
  background: rgba(255,255,255,0.04);
}

/* ===== Alerts ===== */
div[data-testid="stAlert"]{
  border-radius: 14px;
  border: 1px solid rgba(255,255,255,0.12);
  box-shadow: 0 10px 26px rgba(0,0,0,0.25);
  background: rgba(255,255,255,0.06);
  color: var(--text) !important;
}

/* ===== Matplotlib figure background feel (optional) ===== */
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =========================
# HERO
# =========================
st.markdown(
    """
<div class="hero">
  <h1>📈 Simulasi Lotka–Volterra (Bitcoin)</h1>
  <p>Studi kasus: <b>Harga BTC (Close)</b> vs <b>Volume Transaksi</b></p>
</div>
""",
    unsafe_allow_html=True,
)


# =========================
# HELPERS
# =========================
DEFAULT_FILE = "btcusd_1-min_data.csv"

def detect_columns(df: pd.DataFrame):
    # Kolom yang sering ada di btcusd_1-min_data.csv
    # Timestamp, Open, High, Low, Close, Volume_(BTC), Volume_(Currency), Weighted_Price
    price_candidates = ["Close", "close", "Weighted_Price", "weighted_price", "Price", "price"]
    vol_candidates = ["Volume_(BTC)", "Volume (BTC)", "Volume_BTC", "volume_btc",
                      "Volume_(Currency)", "Volume (Currency)", "Volume_Currency", "volume_currency",
                      "Volume", "volume"]

    ts_candidates = ["Timestamp", "timestamp", "Date", "date", "Datetime", "datetime", "Time", "time"]

    price_col = next((c for c in price_candidates if c in df.columns), None)
    vol_col = next((c for c in vol_candidates if c in df.columns), None)
    ts_col = next((c for c in ts_candidates if c in df.columns), None)

    return ts_col, price_col, vol_col

def to_datetime_series(s: pd.Series) -> pd.Series:
    # Handle Timestamp (unix seconds) or already string date
    if np.issubdtype(s.dtype, np.number):
        # Assume unix seconds
        return pd.to_datetime(s, unit="s", errors="coerce")
    else:
        return pd.to_datetime(s, errors="coerce")

def minmax_scale(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(float)
    mn = np.nanmin(arr)
    mx = np.nanmax(arr)
    scaled = (arr - mn) / (mx - mn + 1e-12)
    return scaled

def lotka_volterra(z, t, alpha, beta, delta, gamma):
    x, y = z
    dxdt = alpha*x - beta*x*y
    dydt = delta*x*y - gamma*y
    return [dxdt, dydt]

@st.cache_data(show_spinner=False)
def load_csv(path_or_buffer):
    return pd.read_csv(path_or_buffer)

def resample_ts(df: pd.DataFrame, dt_col: str, price_col: str, vol_col: str, rule: str):
    # rule: '1min', '5min', '15min', '1H', '1D'
    d = df[[dt_col, price_col, vol_col]].copy()
    d = d.dropna()
    d = d.set_index(dt_col).sort_index()

    # Harga: ambil mean (atau last), volume: sum
    # Untuk data menit, volume lebih masuk akal dijumlah
    out = pd.DataFrame({
        price_col: d[price_col].resample(rule).mean(),
        vol_col: d[vol_col].resample(rule).sum()
    }).dropna()

    return out.reset_index()

def plot_two_series(x, y, title, xlab="Index", ylab="Nilai"):
    fig = plt.figure()
    plt.plot(x, label="x (Volume)", linewidth=1.5)
    plt.plot(y, label="y (Harga)", linewidth=1.5)
    plt.title(title)
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.grid(True, alpha=0.25)
    plt.legend()
    return fig

def plot_simulation(t, x_sim, y_sim):
    fig = plt.figure()
    plt.plot(t, x_sim, label="x_sim (Volume)", linewidth=1.8)
    plt.plot(t, y_sim, label="y_sim (Harga)", linewidth=1.8)
    plt.title("Simulasi Lotka–Volterra")
    plt.xlabel("Waktu (t)")
    plt.ylabel("Nilai (scaled)")
    plt.grid(True, alpha=0.25)
    plt.legend()
    return fig

def plot_phase(x_sim, y_sim):
    fig = plt.figure(figsize=(6, 6))
    plt.plot(x_sim, y_sim, linewidth=1.4)
    plt.title("Phase Plot (x_sim vs y_sim)")
    plt.xlabel("x_sim (Volume)")
    plt.ylabel("y_sim (Harga)")
    plt.grid(True, alpha=0.25)
    return fig

def cross_corr_lag(x, y, max_lag=120):
    # x, y arrays already same length
    x = (x - x.mean()) / (x.std() + 1e-12)
    y = (y - y.mean()) / (y.std() + 1e-12)
    lags = np.arange(-max_lag, max_lag + 1)
    corr = []
    for lag in lags:
        if lag < 0:
            corr.append(np.corrcoef(x[:lag], y[-lag:])[0,1])
        elif lag > 0:
            corr.append(np.corrcoef(x[lag:], y[:-lag])[0,1])
        else:
            corr.append(np.corrcoef(x, y)[0,1])
    corr = np.array(corr)
    best_idx = int(np.nanargmax(np.abs(corr)))
    return lags, corr, lags[best_idx], corr[best_idx]

# =========================
# SIDEBAR CONTROLS
# =========================
st.sidebar.header("⚙️ Pengaturan Data & Simulasi")

st.sidebar.markdown("**Sumber data default:** `btcusd_1-min_data.csv` (tanpa upload).")
use_upload = st.sidebar.toggle("Upload CSV (opsional)", value=False)

uploaded = None
if use_upload:
    uploaded = st.sidebar.file_uploader("Upload file CSV", type=["csv"])

# Load data
with st.spinner("Memuat data..."):
    if uploaded is not None:
        df = load_csv(uploaded)
        data_source = "upload"
    else:
        if not os.path.exists(DEFAULT_FILE):
            st.error(
                f"File default `{DEFAULT_FILE}` tidak ditemukan.\n\n"
                f"Taruh file itu satu folder dengan `app.py`, atau aktifkan opsi upload di sidebar."
            )
            st.stop()
        df = load_csv(DEFAULT_FILE)
        data_source = "default file"

ts_col, price_col, vol_col = detect_columns(df)

# Fallback selection if detection fails
st.sidebar.subheader("🔎 Kolom Dataset")
cols = list(df.columns)

ts_col = st.sidebar.selectbox(
    "Kolom waktu (Timestamp/Date)",
    options=["(auto)"] + cols,
    index=0
)
price_col = st.sidebar.selectbox(
    "Kolom harga (Close/Weighted_Price)",
    options=["(auto)"] + cols,
    index=0
)
vol_col = st.sidebar.selectbox(
    "Kolom volume (Volume_(BTC)/Volume_(Currency))",
    options=["(auto)"] + cols,
    index=0
)

# Apply auto if selected
auto_ts, auto_price, auto_vol = detect_columns(df)
if ts_col == "(auto)":
    ts_col = auto_ts
if price_col == "(auto)":
    price_col = auto_price
if vol_col == "(auto)":
    vol_col = auto_vol

if ts_col is None or price_col is None or vol_col is None:
    st.error("Kolom belum lengkap terdeteksi. Pilih kolom secara manual dari sidebar.")
    st.stop()

# Convert time & clean
d = df[[ts_col, price_col, vol_col]].copy()
d[ts_col] = to_datetime_series(d[ts_col])
d[price_col] = pd.to_numeric(d[price_col], errors="coerce")
d[vol_col] = pd.to_numeric(d[vol_col], errors="coerce")
d = d.dropna(subset=[ts_col, price_col, vol_col]).sort_values(ts_col).reset_index(drop=True)

# Resample
st.sidebar.subheader("⏱️ Agregasi/Resampling")
rule = st.sidebar.selectbox(
    "Pilih interval (biar lebih ringan & jelas)",
    options=["1min", "5min", "15min", "1H", "1D"],
    index=2
)

d2 = resample_ts(d, ts_col, price_col, vol_col, rule)

# Range filter
st.sidebar.subheader("📆 Rentang Waktu")
dt_min = d2[ts_col].min()
dt_max = d2[ts_col].max()

start_date = st.sidebar.date_input("Mulai", value=dt_min.date())
end_date = st.sidebar.date_input("Sampai", value=dt_max.date())

if start_date > end_date:
    st.sidebar.error("Tanggal mulai tidak boleh lebih besar dari tanggal akhir.")
    st.stop()

mask = (d2[ts_col].dt.date >= start_date) & (d2[ts_col].dt.date <= end_date)
d3 = d2.loc[mask].copy()

if len(d3) < 50:
    st.warning("Data setelah filter terlalu sedikit. Perlebar rentang tanggal atau pakai resampling lebih kecil.")
    # tetap lanjut, tapi kasih warning

# =========================
# MAIN: OVERVIEW
# =========================
top = st.columns([1.2, 1.0, 1.0, 1.0])
with top[0]:
    st.markdown('<div class="card"><b>📌 Data Source</b><br/>' + str(data_source) + '</div>', unsafe_allow_html=True)
with top[1]:
    st.markdown(f'<div class="card"><b>🧾 Rows (filtered)</b><br/>{len(d3):,}</div>', unsafe_allow_html=True)
with top[2]:
    st.markdown(f'<div class="card"><b>🕒 Interval</b><br/>{rule}</div>', unsafe_allow_html=True)
with top[3]:
    st.markdown(f'<div class="card"><b>📅 Range</b><br/>{start_date} → {end_date}</div>', unsafe_allow_html=True)

tabs = st.tabs(["📄 Data", "📊 Visualisasi", "🧪 Simulasi LV", "🔁 Lag Check", "ℹ️ Catatan"])

# =========================
# TAB: DATA
# =========================
with tabs[0]:
    st.subheader("Preview data (setelah resample & filter)")
    st.dataframe(d3.head(50), use_container_width=True)

    st.subheader("Statistik ringkas")
    c1, c2 = st.columns(2)
    with c1:
        st.write("Harga (price) — deskriptif")
        st.write(d3[price_col].describe())
    with c2:
        st.write("Volume — deskriptif")
        st.write(d3[vol_col].describe())

# =========================
# TAB: VISUALISASI
# =========================
with tabs[1]:
    st.subheader("Plot Harga & Volume (scaled)")
    x_raw = d3[vol_col].to_numpy(dtype=float)
    y_raw = d3[price_col].to_numpy(dtype=float)

    x = minmax_scale(x_raw) + 1e-6
    y = minmax_scale(y_raw) + 1e-6

    fig = plot_two_series(x, y, "Data Time Series (Scaled) — Volume vs Harga", xlab="Index waktu", ylab="Nilai (0–1)")
    st.pyplot(fig, clear_figure=True)

    st.subheader("Plot Harga (asli) dan Volume (asli)")
    fig2 = plt.figure()
    ax1 = plt.gca()
    ax1.plot(d3[ts_col], d3[price_col], label="Harga (Close)", linewidth=1.5)
    ax1.set_xlabel("Waktu")
    ax1.set_ylabel("Harga")
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(d3[ts_col], d3[vol_col], label="Volume", linewidth=1.2, alpha=0.7)
    ax2.set_ylabel("Volume")

    plt.title("Harga vs Volume (dua sumbu)")
    st.pyplot(fig2, clear_figure=True)

# =========================
# TAB: SIMULATION
# =========================
with tabs[2]:
    st.subheader("Simulasi Lotka–Volterra")

    st.markdown(
        """
Model:
- dx/dt = αx − βxy  
- dy/dt = δxy − γy  

Definisi:
- x = volume (scaled)  
- y = harga (scaled)
        """
    )

    cA, cB, cC, cD = st.columns(4)
    with cA:
        alpha = st.slider("α (pertumbuhan x)", 0.0, 3.0, 1.0, 0.05)
    with cB:
        beta = st.slider("β (tekanan y→x)", 0.0, 3.0, 1.2, 0.05)
    with cC:
        delta = st.slider("δ (dorongan x→y)", 0.0, 3.0, 0.9, 0.05)
    with cD:
        gamma = st.slider("γ (penurunan y)", 0.0, 3.0, 1.0, 0.05)

    cT1, cT2, cT3 = st.columns(3)
    with cT1:
        t_end = st.slider("t_end", 5, 200, 30, 1)
    with cT2:
        n_points = st.slider("titik simulasi", 200, 5000, 600, 50)
    with cT3:
        z_source = st.selectbox("Kondisi awal", ["pakai titik awal data", "pakai rata-rata data"], index=0)

    run = st.button("🚀 Jalankan Simulasi")

    x0 = float(x[0]) if z_source == "pakai titik awal data" else float(np.mean(x))
    y0 = float(y[0]) if z_source == "pakai titik awal data" else float(np.mean(y))

    st.markdown(
        f"<div class='card'><b>Kondisi awal</b><br/>x0={x0:.4f} • y0={y0:.4f}</div>",
        unsafe_allow_html=True,
    )

    if run:
        t = np.linspace(0, t_end, n_points)
        sol = odeint(lotka_volterra, [x0, y0], t, args=(alpha, beta, delta, gamma))
        x_sim = sol[:, 0]
        y_sim = sol[:, 1]

        fig_sim = plot_simulation(t, x_sim, y_sim)
        st.pyplot(fig_sim, clear_figure=True)

        fig_phase = plot_phase(x_sim, y_sim)
        st.pyplot(fig_phase, clear_figure=True)

        st.success("Selesai! Kalau osilasi kurang terlihat, coba tuning α β δ γ atau ubah t_end.")

# =========================
# TAB: LAG CHECK (susul-menyusul)
# =========================
with tabs[3]:
    st.subheader("Lag check (indikasi susul-menyusul)")
    st.write("Di sini kita cek korelasi silang sederhana (cross-correlation) antara x (volume) dan y (harga) pada beberapa lag.")

    max_lag = st.slider("Max lag (jumlah langkah)", 10, 500, 120, 10)
    x_raw = d3[vol_col].to_numpy(dtype=float)
    y_raw = d3[price_col].to_numpy(dtype=float)
    x = minmax_scale(x_raw)
    y = minmax_scale(y_raw)

    lags, corr, best_lag, best_corr = cross_corr_lag(x, y, max_lag=max_lag)

    st.markdown(
        f"<div class='card'><b>Lag terbaik</b><br/>lag = {best_lag} langkah • corr = {best_corr:.3f}</div>",
        unsafe_allow_html=True,
    )

    fig = plt.figure()
    plt.plot(lags, corr, linewidth=1.6)
    plt.axvline(best_lag, linestyle="--", linewidth=1.2)
    plt.title("Cross-correlation (x vs y) pada berbagai lag")
    plt.xlabel("Lag (langkah)")
    plt.ylabel("Korelasi")
    plt.grid(True, alpha=0.25)
    st.pyplot(fig, clear_figure=True)

    st.info(
        "Interpretasi singkat:\n"
        "- lag > 0 artinya x (volume) cenderung mendahului y (harga)\n"
        "- lag < 0 artinya y (harga) cenderung mendahului x (volume)\n"
        "Ini hanya indikasi statistik sederhana, bukan kesimpulan kausal."
    )
