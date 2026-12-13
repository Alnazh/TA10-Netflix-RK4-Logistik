"""
Simulator pertumbuhan pelanggan Netflix dengan model logistik dan Runge-Kutta Orde 4 (RK4).
Solver RK4 dibuat manual (tanpa scipy.integrate). scipy hanya dipakai untuk tombol
pencarian parameter otomatis (scipy.optimize.least_squares).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import least_squares

st.set_page_config(page_title="Simulasi Pelanggan Netflix (RK4)", page_icon="📺", layout="wide")

SERIES = ["Global", "UCAN", "EMEA", "LATM", "APAC"]
# Parameter bawaan = hasil tuning pada notebook TA-10 (r per kuartal, K dalam juta pelanggan)
DEFAULT = {
    "Global": (0.0994, 287.03),
    "UCAN": (0.0595, 85.14),
    "EMEA": (0.1369, 91.73),
    "LATM": (0.1196, 47.72),
    "APAC": (0.1492, 52.93),
}


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv(Path(__file__).parent / "dataset.csv", parse_dates=["Date"])


# ----------------------------------------------------------------------
# Model & solver (manual)
# ----------------------------------------------------------------------
def model_logistik(t, y, r, K):
    return np.array([r * y[0] * (1 - y[0] / K)])


def rk4_solver(func, y0, t_points, params=()):
    t_points = np.asarray(t_points, dtype=float)
    y = np.zeros((len(t_points), len(y0)))
    y[0] = y0
    for n in range(len(t_points) - 1):
        h = t_points[n + 1] - t_points[n]
        tn, yn = t_points[n], y[n]
        k1 = h * func(tn, yn, *params)
        k2 = h * func(tn + h / 2, yn + k1 / 2, *params)
        k3 = h * func(tn + h / 2, yn + k2 / 2, *params)
        k4 = h * func(tn + h, yn + k3, *params)
        y[n + 1] = yn + (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return y


def euler_solver(func, y0, t_points, params=()):
    t_points = np.asarray(t_points, dtype=float)
    y = np.zeros((len(t_points), len(y0)))
    y[0] = y0
    for n in range(len(t_points) - 1):
        h = t_points[n + 1] - t_points[n]
        y[n + 1] = y[n] + h * func(t_points[n], y[n], *params)
    return y


def simulasi(solver, y0, params, n_steps, h):
    """Simulasi dengan step size h (dalam kuartal), lalu ambil titik tiap kuartal."""
    per_kuartal = int(round(1 / h))
    t_fine = np.linspace(0, n_steps, n_steps * per_kuartal + 1)
    hasil = solver(model_logistik, [y0], t_fine, params)[:, 0]
    return hasil[::per_kuartal]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ----------------------------------------------------------------------
# State: parameter tiap seri disimpan agar tidak hilang saat berganti seri
# ----------------------------------------------------------------------
for s in SERIES:
    st.session_state[f"r_{s}"] = st.session_state.get(f"r_{s}", DEFAULT[s][0])
    st.session_state[f"K_{s}"] = st.session_state.get(f"K_{s}", DEFAULT[s][1])
st.session_state["seri"] = st.session_state.get("seri", "Global")


def reset_param():
    s = st.session_state["seri"]
    st.session_state[f"r_{s}"], st.session_state[f"K_{s}"] = DEFAULT[s]
    st.session_state["pesan"] = "Parameter dikembalikan ke nilai hasil tuning notebook."


def cari_otomatis():
    """Cari r dan K terbaik dengan least_squares + RK4 buatan sendiri (beberapa tebakan awal)."""
    df = load_data()
    s = st.session_state["seri"]
    y = df[s].values
    t_last = len(y) - 1

    def sisa(p):
        return simulasi(rk4_solver, y[0], tuple(p), t_last, 1.0) - y

    terbaik = None
    for faktor in (1.05, 1.5, 3.0, 10.0):
        h = least_squares(sisa, x0=[0.05, faktor * y.max()], bounds=([0.0, y.max()], [2.0, 50 * y.max()]))
        if terbaik is None or h.cost < terbaik.cost:
            terbaik = h
    st.session_state[f"r_{s}"], st.session_state[f"K_{s}"] = [float(v) for v in terbaik.x]
    st.session_state["pesan"] = "Parameter otomatis ditemukan (meminimalkan RMSE)."


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
df = load_data()
st.sidebar.header("⚙️ Parameter Simulasi")
seri = st.sidebar.radio("Seri data (juta pelanggan)", SERIES, key="seri",
                        format_func=lambda s: "Global (total)" if s == "Global" else s)
y_data = df[seri].values
n_data = len(y_data)

r = st.sidebar.slider("r (laju pertumbuhan, per kuartal)", 0.0, 0.5, step=0.001, format="%.3f", key=f"r_{seri}")
K = st.sidebar.slider("K (batas jenuh, juta pelanggan)", float(round(y_data.max() * 0.8)),
                      float(round(y_data.max() * 6)), step=1.0, format="%.0f", key=f"K_{seri}")

st.sidebar.divider()
h = st.sidebar.select_slider("Step size h (kuartal)", options=[1.0, 0.5, 0.25], value=1.0,
                             help="Makin kecil h, makin teliti. RK4 sudah akurat pada h = 1.")
horizon = st.sidebar.slider("Proyeksi ke depan setelah Q1 2024 (kuartal)", 0, 12, 0)
bandingkan_euler = st.sidebar.checkbox("Bandingkan dengan metode Euler", value=False)

c1, c2 = st.sidebar.columns(2)
c1.button("🔍 Cari otomatis", on_click=cari_otomatis, help="Mencari r dan K dengan least_squares.")
c2.button("↺ Reset", on_click=reset_param)
if "pesan" in st.session_state:
    st.sidebar.success(st.session_state.pop("pesan"))

# ----------------------------------------------------------------------
# Simulasi
# ----------------------------------------------------------------------
n_steps = (n_data - 1) + horizon
sim = simulasi(rk4_solver, y_data[0], (r, K), n_steps, h)
tgl = pd.date_range(df["Date"].iloc[0], periods=n_steps + 1, freq="QE")

e = rmse(sim[:n_data], y_data)
mape = 100 * np.mean(np.abs(sim[:n_data] - y_data) / y_data)

# ----------------------------------------------------------------------
# Tampilan utama
# ----------------------------------------------------------------------
st.title("📺 Simulasi Pertumbuhan Pelanggan Netflix")
st.caption("Model logistik diselesaikan dengan **Runge-Kutta Orde 4 (RK4) buatan sendiri**, "
           "lalu dibandingkan dengan data riil Kaggle (kuartal 2019 – 2024). "
           "Geser r dan K di sidebar dan lihat kurva simulasi berubah.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("RMSE", f"{e:,.2f} juta", f"{100 * e / y_data.max():.1f}% dari puncak data", delta_color="off")
m2.metric("MAPE", f"{mape:.1f}%")
m3.metric("Data terakhir / K", f"{100 * y_data[-1] / K:.0f}%")
m4.metric("Pertumbuhan awal", f"{100 * r:.1f}% per kuartal")

fig, ax = plt.subplots(figsize=(11, 4.8))
ax.scatter(df["Date"], y_data, s=24, color="black", label="Data riil (Kaggle)", zorder=3)
ax.plot(tgl, sim, color="tab:red", lw=2.4, label=f"Simulasi RK4 (h={h})")
if bandingkan_euler:
    sim_e = simulasi(euler_solver, y_data[0], (r, K), n_steps, h)
    ax.plot(tgl, sim_e, "--", color="tab:blue", lw=1.8, label=f"Simulasi Euler (h={h})")
ax.axhline(K, color="gray", ls=":", lw=1, label=f"K = {K:.0f}")
if horizon > 0:
    ax.axvspan(df["Date"].iloc[-1], tgl[-1], color="gray", alpha=0.15, label="Proyeksi (tanpa data)")
ax.set_title(f"Pelanggan {'global' if seri == 'Global' else seri}: data vs simulasi")
ax.set_ylabel("juta pelanggan")
ax.tick_params(axis="x", rotation=30)
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="lower right")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

if bandingkan_euler:
    sim_e = simulasi(euler_solver, y_data[0], (r, K), n_steps, h)
    st.info(f"Dengan parameter yang sama dan h = {h}: RMSE **Euler** = {rmse(sim_e[:n_data], y_data):,.3f} juta, "
            f"**RK4** = {e:,.3f} juta. Selisihnya kecil karena kurva logistik ini landai, "
            "tetapi Euler lebih menyimpang dari solusi eksak (lihat notebook).")

# ----------------------------------------------------------------------
# Tab informasi
# ----------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📖 Tentang model", "📊 Data & hasil", "ℹ️ Catatan"])

with tab1:
    st.markdown("**Model pertumbuhan logistik** (y = jumlah pelanggan dalam juta, t dalam kuartal):")
    st.latex(r"\frac{dy}{dt} = r\,y\left(1-\frac{y}{K}\right)")
    st.markdown("**Algoritma RK4** (empat kemiringan per langkah):")
    st.latex(r"k_1=hf(t_n,y_n),\; k_2=hf(t_n+\tfrac h2,y_n+\tfrac{k_1}{2}),\; "
             r"k_3=hf(t_n+\tfrac h2,y_n+\tfrac{k_2}{2}),\; k_4=hf(t_n+h,y_n+k_3)")
    st.latex(r"y_{n+1}=y_n+\tfrac16\,(k_1+2k_2+2k_3+k_4)")
    st.markdown(
        "- **r**: laju pertumbuhan per kuartal saat jumlah pelanggan masih jauh dari batas jenuh.\n"
        "- **K**: batas jenuh, yaitu jumlah pelanggan maksimum menurut model.\n"
        "- **Kondisi awal**: data kuartal pertama (Q1 2019).\n"
        "- **Seri**: Global (total) dan empat wilayah: UCAN (AS-Kanada), EMEA (Eropa, Timur Tengah, Afrika), "
        "LATM (Amerika Latin), APAC (Asia Pasifik)."
    )

with tab2:
    hasil_df = pd.DataFrame({"Tanggal": tgl, "Simulasi": sim.round(2)})
    hasil_df["Data"] = np.r_[y_data, np.full(n_steps + 1 - n_data, np.nan)]
    st.dataframe(hasil_df, hide_index=True)
    st.download_button("⬇️ Unduh hasil simulasi (CSV)", hasil_df.to_csv(index=False).encode("utf-8"),
                       file_name=f"hasil_simulasi_{seri}.csv", mime="text/csv")

with tab3:
    st.markdown(
        "**Sumber data:** [Netflix OTT Revenue And Subscribers (CSV File), Kaggle]"
        "(https://www.kaggle.com/datasets/mauryansshivam/netflix-ott-revenue-and-subscribers-csv-file). "
        "Jumlah pelanggan berbayar per kuartal (31 Maret 2019 – 31 Maret 2024), dalam juta orang.\n\n"
        "**Keterbatasan:**\n"
        "1. Hanya 21 titik data, sehingga nilai K kurang pasti. Pada EMEA dan LATM, K menempel pada data tertinggi karena kedua wilayah masih tumbuh.\n"
        "2. Pertumbuhan sempat mendatar pada 2022 lalu menguat lagi pada 2023–2024, sedangkan kurva logistik hanya melambat. Proyeksi kemungkinan terlalu rendah.\n"
        "3. Faktor luar (harga, kebijakan akun, persaingan) tidak dimodelkan.\n"
        "4. Proyeksi hanyalah ekstrapolasi model dengan parameter yang dipilih, bukan ramalan resmi."
    )
