import streamlit as st
import pandas as pd
from ortools.sat.python import cp_model

st.set_page_config(page_title="Montaj Hattı Dengeleme", layout="wide")

# =========================================================
# VERİ
# =========================================================
I = range(1, 64)
J = range(1, 37)
W = range(1, 37)

t_raw = {
    1: 2.43,  2: 9.79,  3: 2.12,  4: 9.92,  5: 4.66,  6: 11.58,
    7: 1.01,  8: 1.44,  9: 9.66, 10: 10.30, 11: 0.49, 12: 7.13,
    13: 7.18, 14: 2.44, 15: 3.58, 16: 4.90, 17: 3.21, 18: 7.78,
    19: 11.27, 20: 11.35, 21: 0.80, 22: 3.31, 23: 9.83, 24: 0.80,
    25: 4.61, 26: 5.20, 27: 11.89, 28: 6.30, 29: 13.32, 30: 0.98,
    31: 14.20, 32: 6.13, 33: 0.98, 34: 14.49, 35: 3.14, 36: 12.12,
    37: 1.07, 38: 5.14, 39: 5.63, 40: 0.57, 41: 10.13, 42: 0.90,
    43: 1.39, 44: 1.43, 45: 0.51, 46: 10.74, 47: 5.65, 48: 7.38,
    49: 1.71, 50: 15.09, 51: 7.31, 52: 6.93, 53: 10.72, 54: 1.31,
    55: 6.45, 56: 2.39, 57: 0.89, 58: 11.06, 59: 8.02, 60: 6.48,
    61: 3.13, 62: 0.53, 63: 7.74
}

SCALE = 100
t = {i: int(round(t_raw[i] * SCALE)) for i in t_raw}
P = [(i, i + 1) for i in range(1, 63)]
BIG_M = sum(t.values())

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("⚙️ Ayarlar")

st.sidebar.subheader("🏗️ Hat Parametreleri")
L = st.sidebar.number_input("Maksimum Yürüme Mesafesi (L)", 0, 100, 4)
D = st.sidebar.number_input("Hedef Üretim Miktarı (D)", 1, 500, 32)
T = st.sidebar.number_input("Vardiya Süresi (T - dk)", 1, 1000, 510)

st.sidebar.subheader("⚖️ Optimizasyon Kısıtları")
U_MAX = st.sidebar.slider("Maks. Operatör Doluluğu (U_MAX)", 0.10, 1.00, 0.95, 0.01)

st.sidebar.subheader("⏱️ Çözüm Ayarları")
time_limit = st.sidebar.slider("Senaryo Başına Süre Limiti (sn)", 5, 120, 30)
min_worker = st.sidebar.number_input("Minimum Operatör Sayısı", 1, 36, 1)
max_worker = st.sidebar.number_input("Maksimum Operatör Sayısı", 1, 36, 36)

selected_worker = st.sidebar.slider(
    "Detaylı Rapor İçin Operatör Seç",
    1, 36, 29
)

run_button = st.sidebar.button("🚀 Tüm Senaryoları Hesapla ve Analiz Et")

# =========================================================
# MODEL
# =========================================================
def solve_model(exact_workers, L, D, T, U_MAX, time_limit):
    d = {j: {k: 2 * abs(j - k) for k in J} for j in J}

    model = cp_model.CpModel()

    x = {(i, j): model.NewBoolVar(f"x_{i}_{j}") for i in I for j in J}
    y = {(w, j): model.NewBoolVar(f"y_{w}_{j}") for w in W for j in J}
    z = {w: model.NewBoolVar(f"z_{w}") for w in W}

    l = {j: model.NewIntVar(0, BIG_M, f"l_{j}") for j in J}
    q = {(w, j): model.NewIntVar(0, BIG_M, f"q_{w}_{j}") for w in W for j in J}

    C = model.NewIntVar(0, BIG_M, "C")

    for i in I:
        model.Add(sum(x[i, j] for j in J) == 1)

    for i, h in P:
        model.Add(sum(j * x[i, j] for j in J) <= sum(j * x[h, j] for j in J))

    for j in J:
        model.Add(l[j] == sum(t[i] * x[i, j] for i in I))

    for j in J:
        model.Add(sum(y[w, j] for w in W) == 1)

    for w in W:
        for j in J:
            model.Add(y[w, j] <= z[w])

    for w in W:
        for j in J:
            model.Add(q[w, j] <= l[j])
            model.Add(q[w, j] <= BIG_M * y[w, j])
            model.Add(q[w, j] >= l[j] - BIG_M * (1 - y[w, j]))

    for w in W:
        model.Add(sum(q[w, j] for j in J) <= C)

        # Operatör doluluk kısıtı:
        # D * ürün başı yük <= U_MAX * T
        model.Add(D * sum(q[w, j] for j in J) <= int(U_MAX * T * SCALE))

    for j in J:
        model.Add(l[j] <= C)

    for w in W:
        for j in J:
            for k in J:
                if j < k and d[j][k] > L:
                    model.Add(y[w, j] + y[w, k] <= 1)

    model.Add(sum(z[w] for w in W) == exact_workers)

    model.Minimize(C)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8

    status = solver.Solve(model)

    if status not in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        return None

    solution = {
        "C": solver.Value(C) / SCALE,
        "used_workers": sum(solver.Value(z[w]) for w in W),
        "ops_of_station": {j: [] for j in J},
        "station_loads": {j: solver.Value(l[j]) / SCALE for j in J},
        "stations_of_worker": {w: [] for w in W},
        "worker_load_per_product": {
            w: sum(solver.Value(q[w, j]) for j in J) / SCALE for w in W
        },
        "worker_load_per_shift": {
            w: D * sum(solver.Value(q[w, j]) for j in J) / SCALE for w in W
        },
        "worker_U": {
            w: 100 * ((D / T) * (sum(solver.Value(q[w, j]) for j in J) / SCALE))
            for w in W
        }
    }

    solution["reachable_output"] = T / solution["C"] if solution["C"] > 0 else 0
    solution["meets_target"] = solution["reachable_output"] >= D

    for i in I:
        for j in J:
            if solver.Value(x[i, j]) == 1:
                solution["ops_of_station"][j].append(i)

    for w in W:
        for j in J:
            if solver.Value(y[w, j]) == 1:
                solution["stations_of_worker"][w].append(j)

    return solution

# =========================================================
# ARAYÜZ
# =========================================================
st.title("🏭 Montaj Hattı Dengeleme & Operatör Atama Sistemi")
st.write("Google OR-Tools CP-SAT Solver tabanlı dinamik optimizasyon arayüzü.")

if run_button:
    if min_worker > max_worker:
        st.error("Minimum operatör sayısı maksimumdan büyük olamaz.")
        st.stop()

    results = {}

    progress = st.progress(0)
    status_text = st.empty()

    worker_range = list(range(min_worker, max_worker + 1))

    for idx, eps in enumerate(worker_range):
        status_text.write(f"🔄 {eps} operatörlü senaryo çözülüyor...")
        results[eps] = solve_model(eps, L, D, T, U_MAX, time_limit)
        progress.progress((idx + 1) / len(worker_range))

    st.session_state["results"] = results
    st.success("Tüm senaryolar tamamlandı.")

if "results" in st.session_state:
    results = st.session_state["results"]

    summary_rows = []

    for eps, res in results.items():
        if res is None:
            summary_rows.append({
                "İşçi Sayısı": eps,
                "Çevrim Süresi": "Infeasible",
                "İstasyon": "-",
                "Kapasite": "-",
                "Durum": "Uygun çözüm yok"
            })
        else:
            summary_rows.append({
                "İşçi Sayısı": eps,
                "Çevrim Süresi": round(res["C"], 2),
                "İstasyon": 36,
                "Kapasite": round(res["reachable_output"], 2),
                "Durum": "Hedef Sağlanıyor" if res["meets_target"] else "Hedef Sağlanmıyor"
            })

    summary_df = pd.DataFrame(summary_rows)

    st.subheader("📊 Senaryo Özet Tablosu")
    st.dataframe(summary_df, use_container_width=True)

    feasible_results = {e: r for e, r in results.items() if r is not None}

    if feasible_results:
        best_eps = min(feasible_results, key=lambda e: feasible_results[e]["C"])
        best_res = feasible_results[best_eps]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("En İyi Operatör Sayısı", best_eps)
        col2.metric("Minimum Çevrim Süresi", f"{best_res['C']:.2f} dk")
        col3.metric("Ulaşılabilir Üretim", f"{best_res['reachable_output']:.2f}")
        col4.metric("Hedef", "Evet" if best_res["meets_target"] else "Hayır")

        st.subheader("📈 Çevrim Süresi - Operatör Sayısı")
        chart_df = summary_df[summary_df["Çevrim Süresi"] != "Infeasible"].copy()
        chart_df["Çevrim Süresi"] = chart_df["Çevrim Süresi"].astype(float)
        st.line_chart(chart_df, x="İşçi Sayısı", y="Çevrim Süresi")

        st.subheader(f"📋 Detaylı Rapor | Operatör Sayısı = {selected_worker}")

        if selected_worker not in results or results[selected_worker] is None:
            st.warning("Seçilen operatör sayısı için uygun çözüm bulunamadı.")
        else:
            res = results[selected_worker]

            col1, col2, col3 = st.columns(3)
            col1.metric("Çevrim Süresi", f"{res['C']:.2f} dk/ürün")
            col2.metric("Kullanılan Operatör", res["used_workers"])
            col3.metric("Kapasite", f"{res['reachable_output']:.2f} adet/vardiya")

            station_df = pd.DataFrame([
                {
                    "İstasyon": j,
                    "Operasyonlar": str(res["ops_of_station"][j]),
                    "Süre": round(res["station_loads"][j], 2)
                }
                for j in J
            ])

            worker_df = pd.DataFrame([
                {
                    "Operatör": w,
                    "Sorumlu İstasyonlar": str(res["stations_of_worker"][w]),
                    "Ürün Başı Yük": round(res["worker_load_per_product"][w], 2),
                    "Vardiya Yükü": round(res["worker_load_per_shift"][w], 2),
                    "Verimlilik (%)": round(res["worker_U"][w], 2)
                }
                for w in W
                if len(res["stations_of_worker"][w]) > 0
            ])

            st.markdown("### 🏭 Operasyon → İstasyon Atamaları")
            st.dataframe(station_df, use_container_width=True)

            st.markdown("### 👷 Operatör → İstasyon Atamaları")
            st.dataframe(worker_df, use_container_width=True)

            st.markdown("### 📌 İstasyon Yük Grafiği")
            st.bar_chart(station_df, x="İstasyon", y="Süre")

            st.markdown("### 📌 Operatör Verimlilik Grafiği")
            st.bar_chart(worker_df, x="Operatör", y="Verimlilik (%)")

else:
    st.info("Sol menüden parametreleri ayarla ve hesaplama butonuna bas.")
