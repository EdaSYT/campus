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
L = st.sidebar.number_input("Maksimum Yürüme Mesafesi (L)", min_value=0, max_value=100, value=4)
D = st.sidebar.number_input("Hedef Üretim Miktarı (D)", min_value=1, max_value=500, value=32)
T = st.sidebar.number_input("Vardiya Süresi (T - dk)", min_value=1, max_value=1000, value=510)

st.sidebar.subheader("⚖️ Optimizasyon Kısıtları")
U_MAX = st.sidebar.slider("Maks. Operatör Doluluğu (U_MAX)", 0.10, 1.00, 0.95, 0.01)

st.sidebar.subheader("⏱️ Çözüm Ayarları")
time_limit = st.sidebar.slider("Her Senaryo İçin Süre Limiti (sn)", 5, 120, 30)
epsilon_choice = st.sidebar.slider("Detaylı Rapor İçin Operatör Seç", 1, 36, 29)

run_button = st.sidebar.button("🚀 Tüm Senaryoları Hesapla ve Analiz Et")

# =========================================================
# MODEL FONKSİYONU - COLAB İLE AYNI
# =========================================================
def solve_model(exact_workers=None, time_limit=30):

    d = {
        j: {k: 2 * abs(j - k) for k in J}
        for j in J
    }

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
        model.Add(
            sum(j * x[i, j] for j in J)
            <=
            sum(j * x[h, j] for j in J)
        )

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

    for j in J:
        model.Add(l[j] <= C)

    for w in W:
        for j in J:
            for k in J:
                if j < k and d[j][k] > L:
                    model.Add(y[w, j] + y[w, k] <= 1)

    if exact_workers is not None:
        model.Add(sum(z[w] for w in W) == exact_workers)

    model.Minimize(C)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8

    status = solver.Solve(model)

    if status not in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        return None

    C_value = solver.Value(C) / SCALE

    solution = {
        "C": C_value,
        "used_workers": sum(solver.Value(z[w]) for w in W),
        "stations_of_worker": {w: [] for w in W},
        "ops_of_station": {j: [] for j in J},
        "station_loads": {j: solver.Value(l[j]) / SCALE for j in J},
        "worker_load_per_product": {
            w: sum(solver.Value(q[w, j]) for j in J) / SCALE for w in W
        },
        "worker_load_per_shift": {
            w: D * sum(solver.Value(q[w, j]) for j in J) / SCALE for w in W
        },
        "worker_U": {
            w: 100 * ((D / T) * (sum(solver.Value(q[w, j]) for j in J) / SCALE))
            for w in W
        },
        "reachable_output": T / C_value if C_value > 0 else float("inf"),
        "meets_target": (T / C_value >= D - 1e-6) if C_value > 0 else True,
    }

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
# ANA EKRAN
# =========================================================
st.title("🏭 Montaj Hattı Dengeleme & Operatör Atama Sistemi")
st.write("Google OR-Tools CP-SAT Solver tabanlı gelişmiş optimizasyon arayüzü.")

if run_button:

    results = {}

    progress_bar = st.progress(0)
    status_area = st.empty()

    for idx, eps in enumerate(range(1, len(W) + 1)):
        status_area.info(f"{eps} operatörlü senaryo çözülüyor...")

        results[eps] = solve_model(
            exact_workers=eps,
            time_limit=time_limit
        )

        progress_bar.progress((idx + 1) / len(W))

    st.session_state["results"] = results

    status_area.success("Tüm senaryolar çözüldü.")


# =========================================================
# SONUÇLAR
# =========================================================
if "results" in st.session_state:

    results = st.session_state["results"]

    feasible_eps = [e for e, res in results.items() if res is not None]

    if not feasible_eps:
        st.error("Hiçbir operatör sayısı için çözüm bulunamadı.")

    else:
        ideal_C = min(results[e]["C"] for e in feasible_eps)
        ideal_Z = min(results[e]["used_workers"] for e in feasible_eps)

        nadir_C = max(results[e]["C"] for e in feasible_eps)
        nadir_Z = max(results[e]["used_workers"] for e in feasible_eps)

        col1, col2 = st.columns(2)
        col1.metric("İdeal Nokta", f"({ideal_C:.2f}, {ideal_Z:.2f})")
        col2.metric("Nadir Nokta", f"({nadir_C:.2f}, {nadir_Z:.2f})")

        summary_data = []

        for eps in sorted(results.keys()):
            res = results[eps]

            if res is None:
                summary_data.append({
                    "Epsilon": eps,
                    "F1 (C)": "Infeasible",
                    "F2 (Z)": "-",
                    "Ulaşılabilir Üretim": "-",
                    "Hedef?": "-"
                })
            else:
                summary_data.append({
                    "Epsilon": eps,
                    "F1 (C)": round(res["C"], 2),
                    "F2 (Z)": res["used_workers"],
                    "Ulaşılabilir Üretim": round(res["reachable_output"], 2),
                    "Hedef?": "Evet" if res["meets_target"] else "Hayır"
                })

        summary_df = pd.DataFrame(summary_data)

        st.subheader("📊 Epsilon Senaryo Tablosu")
        st.dataframe(summary_df, use_container_width=True)

        chart_df = summary_df[summary_df["F1 (C)"] != "Infeasible"].copy()
        chart_df["F1 (C)"] = chart_df["F1 (C)"].astype(float)

        st.subheader("📈 Çevrim Süresi Grafiği")
        st.line_chart(chart_df, x="Epsilon", y="F1 (C)")

        st.divider()

        # =========================================================
        # DETAYLI RAPOR
        # =========================================================
        st.subheader(f"📋 Detaylı Senaryo Raporu | Operatör Sayısı = {epsilon_choice}")

        if epsilon_choice not in results or results[epsilon_choice] is None:
            st.warning(f"Epsilon = {epsilon_choice} için uygun çözüm bulunamadı.")

        else:
            res = results[epsilon_choice]

            c1, c2, c3, c4, c5 = st.columns(5)

            c1.metric("Çevrim Süresi", f"{res['C']:.2f} dk/ürün")
            c2.metric("Kullanılan Operatör", res["used_workers"])
            c3.metric("Maks. U", f"%{U_MAX * 100:.2f}")
            c4.metric("Ulaşılabilir Üretim", f"{res['reachable_output']:.2f}")
            c5.metric("Hedef Sağlanıyor mu?", "Evet" if res["meets_target"] else "Hayır")

            st.markdown("### [1] Operasyon → İstasyon Atamaları")

            station_rows = []

            for j in J:
                station_rows.append({
                    "İstasyon": j,
                    "Operasyonlar": str(res["ops_of_station"][j]),
                    "İstasyon Yükü": round(res["station_loads"][j], 2)
                })

            station_df = pd.DataFrame(station_rows)
            st.dataframe(station_df, use_container_width=True)

            st.markdown("### [2] İstasyon Yükleri")
            st.bar_chart(station_df, x="İstasyon", y="İstasyon Yükü")

            st.markdown("### [3] Operatör → İstasyon Atamaları")

            worker_rows = []

            for w in W:
                if len(res["stations_of_worker"][w]) > 0:
                    worker_rows.append({
                        "Operatör": w,
                        "Sorumlu İstasyonlar": str(res["stations_of_worker"][w]),
                        "Ürün Başı Yük": round(res["worker_load_per_product"][w], 2),
                        "Vardiya Yükü": round(res["worker_load_per_shift"][w], 2),
                        "U (%)": round(res["worker_U"][w], 2)
                    })

            worker_df = pd.DataFrame(worker_rows)
            st.dataframe(worker_df, use_container_width=True)

            st.markdown("### [4] Operatör Toplam Yükleri ve U Değerleri")
            st.bar_chart(worker_df, x="Operatör", y="U (%)")

            st.markdown("### [5] Mesafe Kontrolü")

            d = {
                j: {k: 2 * abs(j - k) for k in J}
                for j in J
            }

            distance_rows = []

            for w in W:
                sts = res["stations_of_worker"][w]

                if len(sts) >= 2:
                    for a in range(len(sts)):
                        for b in range(a + 1, len(sts)):
                            j = sts[a]
                            k = sts[b]

                            distance_rows.append({
                                "Operatör": w,
                                "İstasyon Çifti": f"{j}-{k}",
                                "Mesafe": d[j][k],
                                "Durum": "Uygun" if d[j][k] <= L else "İhlal"
                            })

            if distance_rows:
                distance_df = pd.DataFrame(distance_rows)
                st.dataframe(distance_df, use_container_width=True)
            else:
                st.info("Birden fazla istasyona atanmış operatör yok.")

else:
    st.info("Sol menüden parametreleri ayarla ve hesaplama butonuna bas.")
