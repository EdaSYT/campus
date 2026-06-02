import streamlit as st
import pandas as pd
from ortools.sat.python import cp_model

st.set_page_config(
    page_title="Montaj Hattı Dengeleme",
    page_icon="🏭",
    layout="wide"
)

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

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("⚙️ Ayarlar")

L = st.sidebar.number_input("Maksimum Yürüme Mesafesi (L)", 1, 20, 4)
D = st.sidebar.number_input("Hedef Üretim Miktarı (D)", 1, 200, 32)
T = st.sidebar.number_input("Vardiya Süresi (T - dk)", 1, 1000, 510)

U_MAX = st.sidebar.slider(
    "Maks. Operatör Doluluğu (U_MAX)",
    min_value=0.10,
    max_value=1.00,
    value=0.95,
    step=0.01
)

time_limit = st.sidebar.slider("Senaryo Başına Çözüm Süresi", 5, 120, 30, 5)
epsilon_choice = st.sidebar.slider("Detaylı Rapor İçin Operatör Seç", 1, 36, 29)

# =========================================================
# MODEL — COLAB İLE AYNI
# =========================================================
def solve_model(exact_workers=None, time_limit=30):

    BIG_M = sum(t.values())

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

    # DİKKAT:
    # U_MAX burada modele kısıt olarak eklenmiyor.
    # Çünkü Colab kodunda da U_MAX sadece raporda gösteriliyor.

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
        "solver_time": solver.WallTime()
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
# TABLOLAR
# =========================================================
def create_summary_table(results):
    rows = []

    for eps in sorted(results.keys()):
        res = results[eps]

        if res is None:
            rows.append({
                "Epsilon": eps,
                "F1 (C)": "Infeasible",
                "F2 (Z)": "-",
                "Ulaşılabilir Üretim": "-",
                "Hedef?": "-"
            })
        else:
            rows.append({
                "Epsilon": eps,
                "F1 (C)": round(res["C"], 2),
                "F2 (Z)": res["used_workers"],
                "Ulaşılabilir Üretim": round(res["reachable_output"], 2),
                "Hedef?": "Evet" if res["meets_target"] else "Hayır"
            })

    return pd.DataFrame(rows)


def create_station_table(res):
    rows = []

    for j in J:
        rows.append({
            "İstasyon": j,
            "Operasyonlar": ", ".join(map(str, res["ops_of_station"][j])),
            "Yük (dk)": round(res["station_loads"][j], 2)
        })

    return pd.DataFrame(rows)


def create_worker_table(res):
    rows = []

    for w in W:
        if len(res["stations_of_worker"][w]) > 0:
            u_value = res["worker_U"][w]

            rows.append({
                "Operatör": w,
                "Sorumlu İstasyonlar": ", ".join(map(str, res["stations_of_worker"][w])),
                "Ürün Başı Yük (dk)": round(res["worker_load_per_product"][w], 2),
                "Vardiya Yükü (dk)": round(res["worker_load_per_shift"][w], 2),
                "Doluluk U (%)": round(u_value, 2),
                "U_MAX Durumu": "Uygun" if u_value <= U_MAX * 100 else "Aşıyor"
            })

    return pd.DataFrame(rows)


def create_distance_table(res):
    d = {
        j: {k: 2 * abs(j - k) for k in J}
        for j in J
    }

    rows = []

    for w in W:
        stations = res["stations_of_worker"][w]

        if len(stations) >= 2:
            for a in range(len(stations)):
                for b in range(a + 1, len(stations)):
                    j = stations[a]
                    k = stations[b]

                    rows.append({
                        "Operatör": w,
                        "İstasyon Çifti": f"{j}-{k}",
                        "Mesafe": d[j][k],
                        "Limit": L,
                        "Durum": "Uygun" if d[j][k] <= L else "İhlal"
                    })

    return pd.DataFrame(rows)

# =========================================================
# ARAYÜZ
# =========================================================
st.title("🏭 Montaj Hattı Dengeleme & Operatör Atama Sistemi")
st.write("Google OR-Tools CP-SAT Solver tabanlı optimizasyon arayüzü.")

if "results" not in st.session_state:
    st.session_state.results = None

if st.button("🚀 Tüm Senaryoları Hesapla ve Analiz Et", type="primary"):
    results = {}

    progress = st.progress(0)
    info = st.empty()

    for eps in range(1, 37):
        info.write(f"{eps} operatörlü senaryo çözülüyor...")
        results[eps] = solve_model(
            exact_workers=eps,
            time_limit=time_limit
        )
        progress.progress(eps / 36)

    st.session_state.results = results
    info.write("✅ Tüm senaryolar tamamlandı.")

if st.session_state.results is not None:

    results = st.session_state.results
    summary_df = create_summary_table(results)

    feasible_eps = [
        eps for eps, res in results.items()
        if res is not None
    ]

    if len(feasible_eps) == 0:
        st.error("Hiçbir epsilon değeri için çözüm bulunamadı.")
        st.dataframe(summary_df, use_container_width=True)
        st.stop()

    ideal_C = min(results[e]["C"] for e in feasible_eps)
    ideal_Z = min(results[e]["used_workers"] for e in feasible_eps)

    nadir_C = max(results[e]["C"] for e in feasible_eps)
    nadir_Z = max(results[e]["used_workers"] for e in feasible_eps)

    st.divider()
    st.subheader("📊 Senaryo Özeti")

    c1, c2 = st.columns(2)
    c1.success(f"İdeal Nokta = ({ideal_C:.2f}, {ideal_Z:.2f})")
    c2.info(f"Nadir Nokta = ({nadir_C:.2f}, {nadir_Z:.2f})")

    st.dataframe(summary_df, use_container_width=True)

    chart_df = summary_df[summary_df["F1 (C)"] != "Infeasible"].copy()
    chart_df["F1 (C)"] = chart_df["F1 (C)"].astype(float)
    chart_df["Ulaşılabilir Üretim"] = chart_df["Ulaşılabilir Üretim"].astype(float)

    st.subheader("📈 Çevrim Süresi Grafiği")
    st.line_chart(chart_df, x="Epsilon", y="F1 (C)")

    st.subheader("📈 Ulaşılabilir Üretim Grafiği")
    st.bar_chart(chart_df, x="Epsilon", y="Ulaşılabilir Üretim")

    st.divider()
    st.subheader(f"📌 Detaylı Senaryo Raporu | Operatör Sayısı = {epsilon_choice}")

    if epsilon_choice not in results or results[epsilon_choice] is None:
        st.error(f"{epsilon_choice} operatör için uygun çözüm bulunamadı.")
    else:
        res = results[epsilon_choice]

        m1, m2, m3, m4, m5 = st.columns(5)

        m1.metric("Çevrim Süresi", f"{res['C']:.2f} dk/ürün")
        m2.metric("Kullanılan Operatör", res["used_workers"])
        m3.metric("Maks. İzin Verilen Doluluk", f"%{U_MAX * 100:.2f}")
        m4.metric("Ulaşılabilir Üretim", f"{res['reachable_output']:.2f}")
        m5.metric("Hedef", "Evet" if res["meets_target"] else "Hayır")

        if res["meets_target"]:
            st.success(f"Hedef üretim ({D} adet/vardiya) sağlanıyor.")
        else:
            st.warning(f"Hedef üretim ({D} adet/vardiya) sağlanmıyor.")

        station_df = create_station_table(res)
        worker_df = create_worker_table(res)
        distance_df = create_distance_table(res)

        tab1, tab2, tab3 = st.tabs([
            "Operasyon → İstasyon",
            "Operatör → İstasyon",
            "Mesafe Kontrolü"
        ])

        with tab1:
            st.dataframe(station_df, use_container_width=True)
            st.bar_chart(station_df, x="İstasyon", y="Yük (dk)")

        with tab2:
            st.dataframe(worker_df, use_container_width=True)
            st.bar_chart(worker_df, x="Operatör", y="Doluluk U (%)")

        with tab3:
            if len(distance_df) > 0:
                st.dataframe(distance_df, use_container_width=True)
            else:
                st.info("Birden fazla istasyona atanmış operatör yok.")

else:
    st.info("Başlamak için butona bas.")
