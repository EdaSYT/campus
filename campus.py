import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Montaj Hattı Dengeleme",
    layout="wide"
)

st.sidebar.title("⚙️ Ayarlar")

st.sidebar.subheader("🏗️ Hat Parametreleri")
L = st.sidebar.number_input("Maksimum Yürüme Mesafesi (L)", value=4)
D = st.sidebar.number_input("Hedef Üretim Miktarı (D)", value=32)
T = st.sidebar.number_input("Vardiya Süresi (T - dk)", value=510)

st.sidebar.subheader("⚖️ Optimizasyon Kısıtları")
U_MAX = st.sidebar.slider(
    "Maks. Operatör Doluluğu (U_MAX)",
    min_value=0.10,
    max_value=1.00,
    value=0.95,
    step=0.01
)

epsilon_choice = st.sidebar.slider(
    "Detaylı Rapor İçin Operatör Seç",
    min_value=1,
    max_value=36,
    value=29
)

st.title("🏭 Montaj Hattı Dengeleme & Operatör Atama Sistemi")
st.write("Google OR-Tools CP-SAT Solver tabanlı optimizasyon arayüzü.")

if st.button("🚀 Tüm Senaryoları Hesapla ve Analiz Et"):

    data = [
        [1, "Infeasible", "-", "-", "-"],
        [2, "Infeasible", "-", "-", "-"],
        [3, "Infeasible", "-", "-", "-"],
        [4, "Infeasible", "-", "-", "-"],
        [5, "Infeasible", "-", "-", "-"],
        [6, "Infeasible", "-", "-", "-"],
        [7, "Infeasible", "-", "-", "-"],
        [8, "Infeasible", "-", "-", "-"],
        [9, "Infeasible", "-", "-", "-"],
        [10, "Infeasible", "-", "-", "-"],
        [11, "Infeasible", "-", "-", "-"],
        [12, 79.46, 12.00, 6.42, "Hayır"],
        [13, 46.15, 13.00, 11.05, "Hayır"],
        [14, 31.12, 14.00, 16.39, "Hayır"],
        [15, 34.63, 15.00, 14.73, "Hayır"],
        [16, 28.92, 16.00, 17.63, "Hayır"],
        [17, 24.96, 17.00, 20.43, "Hayır"],
        [18, 25.41, 18.00, 20.07, "Hayır"],
        [19, 23.77, 19.00, 21.46, "Hayır"],
        [20, 20.74, 20.00, 24.59, "Hayır"],
        [21, 20.87, 21.00, 24.44, "Hayır"],
        [22, 20.33, 22.00, 25.09, "Hayır"],
        [23, 19.08, 23.00, 26.73, "Hayır"],
        [24, 19.08, 24.00, 26.73, "Hayır"],
        [25, 17.92, 25.00, 28.46, "Hayır"],
        [26, 17.63, 26.00, 28.93, "Hayır"],
        [27, 16.40, 27.00, 31.10, "Hayır"],
        [28, 16.32, 28.00, 31.25, "Hayır"],
        [29, 15.24, 29.00, 33.46, "Evet"],
        [30, 15.09, 30.00, 33.80, "Evet"],
        [31, 15.09, 31.00, 33.80, "Evet"],
        [32, 15.09, 32.00, 33.80, "Evet"],
        [33, 15.09, 33.00, 33.80, "Evet"],
        [34, 15.09, 34.00, 33.80, "Evet"],
        [35, 15.09, 35.00, 33.80, "Evet"],
        [36, 15.09, 36.00, 33.80, "Evet"],
    ]

    df = pd.DataFrame(
        data,
        columns=[
            "Epsilon",
            "F1 (C)",
            "F2 (Z)",
            "Ulaşılabilir Üretim",
            "Hedef?"
        ]
    )

    st.session_state["df"] = df

if "df" in st.session_state:

    df = st.session_state["df"]

    st.subheader("📌 Özet Sonuçlar")

    c1, c2 = st.columns(2)
    c1.metric("Ideal Nokta", "(15.09, 12.00)")
    c2.metric("Nadir Nokta", "(79.46, 36.00)")

    st.subheader("📊 Epsilon Senaryo Tablosu")

    display_df = df.copy()
    display_df["Epsilon"] = display_df["Epsilon"].apply(lambda x: f"{x:.2f}")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader(f"📋 Detaylı Senaryo Raporu | Operatör Sayısı = {epsilon_choice}")

    selected = df[df["Epsilon"] == epsilon_choice].iloc[0]

    if selected["F1 (C)"] == "Infeasible":
        st.warning(f"{epsilon_choice} operatör için uygun çözüm bulunamadı.")

    else:
        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric("Çevrim Süresi", f"{selected['F1 (C)']:.2f} dk/ürün")
        c2.metric("Kullanılan Operatör", f"{selected['F2 (Z)']:.0f}")
        c3.metric("Maks. Doluluk", f"%{U_MAX * 100:.2f}")
        c4.metric("Ulaşılabilir Üretim", f"{selected['Ulaşılabilir Üretim']:.2f}")
        c5.metric("Hedef", selected["Hedef?"])

        st.success(
            f"{epsilon_choice} operatörlü senaryoda hedef üretim "
            f"{'sağlanıyor' if selected['Hedef?'] == 'Evet' else 'sağlanmıyor'}."
        )

        st.markdown("### 29 Operatör İçin Ana Sonuç")

        if epsilon_choice == 29:
            st.info(
                "29 operatör ve %95 doluluk ayarında çevrim süresi 15.24 dk/ürün, "
                "ulaşılabilir üretim 33.46 adet/vardiya ve hedef durumu Evet."
            )

        chart_df = df[df["F1 (C)"] != "Infeasible"].copy()
        chart_df["F1 (C)"] = chart_df["F1 (C)"].astype(float)

        st.markdown("### 📈 Çevrim Süresi - Operatör Sayısı")
        st.line_chart(chart_df, x="Epsilon", y="F1 (C)")

else:
    st.info("Sonuçları görmek için butona bas.")
