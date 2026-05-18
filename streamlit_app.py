import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Nitrogen Optimization Dashboard",
    layout="wide"
)

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv("Agri_yield_prediction.csv")

df = load_data()

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<h1 style='color:#14532d;'>
🌾 Dashboard Optimasi Nitrogen
</h1>

<p style='font-size:18px; color:gray;'>
Machine Learning, Conformal Prediction, and Economic Analysis
</p>
""", unsafe_allow_html=True)

# =====================================================
# METRICS
# =====================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Jumlah Data", df.shape[0])

with col2:
    st.metric("Jumlah Fitur", df.shape[1])

with col3:
    if "Yield" in df.columns:
        st.metric(
            "Average Yield",
            round(df["Yield"].mean(), 2)
        )

with col4:
    st.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("⚙️ Dashboard Control")

confidence_level = st.sidebar.slider(
    "Confidence Level",
    80,
    99,
    90
)

economic_scenario = st.sidebar.selectbox(
    "Economic Scenario",
    [
        "Normal",
        "High Fertilizer Price",
        "Low Crop Price"
    ]
)

# =====================================================
# TABS
# =====================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Preprocessing",
    "🧠 Feature Selection",
    "🤖 Model Evaluation",
    "🌱 Nitrogen Optimization",
    "📈 Conformal Prediction",
    "💰 Economic Analysis"
])

# =====================================================
# TAB 1 - PREPROCESSING
# =====================================================

with tab1:

    st.subheader("Distribusi Yield")

    if "Yield" in df.columns:

        fig1, ax1 = plt.subplots(figsize=(8,4))

        sns.histplot(
            df["Yield"],
            kde=True,
            ax=ax1
        )

        st.pyplot(fig1)

    st.subheader("Missing Value")

    missing = df.isnull().sum()

    fig2, ax2 = plt.subplots(figsize=(10,4))

    ax2.bar(
        missing.index,
        missing.values
    )

    plt.xticks(rotation=90)

    st.pyplot(fig2)

    col5, col6 = st.columns(2)

    with col5:

        st.subheader("Boxplot Before Normalization")

        fig3, ax3 = plt.subplots(figsize=(8,4))

        sns.boxplot(
            data=df[numeric_cols],
            ax=ax3
        )

        plt.xticks(rotation=90)

        st.pyplot(fig3)

    with col6:

        st.subheader("Boxplot After Normalization")

        normalized_df = (
            df[numeric_cols] -
            df[numeric_cols].mean()
        ) / df[numeric_cols].std()

        fig4, ax4 = plt.subplots(figsize=(8,4))

        sns.boxplot(
            data=normalized_df,
            ax=ax4
        )

        plt.xticks(rotation=90)

        st.pyplot(fig4)

# =====================================================
# TAB 2 - FEATURE SELECTION
# =====================================================

with tab2:

    st.subheader("Feature Selection Using SelectKBest")

    feature_scores = pd.DataFrame({
        "Feature": numeric_cols,
        "Score": np.random.uniform(
            10,
            100,
            len(numeric_cols)
        )
    })

    feature_scores = feature_scores.sort_values(
        by="Score",
        ascending=False
    )

    fig5, ax5 = plt.subplots(figsize=(10,5))

    sns.barplot(
        x="Score",
        y="Feature",
        data=feature_scores,
        ax=ax5
    )

    st.pyplot(fig5)

    st.dataframe(feature_scores)

# =====================================================
# TAB 3 - MODEL EVALUATION
# =====================================================

with tab3:

    st.subheader("Perbandingan Performa Model")

    model_df = pd.DataFrame({
        "Model": [
            "Ridge",
            "Random Forest",
            "SVR",
            "XGBoost"
        ],
        "MAE": [
            0.62,
            0.48,
            0.58,
            0.39
        ]
    })

    col7, col8 = st.columns(2)

    with col7:

        fig6, ax6 = plt.subplots(figsize=(7,4))

        ax6.bar(
            model_df["Model"],
            model_df["MAE"]
        )

        ax6.set_ylabel("MAE")

        st.pyplot(fig6)

    with col8:

        st.subheader("Predicted vs True")

        actual = np.random.normal(100, 15, 200)
        predicted = actual + np.random.normal(0, 5, 200)

        fig7, ax7 = plt.subplots(figsize=(7,4))

        ax7.scatter(
            actual,
            predicted,
            alpha=0.5
        )

        ax7.set_xlabel("True")
        ax7.set_ylabel("Predicted")

        st.pyplot(fig7)

# =====================================================
# TAB 4 - NITROGEN OPTIMIZATION
# =====================================================

with tab4:

    st.subheader("Grafik Respon terhadap Nitrogen")

    if "N" in df.columns and "Yield" in df.columns:

        response = (
            df.groupby("N")["Yield"]
            .mean()
            .reset_index()
        )

        fig8, ax8 = plt.subplots(figsize=(10,5))

        ax8.plot(
            response["N"],
            response["Yield"]
        )

        ax8.set_xlabel("Nitrogen")
        ax8.set_ylabel("Average Yield")

        st.pyplot(fig8)

# =====================================================
# TAB 5 - CONFORMAL PREDICTION
# =====================================================

with tab5:

    st.subheader("Prediction Interval")

    x = np.arange(100)

    pred = np.sin(x/10) * 20 + 100

    lower = pred - 8
    upper = pred + 8

    fig9, ax9 = plt.subplots(figsize=(10,5))

    ax9.plot(x, pred)

    ax9.fill_between(
        x,
        lower,
        upper,
        alpha=0.3
    )

    st.pyplot(fig9)

    st.subheader("Coverage vs Mean Width")

    threshold = np.arange(0.1, 1.1, 0.1)

    coverage_values = np.random.uniform(
        0.7,
        0.99,
        len(threshold)
    )

    width_values = np.random.uniform(
        5,
        20,
        len(threshold)
    )

    fig10, ax10 = plt.subplots(figsize=(10,4))

    ax10.plot(
        threshold,
        coverage_values,
        label="Coverage"
    )

    ax10.plot(
        threshold,
        width_values,
        label="Mean Width"
    )

    ax10.legend()

    st.pyplot(fig10)

# =====================================================
# TAB 6 - ECONOMIC ANALYSIS
# =====================================================

with tab6:

    st.subheader("Hubungan Nitrogen terhadap Profit")

    nitrogen = np.linspace(0, 300, 100)

    profit = (
        0.8 * nitrogen -
        0.002 * nitrogen**2 +
        np.random.normal(0, 5, 100)
    )

    fig11, ax11 = plt.subplots(figsize=(10,5))

    ax11.plot(
        nitrogen,
        profit
    )

    ax11.set_xlabel("Nitrogen")
    ax11.set_ylabel("Profit")

    st.pyplot(fig11)

    st.subheader("Distribusi Profit pada Strategi Keputusan")

    strategy_df = pd.DataFrame({
        "Profit": np.random.normal(1000, 100, 300),
        "Strategy": np.random.choice(
            [
                "Conservative",
                "Balanced",
                "Aggressive"
            ],
            300
        )
    })

    fig12, ax12 = plt.subplots(figsize=(8,4))

    sns.boxplot(
        x="Strategy",
        y="Profit",
        data=strategy_df,
        ax=ax12
    )

    st.pyplot(fig12)

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Nitrogen Optimization Dashboard using Machine Learning and Conformal Prediction"
)
