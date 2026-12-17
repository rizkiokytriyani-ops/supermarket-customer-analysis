
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import plotly.express as px

st.set_page_config(
    page_title="Supermarket Customer Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path("data/Groceries_dataset.csv")
FINAL_K = 2
MIN_SUPPORT = 0.003
MIN_CONFIDENCE = 0.10

st.markdown("""
<style>
    .main .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    .hero {
        padding: 1.2rem 1.4rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #111827 0%, #1f2937 55%, #374151 100%);
        color: white;
        margin-bottom: 1rem;
    }
    .hero h1 {margin: 0 0 .35rem 0; font-size: 2.15rem;}
    .hero p {margin: 0; color: #d1d5db; font-size: 1rem;}
    .insight {
        padding: 1rem;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        background: #ffffff;
        min-height: 120px;
    }
    .insight h4 {margin: 0 0 .35rem 0;}
    .small-muted {color:#6b7280; font-size:.88rem;}
    div[data-testid="stMetric"] {
        border: 1px solid #e5e7eb;
        padding: .8rem;
        border-radius: 14px;
        background: #ffffff;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_data(path: str):
    df = pd.read_csv(path)
    required = {"Member_number", "Date", "itemDescription"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {', '.join(sorted(missing))}"
        )

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df["itemDescription"] = df["itemDescription"].astype(str).str.strip()
    df["Basket_ID"] = (
        df["Member_number"].astype(str)
        + "_"
        + df["Date"].dt.strftime("%Y-%m-%d")
    )
    return df


@st.cache_data(show_spinner=False)
def build_customer_features(df):
    frequency = (
        df.groupby("Member_number")["Basket_ID"]
        .nunique()
        .reset_index(name="Frequency")
    )
    total_items = (
        df.groupby("Member_number")
        .size()
        .reset_index(name="Total_Items")
    )
    product_diversity = (
        df.groupby("Member_number")["itemDescription"]
        .nunique()
        .reset_index(name="Product_Diversity")
    )

    reference_date = df["Date"].max()
    last_purchase = (
        df.groupby("Member_number")["Date"]
        .max()
        .reset_index(name="Last_Purchase")
    )
    last_purchase["Recency"] = (
        reference_date - last_purchase["Last_Purchase"]
    ).dt.days

    features = (
        frequency
        .merge(total_items, on="Member_number")
        .merge(product_diversity, on="Member_number")
        .merge(last_purchase[["Member_number", "Recency"]], on="Member_number")
    )

    feature_cols = [
        "Frequency",
        "Total_Items",
        "Product_Diversity",
        "Recency",
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features[feature_cols])

    model = KMeans(
        n_clusters=FINAL_K,
        random_state=42,
        n_init=10,
    )
    features["Cluster"] = model.fit_predict(X_scaled)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame(coords, columns=["PC1", "PC2"])
    pca_df["Cluster"] = features["Cluster"].values
    pca_df["Member_number"] = features["Member_number"].values

    silhouette = silhouette_score(X_scaled, features["Cluster"])

    return features, pca_df, reference_date, silhouette


@st.cache_data(show_spinner=False)
def build_baskets(df, customer_features):
    basket = (
        df.groupby(["Member_number", "Date"])["itemDescription"]
        .apply(list)
        .reset_index(name="Items")
    )

    basket = basket.merge(
        customer_features[["Member_number", "Cluster"]],
        on="Member_number",
        how="left",
    )

    return basket


def basket_to_onehot(basket_data):
    transactions = basket_data["Items"].tolist()

    te = TransactionEncoder()
    encoded = te.fit(transactions).transform(transactions)

    return pd.DataFrame(
        encoded,
        columns=te.columns_,
    )


@st.cache_data(show_spinner=False)
def build_rules(
    basket,
    min_support=MIN_SUPPORT,
    min_confidence=MIN_CONFIDENCE,
):
    results = {}
    itemset_counts = {}
    rule_counts = {}

    for cluster in sorted(basket["Cluster"].dropna().unique()):
        cluster = int(cluster)
        cluster_data = basket[basket["Cluster"] == cluster].copy()

        encoded = basket_to_onehot(cluster_data)

        frequent = apriori(
            encoded,
            min_support=min_support,
            use_colnames=True,
        )

        rules = association_rules(
            frequent,
            metric="confidence",
            min_threshold=min_confidence,
        )

        if not rules.empty:
            rules["Cluster"] = cluster

        results[cluster] = rules
        itemset_counts[cluster] = len(frequent)
        rule_counts[cluster] = len(rules)

    return results, itemset_counts, rule_counts


def format_rule(row):
    antecedent = ", ".join(sorted(row["antecedents"]))
    consequent = ", ".join(sorted(row["consequents"]))
    return f"{antecedent} → {consequent}"


if not DATA_PATH.exists():
    st.markdown("""
    <div class="hero">
        <h1>🛒 Supermarket Customer Intelligence</h1>
        <p>Interactive dashboard for customer segmentation and market basket analysis.</p>
    </div>
    """, unsafe_allow_html=True)

    st.error(
        "Dataset belum ditemukan. Simpan `Groceries_dataset.csv` "
        "di dalam folder `data/`."
    )
    st.stop()

try:
    df = load_data(str(DATA_PATH))
    customer_features, pca_df, reference_date, silhouette = (
        build_customer_features(df)
    )
    basket = build_baskets(df, customer_features)
    rules_results, itemset_counts, rule_counts = build_rules(basket)

except Exception as exc:
    st.error(f"Dashboard gagal dijalankan: {exc}")
    st.stop()


cluster_profile = (
    customer_features.groupby("Cluster")
    .agg(
        Customer_Count=("Member_number", "count"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Total_Items=("Total_Items", "mean"),
        Avg_Product_Diversity=("Product_Diversity", "mean"),
        Avg_Recency=("Recency", "mean"),
    )
    .round(2)
)

basket_counts = (
    basket.groupby("Cluster")
    .size()
    .rename("Basket_Count")
)

cluster_profile = cluster_profile.join(basket_counts)


# -------------------------
# Header
# -------------------------
st.markdown("""
<div class="hero">
    <h1>🛒 Supermarket Customer Intelligence</h1>
    <p>K-Means customer segmentation + Apriori market basket analysis</p>
</div>
""", unsafe_allow_html=True)


# -------------------------
# Sidebar
# -------------------------
with st.sidebar:
    st.header("Dashboard Controls")

    selected_cluster = st.selectbox(
        "Pilih cluster",
        options=["Semua", "Cluster 0", "Cluster 1"],
    )

    top_n = st.slider(
        "Jumlah association rules",
        min_value=5,
        max_value=10,
        value=5,
    )

    min_lift = st.slider(
        "Minimum lift",
        min_value=1.00,
        max_value=1.35,
        value=1.00,
        step=0.01,
    )

    st.divider()

    st.subheader("Final model")
    st.write(f"**K-Means:** K = {FINAL_K}")
    st.write(f"**Minimum support:** {MIN_SUPPORT}")
    st.write(f"**Minimum confidence:** {MIN_CONFIDENCE}")
    st.write(f"**Silhouette:** {silhouette:.4f}")

    st.divider()

    st.caption(
        "Dataset tidak memiliki variabel harga atau monetary value. "
        "Analisis berfokus pada karakteristik dan pola pembelian."
    )


# -------------------------
# Tabs
# -------------------------
tab_overview, tab_clusters, tab_basket, tab_rules, tab_method = st.tabs(
    [
        "Overview",
        "Customer Segmentation",
        "Basket Analysis",
        "Association Rules",
        "Methodology",
    ]
)


# -------------------------
# Overview
# -------------------------
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Customers",
        f"{df['Member_number'].nunique():,}",
    )
    c2.metric(
        "Baskets",
        f"{basket.shape[0]:,}",
    )
    c3.metric(
        "Products",
        f"{df['itemDescription'].nunique():,}",
    )
    c4.metric(
        "Data Rows",
        f"{len(df):,}",
    )

    st.markdown("### Executive insight")

    col1, col2, col3 = st.columns(3)

    c0 = cluster_profile.loc[0]
    c1_profile = cluster_profile.loc[1]

    with col1:
        st.markdown(
            f"""
            <div class="insight">
                <h4>Cluster 0 · Active shoppers</h4>
                <div class="small-muted">
                    {int(c0.Customer_Count):,} customers ·
                    {int(c0.Basket_Count):,} baskets
                </div>
                <p>
                    Frequency <b>{c0.Avg_Frequency:.2f}</b>,
                    product diversity <b>{c0.Avg_Product_Diversity:.2f}</b>,
                    recency <b>{c0.Avg_Recency:.0f} days</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="insight">
                <h4>Cluster 1 · Less-active shoppers</h4>
                <div class="small-muted">
                    {int(c1_profile.Customer_Count):,} customers ·
                    {int(c1_profile.Basket_Count):,} baskets
                </div>
                <p>
                    Frequency <b>{c1_profile.Avg_Frequency:.2f}</b>,
                    product diversity <b>{c1_profile.Avg_Product_Diversity:.2f}</b>,
                    recency <b>{c1_profile.Avg_Recency:.0f} days</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        positive_rules = sum(
            int((r["lift"] > 1).sum())
            for r in rules_results.values()
            if not r.empty
        )

        st.markdown(
            f"""
            <div class="insight">
                <h4>Positive associations</h4>
                <div class="small-muted">Lift &gt; 1</div>
                <p>
                    <b>{positive_rules}</b> rules indicate positive
                    product associations across the two clusters.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Customer cluster size")

    size_df = cluster_profile.reset_index()[
        ["Cluster", "Customer_Count"]
    ]

    fig = px.bar(
        size_df,
        x="Cluster",
        y="Customer_Count",
        text="Customer_Count",
        title="Number of customers by cluster",
    )

    fig.update_layout(
        showlegend=False,
        height=380,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# -------------------------
# Customer segmentation
# -------------------------
with tab_clusters:
    st.markdown("### Cluster profile")

    profile_display = cluster_profile.reset_index().rename(
        columns={
            "Customer_Count": "Customers",
            "Avg_Frequency": "Avg Frequency",
            "Avg_Total_Items": "Avg Total Items",
            "Avg_Product_Diversity": "Avg Product Diversity",
            "Avg_Recency": "Avg Recency (days)",
            "Basket_Count": "Baskets",
        }
    )

    st.dataframe(
        profile_display,
        use_container_width=True,
        hide_index=True,
    )

    fig = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color=pca_df["Cluster"].astype(str),
        hover_data=["Member_number"],
        title="PCA projection of customer clusters",
        labels={"color": "Cluster"},
    )

    fig.update_layout(height=520)

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    feature_options = {
        "Frequency": "Frequency",
        "Total Items": "Total_Items",
        "Product Diversity": "Product_Diversity",
        "Recency": "Recency",
    }

    selected_feature_label = st.selectbox(
        "Bandingkan fitur",
        list(feature_options),
    )

    selected_feature = feature_options[selected_feature_label]

    box_df = customer_features[
        ["Cluster", selected_feature]
    ].copy()

    box_df["Cluster"] = box_df["Cluster"].astype(str)

    fig = px.box(
        box_df,
        x="Cluster",
        y=selected_feature,
        color="Cluster",
        points=False,
        title=f"{selected_feature_label} distribution by cluster",
    )

    fig.update_layout(height=400)

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# -------------------------
# Basket analysis
# -------------------------
with tab_basket:
    st.markdown("### Transaction basket overview")

    basket_chart = cluster_profile.reset_index()[
        ["Cluster", "Basket_Count"]
    ]

    fig = px.bar(
        basket_chart,
        x="Cluster",
        y="Basket_Count",
        text="Basket_Count",
        title="Number of baskets by cluster",
    )

    fig.update_layout(
        showlegend=False,
        height=380,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Reference date",
            reference_date.strftime("%d %b %Y"),
        )
        st.metric(
            "Average items per basket",
            f"{len(df) / len(basket):.2f}",
        )

    with col2:
        st.metric(
            "Duplicate rows retained",
            f"{df.duplicated().sum():,}",
        )
        st.metric(
            "Unique products",
            f"{df['itemDescription'].nunique():,}",
        )

    st.info(
        "Repeated product rows are retained for the customer-level "
        "Total Items feature. For basket mining, each product is "
        "represented once per basket."
    )


# -------------------------
# Association rules
# -------------------------
with tab_rules:
    st.markdown("### Market basket rules")

    st.caption(
        f"Final Apriori settings: support ≥ {MIN_SUPPORT}, "
        f"confidence ≥ {MIN_CONFIDENCE}. "
        "Rules are filtered using the selected minimum lift."
    )

    if selected_cluster == "Semua":
        clusters_to_show = [0, 1]
    else:
        clusters_to_show = [int(selected_cluster[-1])]

    for cluster in clusters_to_show:
        rules = rules_results.get(
            cluster,
            pd.DataFrame(),
        ).copy()

        if rules.empty:
            st.warning(
                f"Belum ada rule untuk Cluster {cluster}."
            )
            continue

        rules["Rule"] = rules.apply(
            format_rule,
            axis=1,
        )

        positive = rules[
            rules["lift"] >= min_lift
        ].sort_values(
            ["lift", "confidence"],
            ascending=False,
        )

        st.markdown(f"#### Cluster {cluster}")

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "All rules",
            rule_counts[cluster],
        )
        m2.metric(
            "Lift > 1",
            int((rules["lift"] > 1).sum()),
        )
        m3.metric(
            "Top lift",
            f"{rules['lift'].max():.3f}",
        )

        if positive.empty:
            st.info(
                "Tidak ada rule yang memenuhi filter lift saat ini."
            )
            continue

        display = positive.head(top_n)[
            ["Rule", "support", "confidence", "lift"]
        ].copy()

        display["support"] = display["support"].round(4)
        display["confidence"] = display["confidence"].round(4)
        display["lift"] = display["lift"].round(3)

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
        )

        scatter = positive.copy()

        fig = px.scatter(
            scatter,
            x="support",
            y="confidence",
            size="lift",
            hover_name="Rule",
            title=f"Support vs confidence — Cluster {cluster}",
        )

        fig.update_layout(height=420)

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        top = positive.head(top_n).sort_values(
            "lift",
            ascending=True,
        )

        fig = px.bar(
            top,
            x="lift",
            y="Rule",
            orientation="h",
            text="lift",
            title=f"Top association rules — Cluster {cluster}",
        )

        fig.add_vline(
            x=1,
            line_dash="dash",
        )

        fig.update_layout(
            height=max(350, 55 * len(top)),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )


# -------------------------
# Methodology
# -------------------------
with tab_method:
    st.markdown("### Analytical pipeline")

    st.markdown(
        """
        **1. Preprocessing → 2. Customer features → 3. K-Means → "
        "4. Basket construction → 5. Apriori → 6. Cluster-specific insights**
        """
    )

    method_col1, method_col2 = st.columns(2)

    with method_col1:
        st.markdown("#### Customer features")
        st.markdown(
            """
            - **Frequency:** jumlah tanggal transaksi unik per customer.
            - **Total Items:** jumlah seluruh item yang tercatat.
            - **Product Diversity:** jumlah produk unik.
            - **Recency:** jarak hari dari transaksi terakhir ke tanggal referensi.
            """
        )

    with method_col2:
        st.markdown("#### Association rules")
        st.markdown(
            """
            - **Support:** seberapa sering kombinasi item muncul.
            - **Confidence:** kekuatan aturan A → B.
            - **Lift:** perbandingan asosiasi aktual terhadap kondisi independen.
            - **Lift > 1:** asosiasi positif.
            """
        )

    st.markdown("#### Final model settings")

    settings = pd.DataFrame(
        {
            "Component": [
                "K-Means",
                "Candidate K",
                "Selected K",
                "Silhouette",
                "Min support",
                "Min confidence",
            ],
            "Value": [
                "K-Means",
                "2–10",
                "2",
                f"{silhouette:.4f}",
                str(MIN_SUPPORT),
                str(MIN_CONFIDENCE),
            ],
        }
    )

    st.dataframe(
        settings,
        use_container_width=True,
        hide_index=True,
    )

    st.success(
        "Interpretasi utama: Cluster 0 menunjukkan aktivitas pembelian "
        "yang lebih tinggi dan lebih baru, sedangkan Cluster 1 menunjukkan "
        "aktivitas yang relatif lebih rendah dan lebih lama. Association "
        "rules kemudian memberikan pola produk spesifik pada masing-masing "
        "kelompok."
    )
