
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
import plotly.graph_objects as go

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Supermarket Customer Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .stApp {
        background: #f6f8fb;
    }

    [data-testid="stSidebar"] {
        background: #101827;
    }

    [data-testid="stSidebar"] * {
        color: #f8fafc;
    }

    [data-testid="stSidebar"] .stCaption {
        color: #aab4c3 !important;
    }

    .hero {
        padding: 2rem 2.2rem;
        border-radius: 24px;
        background:
            radial-gradient(circle at 90% 10%, rgba(96,165,250,.35), transparent 30%),
            radial-gradient(circle at 10% 90%, rgba(167,139,250,.25), transparent 28%),
            linear-gradient(135deg, #0b1220 0%, #172033 55%, #253653 100%);
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 14px 35px rgba(15,23,42,.16);
    }

    .hero h1 {
        margin: 0;
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: -0.03em;
    }

    .hero p {
        margin: .45rem 0 0 0;
        color: #cbd5e1;
        font-size: 1.02rem;
    }

    .eyebrow {
        color: #93c5fd;
        text-transform: uppercase;
        letter-spacing: .13em;
        font-size: .74rem;
        font-weight: 800;
        margin-bottom: .35rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 800;
        color: #111827;
        margin-top: .8rem;
        margin-bottom: .7rem;
    }

    .insight-card {
        padding: 1.1rem 1.2rem;
        border: 1px solid #e5e7eb;
        border-radius: 18px;
        background: rgba(255,255,255,.95);
        min-height: 150px;
        box-shadow: 0 6px 20px rgba(15,23,42,.05);
    }

    .insight-card h4 {
        margin: 0 0 .35rem 0;
        color: #111827;
    }

    .insight-card p {
        color: #4b5563;
        line-height: 1.55;
        margin-bottom: 0;
    }

    .insight-card .number {
        font-size: 1.7rem;
        font-weight: 800;
        color: #111827;
    }

    .metric-note {
        color: #64748b;
        font-size: .82rem;
        margin-top: .25rem;
    }

    .pill {
        display: inline-block;
        padding: .28rem .65rem;
        border-radius: 999px;
        background: #eef2ff;
        color: #3730a3;
        font-size: .78rem;
        font-weight: 700;
        margin-right: .35rem;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: .9rem;
        box-shadow: 0 5px 18px rgba(15,23,42,.04);
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: .4rem;
    }

    .stTabs [data-baseweb="tab"] {
        padding: .55rem 1rem;
        border-radius: 10px;
    }

    .small-muted {
        color: #64748b;
        font-size: .88rem;
    }

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: .78rem;
        padding: 2rem 0 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

DATA_PATH = Path("data/Groceries_dataset.csv")
FINAL_K = 2
MIN_SUPPORT = 0.003
MIN_CONFIDENCE = 0.10


# ============================================================
# DATA + MODEL
# ============================================================
@st.cache_data(show_spinner=False)
def load_data(path: str):
    df = pd.read_csv(path)

    required = {"Member_number", "Date", "itemDescription"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {', '.join(sorted(missing))}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce"
    )
    df["itemDescription"] = (
        df["itemDescription"]
        .astype(str)
        .str.strip()
    )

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
        .merge(
            last_purchase[["Member_number", "Recency"]],
            on="Member_number"
        )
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

    pca_df = pd.DataFrame(
        coords,
        columns=["PC1", "PC2"]
    )

    pca_df["Cluster"] = features["Cluster"].values
    pca_df["Member_number"] = features["Member_number"].values

    silhouette = silhouette_score(
        X_scaled,
        features["Cluster"]
    )

    return (
        features,
        pca_df,
        reference_date,
        silhouette,
        scaler,
    )


@st.cache_data(show_spinner=False)
def build_baskets(df, customer_features):
    basket = (
        df.groupby(
            ["Member_number", "Date"]
        )["itemDescription"]
        .apply(list)
        .reset_index(name="Items")
    )

    basket = basket.merge(
        customer_features[
            ["Member_number", "Cluster"]
        ],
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

    for cluster in sorted(
        basket["Cluster"].dropna().unique()
    ):
        cluster = int(cluster)

        cluster_data = basket[
            basket["Cluster"] == cluster
        ].copy()

        encoded = basket_to_onehot(
            cluster_data
        )

        frequent = apriori(
            encoded,
            min_support=min_support,
            use_colnames=True,
        )

        if frequent.empty:
            rules = pd.DataFrame()
        else:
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

    return (
        results,
        itemset_counts,
        rule_counts,
    )



def cluster_interpretation(profile, cluster):
    """Generate a concise, data-driven interpretation for a cluster."""
    avg_freq = profile["Avg_Frequency"]
    avg_items = profile["Avg_Total_Items"]
    avg_div = profile["Avg_Product_Diversity"]
    avg_rec = profile["Avg_Recency"]

    if cluster == 0:
        title = "Cluster 0 — More Active & Recent"
        body = (
            f"Customers in this cluster make purchases more frequently "
            f"(average {avg_freq:.2f} baskets/customer), record more item "
            f"rows per customer ({avg_items:.2f}), and show broader product "
            f"variety ({avg_div:.2f} products/customer). Their average "
            f"recency is {avg_rec:.2f} days, indicating comparatively more "
            f"recent activity."
        )
    else:
        title = "Cluster 1 — Less Active & More Distant"
        body = (
            f"Customers in this cluster make purchases less frequently "
            f"(average {avg_freq:.2f} baskets/customer), record fewer item "
            f"rows per customer ({avg_items:.2f}), and show narrower product "
            f"variety ({avg_div:.2f} products/customer). Their average "
            f"recency is {avg_rec:.2f} days, indicating comparatively less "
            f"recent activity."
        )

    return title, body


def overall_interpretation(profile):
    """Create a comparison narrative from the two cluster profiles."""
    if len(profile) < 2:
        return (
            "Pilih 'Semua Cluster' untuk melihat perbandingan "
            "karakteristik antar-cluster."
        )

    c0 = profile.loc[0]
    c1 = profile.loc[1]

    more_active = 0 if (
        c0["Avg_Frequency"] > c1["Avg_Frequency"]
        and c0["Avg_Product_Diversity"] > c1["Avg_Product_Diversity"]
        and c0["Avg_Recency"] < c1["Avg_Recency"]
    ) else 1

    less_active = 1 - more_active

    return (
        f"Cluster {more_active} menunjukkan karakteristik customer yang "
        f"relatif lebih aktif: frequency dan product diversity lebih tinggi, "
        f"sementara recency lebih rendah. Sebaliknya, Cluster {less_active} "
        f"memiliki aktivitas transaksi yang relatif lebih rendah dan jarak "
        f"transaksi terakhir yang lebih panjang. Perbedaan ini menunjukkan "
        f"bahwa segmentasi berhasil membedakan customer berdasarkan pola "
        f"aktivitas dan keragaman pembelian, tanpa menggunakan variabel "
        f"monetary."
    )


def format_rule(row):
    antecedent = ", ".join(
        sorted(row["antecedents"])
    )
    consequent = ", ".join(
        sorted(row["consequents"])
    )
    return f"{antecedent} → {consequent}"


# ============================================================
# LOAD
# ============================================================
if not DATA_PATH.exists():
    st.markdown("""
    <div class="hero">
        <div class="eyebrow">Supermarket Analytics</div>
        <h1>🛒 Supermarket Customer Intelligence</h1>
        <p>Customer segmentation and market basket analysis.</p>
    </div>
    """, unsafe_allow_html=True)

    st.error(
        "Dataset belum ditemukan. Pastikan "
        "`data/Groceries_dataset.csv` tersedia di repository."
    )
    st.stop()

try:
    df = load_data(str(DATA_PATH))

    (
        customer_features,
        pca_df,
        reference_date,
        silhouette,
        scaler,
    ) = build_customer_features(df)

    basket = build_baskets(
        df,
        customer_features
    )

    (
        rules_results,
        itemset_counts,
        rule_counts,
    ) = build_rules(basket)

except Exception as exc:
    st.error(f"Dashboard gagal dijalankan: {exc}")
    st.stop()


# ============================================================
# PROFILES
# ============================================================
cluster_profile = (
    customer_features
    .groupby("Cluster")
    .agg(
        Customer_Count=("Member_number", "count"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Total_Items=("Total_Items", "mean"),
        Avg_Product_Diversity=(
            "Product_Diversity",
            "mean"
        ),
        Avg_Recency=("Recency", "mean"),
    )
    .round(2)
)

basket_counts = (
    basket
    .groupby("Cluster")
    .size()
    .rename("Basket_Count")
)

cluster_profile = cluster_profile.join(
    basket_counts
)


# ============================================================
# SIDEBAR — CONTROLS THAT ACTUALLY AFFECT THE DASHBOARD
# ============================================================
with st.sidebar:
    st.markdown("## 🎛️ Dashboard Controls")
    st.caption(
        "Gunakan filter ini untuk mengubah fokus analisis."
    )

    selected_cluster = st.radio(
        "Fokus customer",
        options=[
            "Semua Cluster",
            "Cluster 0",
            "Cluster 1",
        ],
        index=0,
    )

    st.divider()

    st.markdown("### 🔗 Association Rules")

    min_lift = st.slider(
        "Minimum Lift",
        min_value=1.00,
        max_value=1.35,
        value=1.00,
        step=0.01,
        help="Hanya rule dengan lift minimal ini yang ditampilkan.",
    )

    top_n = st.slider(
        "Jumlah Top Rules",
        min_value=3,
        max_value=10,
        value=5,
        step=1,
        help="Mengatur jumlah rule yang ditampilkan pada tabel dan grafik.",
    )

    st.divider()

    st.markdown("### ⚙️ Model")

    st.markdown(
        f"""
        <span class="pill">K = {FINAL_K}</span>
        <span class="pill">Support = {MIN_SUPPORT}</span>
        <span class="pill">Confidence = {MIN_CONFIDENCE}</span>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        f"Silhouette Score: {silhouette:.4f}"
    )

    st.divider()

    st.caption(
        "Analisis menggunakan Frequency, Total Items, "
        "Product Diversity, Recency, dan association rules. "
        "Tidak menggunakan variabel monetary."
    )


# ============================================================
# APPLY GLOBAL CLUSTER FILTER
# ============================================================
if selected_cluster == "Semua Cluster":
    active_clusters = sorted(
        customer_features["Cluster"].unique()
    )
else:
    active_clusters = [
        int(selected_cluster[-1])
    ]

filtered_customers = customer_features[
    customer_features["Cluster"].isin(
        active_clusters
    )
].copy()

filtered_pca = pca_df[
    pca_df["Cluster"].isin(active_clusters)
].copy()

filtered_basket = basket[
    basket["Cluster"].isin(active_clusters)
].copy()

filtered_profile = cluster_profile.loc[
    active_clusters
].copy()


# ============================================================
# HEADER
# ============================================================
st.markdown("""
<div class="hero">
    <div class="eyebrow">Data Mining • Customer Analytics</div>
    <h1>🛒 Supermarket Customer Intelligence</h1>
    <p>
        Mengubah data transaksi menjadi segmentasi customer, pola produk,
        dan insight yang siap digunakan untuk pengambilan keputusan.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    f"""
    <span class="pill">Focus: {selected_cluster}</span>
    <span class="pill">Customers: {len(filtered_customers):,}</span>
    <span class="pill">Baskets: {len(filtered_basket):,}</span>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# TABS
# ============================================================
(
    tab_overview,
    tab_findings,
    tab_clusters,
    tab_basket,
    tab_rules,
    tab_method,
) = st.tabs(
    [
        "📊 Overview",
        "💡 Key Findings",
        "👥 Customer Segmentation",
        "🧺 Basket Analysis",
        "🔗 Association Rules",
        "📘 Methodology",
    ]
)


# ============================================================
# OVERVIEW
# ============================================================
with tab_overview:
    st.markdown(
        '<div class="section-title">Executive Overview</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Customers",
        f"{len(filtered_customers):,}",
    )

    c2.metric(
        "Baskets",
        f"{len(filtered_basket):,}",
    )

    c3.metric(
        "Products",
        f"{df['itemDescription'].nunique():,}",
    )

    c4.metric(
        "Transactions Rows",
        f"{len(df):,}",
    )

    st.markdown("### 💡 What does the segmentation tell us?")

    insight_cols = st.columns(
        max(1, len(active_clusters))
    )

    for i, cluster in enumerate(active_clusters):
        profile = cluster_profile.loc[cluster]

        if cluster == 0:
            label = "More active customers"
            description = (
                "Memiliki frequency, total items, dan "
                "product diversity yang lebih tinggi serta "
                "recency yang lebih rendah."
            )
        else:
            label = "Less active customers"
            description = (
                "Memiliki frequency, total items, dan "
                "product diversity yang lebih rendah serta "
                "recency yang lebih tinggi."
            )

        with insight_cols[i]:
            st.markdown(
                f"""
                <div class="insight-card">
                    <div class="eyebrow">Cluster {cluster}</div>
                    <h4>{label}</h4>
                    <div class="number">
                        {int(profile.Customer_Count):,}
                    </div>
                    <div class="small-muted">
                        customers · {int(profile.Basket_Count):,} baskets
                    </div>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### 🧠 Quick interpretation")
    st.info(
        overall_interpretation(cluster_profile)
        if selected_cluster == "Semua Cluster"
        else cluster_interpretation(
            cluster_profile.loc[active_clusters[0]],
            active_clusters[0]
        )[1]
    )

    st.markdown("### 📈 Customer distribution")

    size_df = (
        filtered_profile
        .reset_index()[
            ["Cluster", "Customer_Count"]
        ]
    )

    fig = px.bar(
        size_df,
        x="Cluster",
        y="Customer_Count",
        text="Customer_Count",
        color="Cluster",
        title="Customer count by cluster",
        template="plotly_white",
    )

    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "Cluster %{x}<br>"
            "Customers: %{y:,}<extra></extra>"
        ),
    )

    fig.update_layout(
        height=420,
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )



# ============================================================
# KEY FINDINGS
# ============================================================
with tab_findings:
    st.markdown(
        '<div class="section-title">Key Findings & Interpretation</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="insight-card">
            <div class="eyebrow">Executive Story</div>
            <h4>From transactions to customer intelligence</h4>
            <p>
                K-Means identifies customer groups with different levels of
                activity, recency, and product diversity. Apriori then reveals
                which products tend to appear together within each group.
                Together, the two analyses provide a customer-level and
                product-level view of purchasing behavior.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if len(cluster_profile) >= 2:
        c0 = cluster_profile.loc[0]
        c1 = cluster_profile.loc[1]

        # Identify the more active cluster using the actual profile values.
        if (
            c0["Avg_Frequency"] >= c1["Avg_Frequency"]
            and c0["Avg_Product_Diversity"] >= c1["Avg_Product_Diversity"]
            and c0["Avg_Recency"] <= c1["Avg_Recency"]
        ):
            active_cluster, distant_cluster = 0, 1
        else:
            active_cluster, distant_cluster = 1, 0

        active = cluster_profile.loc[active_cluster]
        distant = cluster_profile.loc[distant_cluster]

        ratio_customers = (
            active["Customer_Count"] / cluster_profile["Customer_Count"].sum()
        ) * 100

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "More active cluster",
            f"Cluster {active_cluster}",
        )
        k2.metric(
            "Customer share",
            f"{ratio_customers:.1f}%",
        )
        k3.metric(
            "Avg frequency",
            f"{active['Avg_Frequency']:.2f}",
        )
        k4.metric(
            "Avg recency",
            f"{active['Avg_Recency']:.0f} days",
        )

        st.markdown("### 👥 Customer segment story")

        col_a, col_b = st.columns(2)

        title0, body0 = cluster_interpretation(
            cluster_profile.loc[0], 0
        )
        title1, body1 = cluster_interpretation(
            cluster_profile.loc[1], 1
        )

        with col_a:
            st.markdown(
                f"""
                <div class="insight-card">
                    <div class="eyebrow">Customer Profile</div>
                    <h4>{title0}</h4>
                    <p>{body0}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_b:
            st.markdown(
                f"""
                <div class="insight-card">
                    <div class="eyebrow">Customer Profile</div>
                    <h4>{title1}</h4>
                    <p>{body1}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### 🔍 What does this mean?")

        st.info(overall_interpretation(cluster_profile))

    st.markdown("### 🔗 Product association story")

    association_rows = []

    for cluster in sorted(rules_results.keys()):
        rules = rules_results.get(cluster, pd.DataFrame()).copy()

        if rules.empty:
            continue

        positive = rules[rules["lift"] > 1].copy()

        if positive.empty:
            continue

        best = positive.sort_values(
            ["lift", "confidence"],
            ascending=False
        ).iloc[0]

        association_rows.append({
            "Cluster": cluster,
            "Top Rule": format_rule(best),
            "Support": best["support"],
            "Confidence": best["confidence"],
            "Lift": best["lift"],
        })

    if association_rows:
        assoc_df = pd.DataFrame(association_rows)

        for _, row in assoc_df.iterrows():
            st.markdown(
                f"""
                <div class="insight-card" style="margin-bottom:.8rem;">
                    <div class="eyebrow">Cluster {int(row['Cluster'])}</div>
                    <h4>{row['Top Rule']}</h4>
                    <p>
                        Rule ini memiliki support <b>{row['Support']:.4f}</b>,
                        confidence <b>{row['Confidence']:.4f}</b>, dan lift
                        <b>{row['Lift']:.3f}</b>. Karena lift > 1, kedua
                        produk menunjukkan asosiasi positif dalam basket
                        cluster tersebut. Hasil ini menunjukkan kecenderungan
                        kemunculan bersama, bukan hubungan sebab-akibat.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### 🧭 How to read the result")

        st.markdown(
            """
            <div class="insight-card">
                <h4>Support</h4>
                <p>
                    Menggambarkan seberapa sering kombinasi item muncul
                    dalam seluruh basket pada cluster terkait.
                </p>
                <br>
                <h4>Confidence</h4>
                <p>
                    Menggambarkan seberapa sering consequent muncul ketika
                    antecedent muncul.
                </p>
                <br>
                <h4>Lift</h4>
                <p>
                    Lift &gt; 1 menunjukkan asosiasi positif dibandingkan
                    kondisi independen. Semakin besar lift, semakin kuat
                    keterkaitan relatif antara item dalam rule.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### ⚠️ Analytical note")

    st.warning(
        "Association rules menunjukkan pola kemunculan bersama dalam basket. "
        "Rule tidak dapat digunakan untuk menyimpulkan hubungan sebab-akibat. "
        "Interpretasi juga sebaiknya mempertimbangkan support, confidence, "
        "dan lift secara bersamaan."
    )


# ============================================================
# CUSTOMER SEGMENTATION
# ============================================================
with tab_clusters:
    st.markdown(
        '<div class="section-title">Customer Segmentation</div>',
        unsafe_allow_html=True,
    )

    profile_display = (
        filtered_profile
        .reset_index()
        .rename(
            columns={
                "Customer_Count": "Customers",
                "Avg_Frequency": "Avg Frequency",
                "Avg_Total_Items": "Avg Total Items",
                "Avg_Product_Diversity":
                    "Avg Product Diversity",
                "Avg_Recency":
                    "Avg Recency (days)",
                "Basket_Count": "Baskets",
            }
        )
    )

    st.dataframe(
        profile_display,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### 🗺️ Customer map")

    fig = px.scatter(
        filtered_pca,
        x="PC1",
        y="PC2",
        color=filtered_pca["Cluster"].astype(str),
        hover_data=["Member_number"],
        title="PCA projection of customer clusters",
        labels={
            "color": "Cluster",
            "PC1": "Principal Component 1",
            "PC2": "Principal Component 2",
        },
        template="plotly_white",
    )

    fig.update_traces(
        marker=dict(
            size=7,
            opacity=.65,
        )
    )

    fig.update_layout(
        height=560,
        margin=dict(l=20, r=20, t=60, b=20),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.markdown("### 📦 Feature distribution")

    feature_options = {
        "Frequency": "Frequency",
        "Total Items": "Total_Items",
        "Product Diversity": "Product_Diversity",
        "Recency": "Recency",
    }

    selected_feature_label = st.selectbox(
        "Pilih karakteristik",
        list(feature_options.keys()),
    )

    selected_feature = feature_options[
        selected_feature_label
    ]

    box_df = filtered_customers[
        ["Cluster", selected_feature]
    ].copy()

    box_df["Cluster"] = (
        box_df["Cluster"].astype(str)
    )

    fig = px.box(
        box_df,
        x="Cluster",
        y=selected_feature,
        color="Cluster",
        points=False,
        title=(
            f"{selected_feature_label} distribution "
            "by cluster"
        ),
        template="plotly_white",
    )

    fig.update_layout(
        height=430,
        margin=dict(l=20, r=20, t=60, b=20),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# ============================================================
# BASKET ANALYSIS
# ============================================================
with tab_basket:
    st.markdown(
        '<div class="section-title">Transaction Basket Analysis</div>',
        unsafe_allow_html=True,
    )

    basket_chart = (
        filtered_profile
        .reset_index()[
            ["Cluster", "Basket_Count"]
        ]
    )

    fig = px.bar(
        basket_chart,
        x="Cluster",
        y="Basket_Count",
        text="Basket_Count",
        color="Cluster",
        title="Transaction baskets by cluster",
        template="plotly_white",
    )

    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "Cluster %{x}<br>"
            "Baskets: %{y:,}<extra></extra>"
        ),
    )

    fig.update_layout(
        height=420,
        showlegend=False,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    a, b, c = st.columns(3)

    a.metric(
        "Average items / basket",
        f"{len(df) / len(basket):.2f}",
    )

    b.metric(
        "Reference date",
        reference_date.strftime("%d %b %Y"),
    )

    c.metric(
        "Duplicate rows retained",
        f"{df.duplicated().sum():,}",
    )

    st.info(
        "Duplicate rows are retained for the customer-level "
        "Total Items feature. During basket mining, product "
        "presence is represented once within each basket."
    )


# ============================================================
# ASSOCIATION RULES
# ============================================================
with tab_rules:
    st.markdown(
        '<div class="section-title">Association Rule Explorer</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="insight-card">
            <b>Current rule filter</b><br>
            Support ≥ <b>{MIN_SUPPORT}</b> ·
            Confidence ≥ <b>{MIN_CONFIDENCE}</b> ·
            Lift ≥ <b>{min_lift:.2f}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for cluster in active_clusters:
        rules = rules_results.get(
            cluster,
            pd.DataFrame()
        ).copy()

        if rules.empty:
            st.warning(
                f"Tidak ada association rule untuk Cluster {cluster}."
            )
            continue

        rules["Rule"] = rules.apply(
            format_rule,
            axis=1
        )

        positive = rules[
            rules["lift"] >= min_lift
        ].sort_values(
            ["lift", "confidence"],
            ascending=False
        )

        st.markdown(
            f"### Cluster {cluster}"
        )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "All rules",
            rule_counts[cluster],
        )

        m2.metric(
            f"Rules ≥ lift {min_lift:.2f}",
            len(positive),
        )

        m3.metric(
            "Highest lift",
            f"{rules['lift'].max():.3f}",
        )

        if positive.empty:
            st.info(
                "Tidak ada rule yang memenuhi filter lift."
            )
            continue

        display = positive.head(top_n)[
            [
                "Rule",
                "support",
                "confidence",
                "lift",
            ]
        ].copy()

        display["support"] = display[
            "support"
        ].round(4)

        display["confidence"] = display[
            "confidence"
        ].round(4)

        display["lift"] = display[
            "lift"
        ].round(3)

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
        )

        csv_rules = display.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download visible rules",
            data=csv_rules,
            file_name=f"cluster_{cluster}_association_rules.csv",
            mime="text/csv",
            key=f"download_rules_{cluster}_{min_lift}_{top_n}",
        )

        st.markdown("#### 📌 Support vs Confidence")

        fig = px.scatter(
            positive,
            x="support",
            y="confidence",
            size="lift",
            hover_name="Rule",
            color="lift",
            title=(
                f"Association landscape — Cluster {cluster}"
            ),
            template="plotly_white",
        )

        fig.update_layout(
            height=450,
            margin=dict(l=20, r=20, t=60, b=20),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.markdown("#### 🏆 Top rules by lift")

        top = positive.head(top_n).sort_values(
            "lift",
            ascending=True
        )

        fig = px.bar(
            top,
            x="lift",
            y="Rule",
            orientation="h",
            text="lift",
            title=f"Top {top_n} rules — Cluster {cluster}",
            template="plotly_white",
        )

        fig.add_vline(
            x=1,
            line_dash="dash",
            annotation_text="Lift = 1",
            annotation_position="top",
        )

        fig.update_traces(
            texttemplate="%{text:.3f}",
            textposition="outside",
        )

        fig.update_layout(
            height=max(360, 60 * len(top)),
            margin=dict(l=20, r=50, t=60, b=20),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        best_rule = positive.iloc[0]
        st.success(
            f"Interpretasi: rule **{format_rule(best_rule)}** memiliki "
            f"lift **{best_rule['lift']:.3f}**. Karena lift > 1, kedua item "
            f"cenderung muncul bersama lebih sering daripada yang diharapkan "
            f"jika keduanya independen dalam cluster ini."
        )


# ============================================================
# METHODOLOGY
# ============================================================
with tab_method:
    st.markdown(
        '<div class="section-title">Analytical Pipeline</div>',
        unsafe_allow_html=True,
    )

    steps = [
        ("01", "Preprocessing", "Prepare dates, products, customer IDs, and transaction baskets."),
        ("02", "Customer Features", "Frequency, Total Items, Product Diversity, and Recency."),
        ("03", "K-Means", "Standardize features and segment customers into K = 2 clusters."),
        ("04", "Basket Construction", "Build baskets using Member_number + Date."),
        ("05", "Apriori", "Mine frequent itemsets separately within each cluster."),
        ("06", "Interpretation", "Use support, confidence, and lift to compare product associations."),
    ]

    cols = st.columns(3)

    for i, (num, title, desc) in enumerate(steps):
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="insight-card" style="margin-bottom:1rem;">
                    <div class="eyebrow">{num}</div>
                    <h4>{title}</h4>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### ⚙️ Final model settings")

    settings = pd.DataFrame(
        {
            "Component": [
                "K-Means",
                "Candidate K",
                "Selected K",
                "Silhouette Score",
                "Minimum Support",
                "Minimum Confidence",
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
        "Cluster 0 menunjukkan aktivitas pembelian yang relatif "
        "lebih tinggi dan lebih baru, sedangkan Cluster 1 "
        "menunjukkan aktivitas yang relatif lebih rendah dan "
        "lebih lama. Association rules kemudian memberikan "
        "pola produk spesifik untuk masing-masing kelompok."
    )


st.markdown(
    '<div class="footer">Supermarket Customer Intelligence · '
    'K-Means + Apriori · Academic Data Mining Project</div>',
    unsafe_allow_html=True,
)
