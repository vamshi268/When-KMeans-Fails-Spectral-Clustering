import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score

from spectral_clustering import *

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="When K-Means Fails: Spectral Clustering on Non-Convex Data",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# CSS
# ==========================================================

st.markdown("""
<style>

.block-container{
    padding-top:1.5rem;
    padding-bottom:1rem;
}

div[data-testid="stSidebar"]{
    background:#fafafa;
}

.main-title{
    font-size:42px;
    font-weight:700;
    color:#2563eb;
}

.sub-title{
    font-size:18px;
    color:#666666;
    margin-bottom:20px;
}

.card{
    background:white;
    border-radius:15px;
    padding:18px;
    border:1px solid #e6e6e6;
    box-shadow:0px 3px 12px rgba(0,0,0,0.05);
}

.small-title{
    font-size:18px;
    font-weight:600;
}

.dataset-box{
    border-radius:12px;
    padding:15px;
    background:#f8fafc;
    border-left:5px solid #2563eb;
}

.metric-box{
    background:#f9fafb;
    border-radius:12px;
    padding:12px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("⚙ Configuration")

dataset = st.sidebar.selectbox(
    "Dataset",
    [
        "Two Moons",
        "Concentric Circles",
        "Two Spirals",
        "Ring + Two Blobs"
    ]
)

algorithm = st.sidebar.multiselect(
    "Algorithms",
    [
        "KMeans",
        "Spectral Clustering"
    ],
    default=[
        "KMeans",
        "Spectral Clustering"
    ]
)

# ----------------------------------------------------------
# Recommended Cluster Count
# ----------------------------------------------------------

default_clusters = 3 if dataset=="Ring + Two Blobs" else 2

clusters = st.sidebar.number_input(
    "Clusters",
    min_value=2,
    max_value=10,
    value=default_clusters
)

st.sidebar.markdown("---")

st.sidebar.subheader("Graph Parameters")

affinity = st.sidebar.radio(
    "Affinity",
    [
        "rbf",
        "knn"
    ]
)

gamma = st.sidebar.slider(
    "Gamma",
    0.01,
    100.0,
    15.0
)

if affinity=="knn":

    neighbors = st.sidebar.slider(
        "Neighbors",
        2,
        100,
        12
    )

else:

    neighbors=None

laplacian = st.sidebar.radio(
    "Laplacian",
    [
        "normalized",
        "unnormalized"
    ]
)

st.sidebar.markdown("---")

# ==========================================================
# Recommended Parameters
# ==========================================================

if st.sidebar.button("✨ Recommended Parameters"):

    if dataset=="Ring + Two Blobs":

        st.sidebar.success(
            """
Gamma : 1

Neighbors : 100

Affinity : KNN

Laplacian : Normalized
"""
        )

    elif dataset=="Two Moons":

        st.sidebar.success(
            """
Gamma : 15

Neighbors : 12

Works well with both Laplacians.
"""
        )

    elif dataset=="Concentric Circles":

        st.sidebar.success(
            """
Gamma : 30

"""
        )

    else:

        st.sidebar.success(
            """
Gamma : 0.01

Neighbors : 10

Affinity : KNN
"""
        )

run = st.sidebar.button(
    "▶ Run Clustering",
    use_container_width=True
)

# ==========================================================
# HEADER
# ==========================================================

st.markdown(
"""
<div class="main-title">
📊 When K-Means Fails
</div>

<div class="sub-title">
Graph-Based Clustering on Non-Convex Data
</div>
""",
unsafe_allow_html=True
)

# ==========================================================
# DATASET DESCRIPTION
# ==========================================================

info = {

"Two Moons":
"""
**Challenge**

Non-convex clusters.

**Expected**

✅ Spectral performs very well.

❌ KMeans struggles.
""",

"Concentric Circles":
"""
**Challenge**

Nested circular clusters.

**Expected**

✅ Spectral separates circles.

❌ KMeans fails.
""",

"Two Spirals":
"""
**Challenge**

Highly intertwined clusters.

**Expected**

Spectral works much better than KMeans.
""",

"Ring + Two Blobs":
"""
**Challenge**

Three clusters with different structures.

Sensitive to gamma and neighbors.

Recommended:

Gamma = 1

Neighbors = 100

Normalized Laplacian
"""

}

st.info(info[dataset])

# ==========================================================
# CURRENT CONFIGURATION
# ==========================================================

st.subheader("Current Configuration")

c1,c2,c3,c4 = st.columns(4)

c1.metric(
    "Dataset",
    dataset
)

c2.metric(
    "Clusters",
    clusters
)

c3.metric(
    "Affinity",
    affinity.upper()
)

c4.metric(
    "Laplacian",
    laplacian.capitalize()
)

st.divider()

if len(algorithm)==0:

    st.warning("Please select at least one algorithm.")

    st.stop()


# ==========================================================
# DASHBOARD
# ==========================================================

st.subheader("Clustering Comparison")

# ----------------------------------------------------------
# Dynamic Layout
# ----------------------------------------------------------

selected = []

selected.append("Ground Truth")

if "KMeans" in algorithm:
    selected.append("KMeans")

if "Spectral Clustering" in algorithm:
    selected.append("Spectral")

cols = st.columns(len(selected))

plot_placeholders = {}

for col, name in zip(cols, selected):

    with col:

        st.markdown(
            f"""
            <div style="
            text-align:center;
            font-size:20px;
            font-weight:600;
            margin-bottom:8px;">
            {name}
            </div>
            """,
            unsafe_allow_html=True
        )

        plot_placeholders[name] = st.empty()

st.divider()

# ==========================================================
# METRICS
# ==========================================================

st.subheader("Evaluation Metrics")

metric_cols = []

if "KMeans" in algorithm:
    metric_cols.append("KMeans")

if "Spectral Clustering" in algorithm:
    metric_cols.append("Spectral")

metric_placeholders = {}

if len(metric_cols):

    cols = st.columns(len(metric_cols))

    for col, name in zip(cols, metric_cols):

        with col:

            st.markdown(
                f"""
                <div class="card">

                <h4 style="text-align:center;">
                {name}
                </h4>

                </div>
                """,
                unsafe_allow_html=True
            )

            metric_placeholders[name] = st.empty()

st.divider()

# ==========================================================
# SPECTRAL EMBEDDING
# ==========================================================

embed1, embed2 = st.columns(2)

with embed1:

    st.markdown("### Original Dataset")

    original_plot = st.empty()

with embed2:

    st.markdown("### Spectral Embedding")

    embedding_plot = st.empty()

st.divider()

# ==========================================================
# INTERMEDIATE ANALYSIS
# ==========================================================

st.subheader("Graph Construction & Spectral Analysis")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 Similarity",
        "📊 Degree & Laplacian",
        "🎯 Eigenvalues",
        "ℹ Analysis"
    ]
)

with tab1:

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("#### Similarity Matrix")

        similarity_plot = st.empty()

    with c2:

        st.info(
        """
        **What does this show?**

        - Brighter values → stronger similarity
        - Dark values → weaker similarity

        The similarity matrix is the foundation of
        spectral clustering. Every entry represents
        how similar two points are.
        """
        )

with tab2:

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("#### Degree Matrix")

        degree_plot = st.empty()

    with c2:

        st.markdown("#### Graph Laplacian")

        laplacian_plot = st.empty()

with tab3:

    eigen_plot = st.empty()

    st.info(
    """
    **Eigenvalue Interpretation**

    • Small eigenvalues capture graph structure.

    • The first few eigenvectors create the new
      feature space where KMeans is applied.

    • A visible eigengap often indicates a good
      choice of number of clusters.
    """
    )

with tab4:

    st.markdown("### Dataset Summary")

    if dataset=="Two Moons":

        st.success(
        """
### Two Moons

Challenge

• Non-convex clusters

Observation

✓ Spectral Clustering captures the manifold.

✗ KMeans partitions using straight boundaries.
"""
        )

    elif dataset=="Concentric Circles":

        st.success(
        """
### Concentric Circles

Challenge

Nested circular clusters.

Observation

✓ Spectral separates circles.

✗ KMeans cannot separate nested structures.
"""
        )

    elif dataset=="Two Spirals":

        st.success(
        """
### Two Spirals

Challenge

Highly intertwined manifolds.

Observation

Spectral clustering performs much better than
distance-based clustering.
"""
        )

    else:

        st.warning(
        """
### Ring + Two Blobs

This dataset is **highly sensitive** to graph
construction.

Recommended

✓ Affinity : KNN

✓ Neighbors : 100

✓ Gamma : 1

✓ Normalized Laplacian

Changing these parameters may dramatically
change clustering quality.
"""
        )

st.divider()


# ==========================================================
# RUN PIPELINE
# ==========================================================

if run:

    # ------------------------------------------------------
    # Dataset
    # ------------------------------------------------------

    if dataset == "Two Moons":
        X, y = generate_moons()

    elif dataset == "Concentric Circles":
        X, y = generate_circles()

    elif dataset == "Two Spirals":
        X, y = generate_spiral()

    else:
        X, y = generate_ring_blobs()

    # ------------------------------------------------------
    # Ground Truth
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(4.5,4))

    plot_clusters(
        X,
        y,
        "Ground Truth",
        ax
    )

    plot_placeholders["Ground Truth"].pyplot(fig)

    plt.close(fig)

    # ------------------------------------------------------
    # Original Dataset
    # ------------------------------------------------------

    fig, ax = plt.subplots(figsize=(4.5,4))

    ax.scatter(
        X[:,0],
        X[:,1],
        c=y,
        cmap="viridis",
        s=35,
        edgecolors="black",
        linewidth=0.3
    )

    ax.set_title("Original Dataset")

    original_plot.pyplot(fig)

    plt.close(fig)

    # ======================================================
    # KMEANS
    # ======================================================

    if "KMeans" in algorithm:

        kmeans_labels = run_kmeans(
            X,
            clusters
        )

        fig, ax = plt.subplots(figsize=(4.5,4))

        plot_clusters(
            X,
            kmeans_labels,
            "KMeans",
            ax
        )

        plot_placeholders["KMeans"].pyplot(fig)

        plt.close(fig)

        ari = adjusted_rand_score(
            y,
            kmeans_labels
        )

        nmi = normalized_mutual_info_score(
            y,
            kmeans_labels
        )

        metric_placeholders["KMeans"].markdown(f"""

### KMeans

**ARI**

{ari:.3f}

**NMI**

{nmi:.3f}

""")

    # ======================================================
    # SPECTRAL
    # ======================================================

    if "Spectral Clustering" in algorithm:

        result = spectral_clustering(

            X,

            n_clusters=clusters,

            gamma=gamma,

            affinity=affinity,

            laplacian_type=laplacian,

            n_neighbors=neighbors if neighbors else DEFAULT_NEIGHBORS

        )

        spectral_labels = result["labels"]

        # --------------------------------------------------

        fig, ax = plt.subplots(figsize=(4.5,4))

        plot_clusters(

            X,

            spectral_labels,

            "Spectral",

            ax

        )

        plot_placeholders["Spectral"].pyplot(fig)

        plt.close(fig)

        # --------------------------------------------------
        # Embedding
        # --------------------------------------------------

        embedding = result["embedding"]

        fig, ax = plt.subplots(figsize=(4.5,4))

        ax.scatter(

            embedding[:,0],

            embedding[:,1],

            c=y,

            cmap="viridis",

            s=35,

            edgecolors="black",

            linewidth=0.3

        )

        ax.set_title("Spectral Embedding")

        embedding_plot.pyplot(fig)

        plt.close(fig)

        # --------------------------------------------------
        # Metrics
        # --------------------------------------------------

        ari = adjusted_rand_score(
            y,
            spectral_labels
        )

        nmi = normalized_mutual_info_score(
            y,
            spectral_labels
        )

        metric_placeholders["Spectral"].markdown(f"""

### Spectral

**ARI**

{ari:.3f}

**NMI**

{nmi:.3f}

""")

        # --------------------------------------------------
        # Similarity Matrix
        # --------------------------------------------------

        fig, ax = plt.subplots(figsize=(5,4))

        ax.imshow(
            result["similarity_matrix"],
            cmap="viridis"
        )

        ax.set_title("Similarity Matrix")

        similarity_plot.pyplot(fig)

        plt.close(fig)

        # --------------------------------------------------
        # Degree Matrix
        # --------------------------------------------------

        fig, ax = plt.subplots(figsize=(5,4))

        ax.imshow(
            result["degree_matrix"],
            cmap="viridis"
        )

        ax.set_title("Degree Matrix")

        degree_plot.pyplot(fig)

        plt.close(fig)

        # --------------------------------------------------
        # Laplacian
        # --------------------------------------------------

        fig, ax = plt.subplots(figsize=(5,4))

        ax.imshow(
            result["laplacian"],
            cmap="viridis"
        )

        ax.set_title("Graph Laplacian")

        laplacian_plot.pyplot(fig)

        plt.close(fig)

        # --------------------------------------------------
        # Eigenvalues
        # --------------------------------------------------

        fig, ax = plt.subplots(figsize=(5,3))

        ax.plot(
            result["eigenvalues"],
            marker="o"
        )

        ax.set_title("Eigenvalue Spectrum")

        ax.grid(True)

        eigen_plot.pyplot(fig)

        plt.close(fig)

