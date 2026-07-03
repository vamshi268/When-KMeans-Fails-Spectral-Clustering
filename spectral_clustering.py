#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ============================================================
# Imports
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.datasets import make_moons, make_circles
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

try:
    from IPython.display import display
except ImportError:
    display = print


# In[2]:


# ============================================================
# Global Configuration
# ============================================================

RANDOM_STATE = 42

DEFAULT_GAMMA = 15

DEFAULT_NEIGHBORS = 12

DEFAULT_CLUSTERS = 2

plt.rcParams["figure.figsize"] = (6,5)
plt.rcParams["figure.dpi"] = 120


# In[3]:


# ============================================================
# Dataset Generation
# ============================================================

def generate_moons(
    n_samples=300,
    noise=0.05,
    random_state=RANDOM_STATE
):

    X, y = make_moons(
        n_samples=n_samples,
        noise=noise,
        random_state=random_state
    )

    return X, y


# In[4]:


def generate_circles(
    n_samples=300,
    factor=0.5,
    noise=0.05,
    random_state=RANDOM_STATE
):

    X, y = make_circles(
        n_samples=n_samples,
        factor=factor,
        noise=noise,
        random_state=random_state
    )

    return X, y


# In[5]:


# ============================================================
# Two Spirals Dataset
# ============================================================

def generate_spiral(
    n_samples=300,
    noise=0.02,
    random_state=RANDOM_STATE
):

    np.random.seed(random_state)

    n = n_samples // 2

    theta = np.linspace(0, 4*np.pi, n)

    r = theta

    spiral1 = np.column_stack((
        r*np.cos(theta),
        r*np.sin(theta)
    ))

    spiral2 = np.column_stack((
        r*np.cos(theta + np.pi),
        r*np.sin(theta + np.pi)
    ))

    X = np.vstack((spiral1, spiral2))

    X += np.random.normal(
        scale=noise,
        size=X.shape
    )

    y = np.concatenate([
        np.zeros(n),
        np.ones(n)
    ])

    return X, y.astype(int)


# In[6]:


# ============================================================
# Datasets
# ============================================================

datasets = {

    "Moons": generate_moons(),

    "Circles": generate_circles(),

    "Spiral": generate_spiral()

}


# In[7]:


# ============================================================
# Dataset Visualization
# ============================================================

def plot_dataset(
    X,
    labels,
    title,
    ax=None
):

    if ax is None:
        fig, ax = plt.subplots(figsize=(5,5))

    ax.scatter(
        X[:,0],
        X[:,1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black",
        linewidth=0.3
    )

    ax.set_title(title)

    ax.set_xticks([])
    ax.set_yticks([])


# In[8]:


# ============================================================
# Preview Datasets
# ============================================================

fig, axes = plt.subplots(1,3,figsize=(15,5))

for ax,(name,(X,y)) in zip(axes,datasets.items()):

    plot_dataset(
        X,
        y,
        name,
        ax
    )

plt.tight_layout()

plt.show()


# In[9]:


# ============================================================
# KMeans Baseline
# ============================================================

def run_kmeans(
    X,
    n_clusters,
    random_state=RANDOM_STATE
):

    model = KMeans(

        n_clusters=n_clusters,

        random_state=random_state,

        n_init=20

    )

    labels = model.fit_predict(X)

    return labels


# In[10]:


# ============================================================
# Cluster Visualization
# ============================================================

def plot_clusters(
    X,
    labels,
    title,
    ax=None
):

    if ax is None:
        fig, ax = plt.subplots(figsize=(5,5))

    ax.scatter(
        X[:,0],
        X[:,1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black",
        linewidth=0.3
    )

    ax.set_title(title)

    ax.set_xticks([])

    ax.set_yticks([])


# In[11]:


# ============================================================
# Ground Truth vs KMeans
# ============================================================

def compare_ground_truth_kmeans(
    X,
    y_true,
    dataset_name
):

    labels = run_kmeans(
        X,
        len(np.unique(y_true))
    )

    fig,axes = plt.subplots(
        1,
        2,
        figsize=(11,5)
    )

    plot_clusters(
        X,
        y_true,
        "Ground Truth",
        axes[0]
    )

    plot_clusters(
        X,
        labels,
        "KMeans",
        axes[1]
    )

    fig.suptitle(
        dataset_name,
        fontsize=14
    )

    plt.tight_layout()

    plt.show()

    return labels


# In[12]:


# ============================================================
# KMeans Baseline Results
# ============================================================

baseline_results = {}

for name,(X,y) in datasets.items():

    labels = compare_ground_truth_kmeans(
        X,
        y,
        name
    )

    baseline_results[name] = labels


# In[13]:


# ============================================================
# RBF Similarity Matrix
# ============================================================

def rbf_similarity_matrix(
    X,
    gamma=DEFAULT_GAMMA
):

    diff = X[:,None,:] - X[None,:,:]

    squared_distance = np.sum(
        diff**2,
        axis=2
    )

    W = np.exp(
        -gamma*squared_distance
    )

    return W


# In[14]:


# ============================================================
# k-NN Similarity Matrix
# ============================================================

def knn_similarity_matrix(
    X,
    gamma=DEFAULT_GAMMA,
    n_neighbors=DEFAULT_NEIGHBORS
):

    nn = NearestNeighbors(
        n_neighbors=n_neighbors + 1
    )

    nn.fit(X)

    distances, indices = nn.kneighbors(X)

    n = len(X)

    W = np.zeros((n, n))

    for i in range(n):

        for j in indices[i,1:]:

            d = np.sum((X[i]-X[j])**2)

            W[i,j] = np.exp(-gamma*d)

    # Mutual k-NN graph
    W = np.minimum(W, W.T)

    np.fill_diagonal(W,1.0)

    return W


# In[15]:


# ============================================================
# Similarity Matrix Visualization
# ============================================================

def plot_similarity_matrix(
    W,
    title="Similarity Matrix"
):

    plt.figure(figsize=(6,5))

    plt.imshow(
        W,
        cmap="viridis"
    )

    plt.colorbar()

    plt.title(title)

    plt.xlabel("Sample Index")

    plt.ylabel("Sample Index")

    plt.tight_layout()

    plt.show()


# In[16]:


# ============================================================
# Similarity Graph
# ============================================================

def build_similarity_graph(
    W,
    threshold=0.5
):
    """
    Construct an undirected graph from a similarity matrix.

    Parameters
    ----------
    W : ndarray
        Similarity matrix.

    threshold : float
        Minimum similarity required to create an edge.

    Returns
    -------
    G : networkx.Graph
    """

    G = nx.Graph()

    n = W.shape[0]

    G.add_nodes_from(range(n))

    for i in range(n):

        for j in range(i + 1, n):

            if W[i, j] > threshold:

                G.add_edge(
                    i,
                    j,
                    weight=W[i, j]
                )

    return G


# In[17]:


# ============================================================
# Similarity Graph Visualization
# ============================================================

def plot_similarity_graph(
    G,
    X,
    labels=None,
    title="Similarity Graph"
):

    pos = {
        i: X[i]
        for i in range(len(X))
    }

    plt.figure(figsize=(6,6))

    nx.draw_networkx_edges(
        G,
        pos,
        alpha=0.25,
        width=0.4
    )

    nx.draw_networkx_nodes(
        G,
        pos,
        node_color=labels if labels is not None else "skyblue",
        cmap="viridis",
        node_size=40
    )

    plt.title(title)

    plt.axis("off")

    plt.show()


# In[18]:


# ============================================================
# Degree Matrix
# ============================================================

def compute_degree_matrix(
    W
):
    """
    Compute the degree matrix.

    D(i,i) = Σ W(i,j)
    """

    degrees = np.sum(
        W,
        axis=1
    )

    D = np.diag(
        degrees
    )

    return D


# In[19]:


def compute_graph_laplacian(
    W,
    laplacian_type="unnormalized"
):

    D = compute_degree_matrix(W)

    if laplacian_type == "unnormalized":

        return D - W

    D_inv_sqrt = np.diag(
        1.0 / np.sqrt(np.diag(D) + 1e-10)
    )

    return np.eye(W.shape[0]) - D_inv_sqrt @ W @ D_inv_sqrt


# In[20]:


# ============================================================
# Matrix Visualization
# ============================================================

def plot_matrix(
    matrix,
    title
):

    plt.figure(figsize=(6,5))

    plt.imshow(
        matrix,
        cmap="viridis"
    )

    plt.colorbar()

    plt.title(title)

    plt.tight_layout()

    plt.show()


# In[21]:


# ============================================================
# Similarity Matrix Demo
# ============================================================

X, y = generate_moons()

W = knn_similarity_matrix(
    X,
    gamma=DEFAULT_GAMMA,
    n_neighbors=DEFAULT_NEIGHBORS
)

plot_similarity_matrix(
    W,
    "k-NN Similarity Matrix"
)


# In[22]:


# ============================================================
# Similarity Graph Demo
# ============================================================

G = build_similarity_graph(
    W,
    threshold=0.2
)

plot_similarity_graph(
    G,
    X,
    y,
    "Similarity Graph"
)


# In[23]:


# ============================================================
# Degree Matrix Demo
# ============================================================

D = compute_degree_matrix(W)

plot_matrix(
    D,
    "Degree Matrix"
)


# In[24]:


# ============================================================
# Graph Laplacian Demo
# ============================================================

L_normalized = compute_graph_laplacian(
    W,
    "normalized"
)

L_unnormalized = compute_graph_laplacian(
    W,
    "unnormalized"
)


# In[25]:


# ============================================================
# Normalized vs Unnormalized Laplacian
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12,5)
)

plt.sca(axes[0])

plt.imshow(
    L_unnormalized,
    cmap="viridis"
)

plt.colorbar()

plt.title("Unnormalized Laplacian")

plt.sca(axes[1])

plt.imshow(
    L_normalized,
    cmap="viridis"
)

plt.colorbar()

plt.title("Normalized Laplacian")

plt.tight_layout()

plt.show()


# In[26]:


# ============================================================
# Eigen Decomposition
# ============================================================

def compute_eigendecomposition(L):
    """
    Compute eigenvalues and eigenvectors
    of the graph Laplacian.

    Parameters
    ----------
    L : ndarray

    Returns
    -------
    eigenvalues
    eigenvectors
    """

    eigenvalues, eigenvectors = np.linalg.eigh(L)

    return eigenvalues, eigenvectors


# In[27]:


# ============================================================
# Spectral Embedding
# ============================================================

def compute_spectral_embedding(
    eigenvectors,
    n_clusters
):
    """
    Construct the spectral embedding using
    the first k eigenvectors corresponding
    to the smallest eigenvalues.
    """

    embedding = eigenvectors[:, :n_clusters]

    return embedding


# In[28]:


# ============================================================
# Row Normalization
# ============================================================

def normalize_embedding(
    embedding
):
    """
    Normalize every row
    to unit length.
    """

    norms = np.linalg.norm(
        embedding,
        axis=1,
        keepdims=True
    )

    embedding = embedding / (norms + 1e-10)

    return embedding


# In[29]:


# ============================================================
# Eigenvalue Spectrum
# ============================================================

def plot_eigenvalues(
    eigenvalues
):

    plt.figure(figsize=(7,4))

    plt.plot(
        eigenvalues,
        marker="o"
    )

    plt.xlabel("Eigenvalue Index")

    plt.ylabel("Eigenvalue")

    plt.title("Eigenvalue Spectrum")

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.show()


# In[30]:


# ============================================================
# Spectral Embedding Visualization
# ============================================================

def plot_embedding(
    embedding,
    labels,
    title,
    ax=None
):

    if ax is None:

        fig, ax = plt.subplots(figsize=(5,5))

    ax.scatter(
        embedding[:,0],
        embedding[:,1],
        c=labels,
        cmap="viridis",
        s=35,
        edgecolors="black",
        linewidth=0.3
    )

    ax.set_title(title)

    ax.set_xlabel("Eigenvector 1")

    ax.set_ylabel("Eigenvector 2")


# In[31]:


# ============================================================
# Eigen Decomposition Demo
# ============================================================

X, y = generate_moons()

W = knn_similarity_matrix(
    X,
    gamma=DEFAULT_GAMMA,
    n_neighbors=DEFAULT_NEIGHBORS
)

L = compute_graph_laplacian(
    W,
    laplacian_type="normalized"
)

eigenvalues, eigenvectors = compute_eigendecomposition(L)


# In[32]:


# ============================================================
# Eigenvalue Spectrum Demo
# ============================================================

plot_eigenvalues(
    eigenvalues
)


# In[33]:


# ============================================================
# Spectral Embedding Demo
# ============================================================

embedding = compute_spectral_embedding(
    eigenvectors,
    DEFAULT_CLUSTERS
)

embedding = normalize_embedding(
    embedding
)


# In[34]:


# ============================================================
# Spectral Embedding Visualization
# ============================================================

plot_embedding(
    embedding,
    y,
    "Spectral Embedding"
)


# In[35]:


# ============================================================
# Original vs Spectral Space
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12,5)
)

plot_clusters(
    X,
    y,
    "Original Dataset",
    axes[0]
)

plot_embedding(
    embedding,
    y,
    "Spectral Embedding",
    axes[1]
)

plt.tight_layout()

plt.show()


# In[36]:


# ============================================================
# Spectral Clustering
# ============================================================

def spectral_clustering(
    X,
    n_clusters=DEFAULT_CLUSTERS,
    gamma=DEFAULT_GAMMA,
    laplacian_type="unnormalized",
    affinity="rbf",
    n_neighbors=DEFAULT_NEIGHBORS
):

    # -------------------------
    # Similarity Matrix
    # -------------------------
    if affinity == "rbf":

        W = rbf_similarity_matrix(
            X,
            gamma
        )

    elif affinity == "knn":

        W = knn_similarity_matrix(
            X,
            gamma,
            n_neighbors
        )

    else:

        raise ValueError(
            "Affinity must be 'rbf' or 'knn'"
        )

    # -------------------------
    # Degree Matrix
    # -------------------------
    D = compute_degree_matrix(W)

    # -------------------------
    # Graph Laplacian
    # -------------------------
    L = compute_graph_laplacian(
        W,
        laplacian_type
    )

    # -------------------------
    # Eigen Decomposition
    # -------------------------
    eigenvalues, eigenvectors = compute_eigendecomposition(
        L
    )

    # -------------------------
    # Skip first trivial eigenvector
    # -------------------------
    embedding = eigenvectors[:, 1:n_clusters + 1]

    # -------------------------
    # Row Normalization
    # -------------------------
    embedding = normalize_embedding(
        embedding
    )

    # -------------------------
    # Final KMeans
    # -------------------------
    labels = run_kmeans(
        embedding,
        n_clusters
    )

    return {

        "labels": labels,

        "similarity_matrix": W,

        "degree_matrix": D,

        "laplacian": L,

        "eigenvalues": eigenvalues,

        "eigenvectors": eigenvectors,

        "embedding": embedding

    }


# In[37]:


# ============================================================
# Compare Clustering Methods
# ============================================================

def compare_clustering_methods(
    X,
    y_true,
    dataset_name
):

    n_clusters = len(
        np.unique(y_true)
    )

    kmeans_labels = run_kmeans(
        X,
        n_clusters
    )

    # Use k-NN graph only for Spiral
    if dataset_name == "Two Spirals":

        affinity = "knn"
        gamma = 0.01
        neighbors = 10

    else:

        affinity = "rbf"
        gamma = 40
        neighbors = DEFAULT_NEIGHBORS


    spectral_norm = spectral_clustering(
        X,
        n_clusters=n_clusters,
        gamma=gamma,
        affinity=affinity,
        laplacian_type="normalized",
        n_neighbors=neighbors
    )

    spectral_un = spectral_clustering(
        X,
        n_clusters=n_clusters,
        gamma=gamma,
        affinity=affinity,
        laplacian_type="unnormalized",
        n_neighbors=neighbors
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12,10)
    )

    plot_clusters(
        X,
        y_true,
        "Ground Truth",
        axes[0,0]
    )

    plot_clusters(
        X,
        kmeans_labels,
        "KMeans",
        axes[0,1]
    )

    plot_clusters(
        X,
        spectral_un["labels"],
        "Spectral (Unnormalized)",
        axes[1,0]
    )

    plot_clusters(
        X,
        spectral_norm["labels"],
        "Spectral (Normalized)",
        axes[1,1]
    )

    fig.suptitle(
        dataset_name,
        fontsize=15
    )

    plt.tight_layout()

    plt.show()

    return {

        "kmeans": kmeans_labels,

        "spectral_normalized": spectral_norm,

        "spectral_unnormalized": spectral_un
    }


# In[38]:


# ============================================================
# Two Moons Dataset
# ============================================================

X, y = generate_moons()

moons_results = compare_clustering_methods(
    X,
    y,
    "Two Moons"
)


# In[39]:


# ============================================================
# Concentric Circles Dataset
# ============================================================

X, y = generate_circles()

circles_results = compare_clustering_methods(
    X,
    y,
    "Concentric Circles"
)


# In[40]:


# ============================================================
# Spiral
# ============================================================

X, y = generate_spiral()

spiral_results = compare_clustering_methods(

    X,

    y,

    "Two Spirals"
)


# In[41]:


X, y = generate_moons()

example = spectral_clustering(
    X,
    affinity="knn"
)

plot_similarity_matrix(
    example["similarity_matrix"],
    "Similarity Matrix"
)

plot_matrix(
    example["degree_matrix"],
    "Degree Matrix"
)

plot_matrix(
    example["laplacian"],
    "Graph Laplacian"
)

plot_eigenvalues(
    example["eigenvalues"]
)

plot_embedding(
    example["embedding"],
    y,
    "Spectral Embedding"
)


# In[42]:


# ============================================================
# Final Observations
# ============================================================

print("""
Observations
------------

• KMeans performs well for convex clusters.

• Spectral Clustering transforms data into a graph representation
  before applying clustering.

• Spectral Clustering performs better on non-convex datasets such
  as Two Moons.

• Online Retail customer behaviour can also be represented as
  a similarity graph, enabling customer segmentation.
""")


# In[43]:


# ============================================================
# Ring + Two Blobs Dataset
# ============================================================

def generate_ring_blobs(
    n_ring=180,
    n_blob=60,
    radius=6,
    noise=0.12,
    random_state=RANDOM_STATE
):

    np.random.seed(random_state)

    # -------------------------
    # Outer Ring
    # -------------------------
    theta = np.linspace(0, 2*np.pi, n_ring, endpoint=False)

    ring = np.column_stack((
        radius*np.cos(theta),
        radius*np.sin(theta)
    ))

    ring += np.random.normal(
        scale=noise,
        size=ring.shape
    )

    # -------------------------
    # Top Blob
    # -------------------------
    top_blob = np.random.normal(
        loc=[0, 2.3],
        scale=0.28,
        size=(n_blob,2)
    )

    # -------------------------
    # Bottom Blob
    # -------------------------
    bottom_blob = np.random.normal(
        loc=[0,-2.3],
        scale=0.28,
        size=(n_blob,2)
    )

    X = np.vstack((
        ring,
        top_blob,
        bottom_blob
    ))

    y = np.concatenate((
        np.zeros(n_ring),
        np.ones(n_blob),
        np.full(n_blob,2)
    ))

    return X, y.astype(int)


# In[44]:


X, y = generate_ring_blobs()

plot_dataset(
    X,
    y,
    "Ring + Two Blobs"
)


# In[45]:


# ============================================================
# Ring + Two Blobs Demo
# ============================================================

X, y = generate_ring_blobs()

n_clusters = len(np.unique(y))

# -------------------------
# KMeans
# -------------------------

kmeans_labels = run_kmeans(
    X,
    n_clusters
)

# -------------------------
# Spectral Clustering
# -------------------------

spectral = spectral_clustering(
    X,
    n_clusters=n_clusters,
    affinity="knn",
    gamma=1,
    n_neighbors=100,
    laplacian_type="normalized"
)

spectral_labels = spectral["labels"]

# -------------------------
# Visualization
# -------------------------

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15,5)
)

plot_clusters(
    X,
    y,
    "Ground Truth",
    axes[0]
)

plot_clusters(
    X,
    kmeans_labels,
    "KMeans",
    axes[1]
)

plot_clusters(
    X,
    spectral_labels,
    "Spectral Clustering",
    axes[2]
)

plt.tight_layout()
plt.show()


# In[46]:


# ============================================================
# Spectral Embedding Visualization (All Toy Datasets)
# ============================================================

def plot_spectral_embedding_all(
    X,
    y,
    dataset_name,
    affinity="rbf",
    gamma=DEFAULT_GAMMA,
    neighbors=DEFAULT_NEIGHBORS,
    laplacian_type="normalized"
):

    n_clusters = len(np.unique(y))

    # --------------------------------------------
    # Similarity Matrix
    # --------------------------------------------
    if affinity == "rbf":

        W = rbf_similarity_matrix(
            X,
            gamma
        )

    else:

        W = knn_similarity_matrix(
            X,
            gamma,
            neighbors
        )

    # --------------------------------------------
    # Laplacian
    # --------------------------------------------
    L = compute_graph_laplacian(
        W,
        laplacian_type
    )

    # --------------------------------------------
    # Eigen Decomposition
    # --------------------------------------------
    eigenvalues, eigenvectors = compute_eigendecomposition(
        L
    )

    # --------------------------------------------
    # Spectral Embedding
    # (Skip first trivial eigenvector)
    # --------------------------------------------
    embedding = eigenvectors[:, 1:n_clusters+1]

    embedding = normalize_embedding(
        embedding
    )

    # --------------------------------------------
    # Plot
    # --------------------------------------------
    plt.figure(figsize=(6,5))

    plt.scatter(
        embedding[:,0],
        embedding[:,1],
        c=y,
        cmap="viridis",
        s=35,
        edgecolors="black",
        linewidth=0.3
    )

    plt.title(f"{dataset_name} - Spectral Embedding")

    plt.xlabel("Eigenvector 2")
    plt.ylabel("Eigenvector 3")

    plt.tight_layout()

    plt.show()

    return embedding


# In[47]:


X, y = generate_moons()

plot_spectral_embedding_all(
    X,
    y,
    "Two Moons",
    affinity="rbf",
    gamma=DEFAULT_GAMMA,
    laplacian_type="normalized"
)


# In[48]:


X, y = generate_circles()

plot_spectral_embedding_all(
    X,
    y,
    "Concentric Circles",
    affinity="rbf",
    gamma=40,          # or the value you're using
    laplacian_type="normalized"
)


# In[49]:


X, y = generate_spiral()

plot_spectral_embedding_all(
    X,
    y,
    "Two Spirals",
    affinity="knn",
    gamma=0.1,         # your best value
    neighbors=10,
    laplacian_type="normalized"
)


# In[50]:


# ============================================================
# Ring + Two Blobs
# ============================================================

X, y = generate_ring_blobs()

plot_spectral_embedding_all(
    X,
    y,
    "Ring + Two Blobs",
    affinity="knn",
    gamma=1,
    neighbors=100,
    laplacian_type="normalized"
)


# In[ ]:




