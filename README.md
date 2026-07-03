# When K-Means Fails: Spectral Clustering On Non-Convex Data

An interactive Streamlit application that demonstrates why **Spectral Clustering** outperforms **K-Means** on non-convex datasets. The project implements Spectral Clustering from scratch, visualizes each stage of the algorithm, and compares clustering performance using synthetic benchmark datasets.

---

## Project Overview

K-Means is one of the most widely used clustering algorithms, but it assumes clusters are convex and can be separated by their centroids. This assumption causes it to perform poorly on datasets with complex geometric structures.

This project implements **Spectral Clustering from first principles** by constructing similarity graphs, computing the Graph Laplacian, performing eigen decomposition, and clustering the resulting spectral embedding. An interactive Streamlit dashboard allows users to visualize every stage of the algorithm and compare it directly with K-Means.

---

## Features

- Spectral Clustering implemented from scratch
- Supports **RBF** and **K-Nearest Neighbor (KNN)** similarity graphs
- Implements **Normalized** and **Unnormalized** Graph Laplacians
- Interactive Streamlit dashboard for parameter tuning
- Side-by-side comparison of K-Means and Spectral Clustering
- Performance evaluation using **Adjusted Rand Index (ARI)** and **Normalized Mutual Information (NMI)**

---

## System Architecture

<p align="center">
  <img src="assets/architecture.png" width="850">
</p>

The clustering pipeline follows the sequence below:

```
Dataset
   ↓
Similarity Graph
   ↓
Similarity Matrix
   ↓
Degree Matrix
   ↓
Graph Laplacian
   ↓
Eigen Decomposition
   ↓
Spectral Embedding
   ↓
K-Means
   ↓
Cluster Labels
```

---

## Experimental Results

### 🌙 Two Moons

Spectral Clustering successfully captures the non-convex moon-shaped clusters, while K-Means struggles because of its centroid-based assumption.

<p align="center">
  <img src="assets/moons.png" width="900">
</p>

### Spectral Embedding

The spectral embedding transforms the dataset into a space where the clusters become much easier to separate.

<p align="center">
  <img src="assets/moons_embd.png" width="600">
</p>

---

### ⭕

Concentric Circles

Unlike K-Means, Spectral Clustering correctly separates the inner and outer circles by exploiting graph connectivity instead of Euclidean distance.

<p align="center">
  <img src="assets/circles.png" width="900">
</p>

### Spectral Embedding

The transformed eigenspace clearly reveals the hidden cluster structure.

<p align="center">
  <img src="assets/circles_embd.png" width="600">
</p>

---

## Technologies Used

| Category | Tools |
|----------|-------|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Scientific Computing | NumPy, SciPy |
| Graph Processing | NetworkX |
| Visualization | Matplotlib |
| Dashboard | Streamlit |

---


## Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/When-KMeans-Fails-Spectral-Clustering.git
```

Navigate to the project directory

```bash
cd When-KMeans-Fails-Spectral-Clustering
```

Install the required packages

```bash
pip install -r requirements.txt
```

Run the Streamlit application

```bash
streamlit run app.py
```

---

## Usage

1. Select a dataset (**Two Moons** or **Concentric Circles**).
2. Choose the graph construction method (**RBF** or **KNN**).
3. Configure graph parameters such as **Gamma** or **Number of Neighbors**.
4. Select the Graph Laplacian type (**Normalized** or **Unnormalized**).
5. Execute the clustering pipeline.
6. Compare K-Means and Spectral Clustering.
7. Analyze the spectral embedding and clustering metrics.

---

## Future Improvements

- Support additional graph construction techniques
- Add more benchmark datasets
- Include interactive graph visualizations
- Automatic parameter selection for graph construction

---

## Skills Demonstrated

- Spectral Clustering
- Graph-Based Machine Learning
- Spectral Graph Theory
- Unsupervised Learning
- Linear Algebra
- Eigenvalue Decomposition
- Scientific Computing
- Data Visualization
- Interactive Dashboard Development

---

## License

This project is licensed under the **MIT License**.

---

## Author

**Vamshi**

B.Tech in Artificial Intelligence

National Institute of Technology Karnataka (NITK), Surathkal