## 🧩 Core Implemented Functions

This project required completing and implementing four core functions that together
form the clustering and semantic labeling pipeline.

### 1. `kmeans_wcss_by_k`
Computes the Within-Cluster Sum of Squares (WCSS) for a range of cluster counts.
This function fits an independent KMeans model for each value of `k` and collects
its inertia, enabling Elbow-method visualization and informed cluster selection.

**Purpose:**  
Model selection (choosing an appropriate number of clusters)

---

### 2. `KMeans_cluster_labels`
Fits a KMeans model using the selected number of clusters and returns a cluster label
for each sample in the dataset.

**Purpose:**  
Actual clustering of the dataset after preprocessing

---

### 3. `get_hf_client`
Initializes and caches a Hugging Face `InferenceClient` using a secure API token
loaded from environment variables. Streamlit caching ensures the client is created
only once per session.

**Purpose:**  
Efficient and secure access to the LLaMA language model

---

### 4. `llama_name_desc_from_summary`
Uses a large language model (LLaMA) to generate a human-readable cluster name and
description based on a structured cluster summary. The model is constrained to return
strict JSON for safe parsing and robustness.

**Purpose:**  
Semantic interpretation and labeling of clusters