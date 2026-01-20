# pip install streamlit pandas scikit-learn matplotlib huggingface_hub python-dotenv
# streamlit run auto_cluster.py

import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import json
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from huggingface_hub import InferenceClient


# =========================================================
# COMPLETE YOURSELF FUNCTIONS
# =========================================================

def kmeans_wcss_by_k(X: np.ndarray, k_min: int, k_max: int) -> pd.DataFrame:
    """
        Compute WCSS (Within-Cluster Sum of Squares) for a range of KMeans cluster counts.

        This function fits an independent KMeans model for each k in [k_min, k_max]
        on the provided feature matrix X, and collects the model's inertia (WCSS).
        The output can be used to create an Elbow plot and select a reasonable k.

        Parameters
        ----------
        X : np.ndarray
            Preprocessed feature matrix of shape (n_samples, n_features).
            Typically the output of a preprocessing step (e.g., scaling + one-hot encoding).
        k_min : int
            Minimum number of clusters to evaluate (inclusive).
        k_max : int
            Maximum number of clusters to evaluate (inclusive).

        Returns
        -------
        pd.DataFrame
            A DataFrame with two columns:
            - 'k' (int): the number of clusters
            - 'wcss' (float): the within-cluster sum of squares (KMeans inertia)

            Each row corresponds to one value of k in the requested range.
        """
    rows = []

    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X)
        wcss = model.inertia_

        rows.append({"k": k, "wcss": float(wcss)})
    return pd.DataFrame(rows)


def KMeans_cluster_labels(X: np.ndarray, k: int) -> np.ndarray:
    """
    Fit a KMeans clustering model on the preprocessed feature matrix and return cluster labels.

    Parameters
    ----------
    X : np.ndarray
        Preprocessed feature matrix of shape (n_samples, n_features).
        This should already be scaled/encoded (output of `preprocess`).
    k : int
        Number of clusters to form.

    Returns
    -------
    np.ndarray
        Cluster labels for each sample (shape: (n_samples,)), values in [0, k-1].
    """
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    return labels


@st.cache_resource
def get_hf_client() -> InferenceClient:
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN is missing. Add it to your .env file (HF_TOKEN=hf_...) and restart Streamlit.")

    return InferenceClient(
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        token=hf_token
    )


def llama_name_desc_from_summary(cluster_summary: str) -> tuple[str, str]:
    client = get_hf_client()

    prompt_text = f"""
you are a segmentation assistant.

Given the cluster summary below, generate:
1) A short segment name (2-5 words)
2) A one-sentence description

Return ONLY valid JSON in the exact format:
{{"name": "...", "description": "..."}}

The description must be non-empty and at least 8 words.

Cluster summary:
{cluster_summary}
""".strip()

    resp = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt_text}],
        max_tokens=160,
        temperature=0.3,
    )

    raw_text = resp.choices[0].message["content"].strip()


    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        raw_text = raw_text.replace("json\n", "", 1).strip()

    try:
        data = json.loads(raw_text)

        name = str(data.get("name", "")).strip()
        desc = str(data.get("description", "")).strip()

        if not name:
            name = "Unknown Segment"
        if not desc:
            desc = "No description returned by the model."

        return name, desc

    except Exception:
        return "Unknown Segment", "Description could not be generated"



# =========================================================
# PROVIDED HELPERS (not the focus)
# =========================================================

def preprocess(df_features: pd.DataFrame) -> np.ndarray:
    df_features = df_features.dropna(how="all").dropna(axis=1, how="all")

    numeric_cols = df_features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df_features.columns if c not in numeric_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor.fit_transform(df_features)


def build_cluster_summary(df_features: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    tmp = df_features.copy()
    tmp["_cluster"] = labels

    numeric_cols = tmp.select_dtypes(include=[np.number]).columns.drop("_cluster", errors="ignore")
    cat_cols = tmp.select_dtypes(exclude=[np.number]).columns

    out = {}
    for c in sorted(tmp["_cluster"].unique()):
        part = tmp[tmp["_cluster"] == c]
        lines = [f"Cluster {c}: n={len(part)}"]

        if len(numeric_cols) > 0:
            means = part[numeric_cols].mean(numeric_only=True).sort_values(ascending=False).head(8)
            means_text = ", ".join([f"{col}={means[col]:.2f}" for col in means.index])
            lines.append(f"Numeric averages (top): {means_text}")

        if len(cat_cols) > 0:
            bits = []
            for col in list(cat_cols)[:6]:
                vc = part[col].astype(str).value_counts(dropna=False).head(3)
                top_vals = "; ".join([f"{idx}({cnt})" for idx, cnt in vc.items()])
                bits.append(f"{col}: {top_vals}")
            lines.append("Categorical top values: " + " | ".join(bits))

        out[int(c)] = "\n".join(lines)

    return out


# =========================================================
# STREAMLIT UI
# =========================================================

st.set_page_config(page_title="Segment Studio", layout="wide")
st.title("Segment Studio")

st.session_state.setdefault("wcss_df", None)
st.session_state.setdefault("labels", None)
st.session_state.setdefault("cluster_counts_table", None)
st.session_state.setdefault("cluster_labels_table", None)
st.session_state.setdefault("cluster_name_map", None)

st.session_state.setdefault("sil_df", None)
st.session_state.setdefault("best_k", None)
# Step 1: Upload
uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV to continue")
    st.stop()

df = pd.read_csv(uploaded)
st.subheader("Step 1: CSV Table")
st.dataframe(df, use_container_width=True)

df_features = df.dropna(how="all").copy()
if df_features.shape[0] < 3:
    st.error("Need at least 3 rows")
    st.stop()

X = preprocess(df_features)

# Step 2: WCSS elbow
st.subheader("Step 2: WCSS (Elbow)")

n_samples = X.shape[0]
max_allowed_k = min(20, n_samples - 1)

col1, col2 = st.columns(2)
with col1:
    k_min = st.slider("Min k", 2, max_allowed_k, 2, 1)
with col2:
    k_max = st.slider("Max k", 2, max_allowed_k, min(10, max_allowed_k), 1)

if k_min >= k_max:
    st.warning("Min k must be smaller than Max k")
    st.stop()

if st.button("Run WCSS"):
    st.session_state["wcss_df"] = kmeans_wcss_by_k(X, k_min, k_max)
if st.session_state["wcss_df"] is None:
    st.info("Click 'Run WCSS' to see the elbow plot")
    st.stop()

wcss_df = st.session_state["wcss_df"]
st.dataframe(wcss_df, use_container_width=True)

fig = plt.figure()
plt.plot(wcss_df["k"], wcss_df["wcss"], marker="o")
plt.xlabel("k")
plt.ylabel("WCSS (inertia)")
plt.title("Elbow Plot")
st.pyplot(fig, clear_figure=True)


# ---------------------------------------------------------
# BONUS: Automatic selection of k using Silhouette Score
# ---------------------------------------------------------
# The Silhouette Score evaluates clustering quality by
# measuring how similar each sample is to its own cluster
# (cohesion) compared to other clusters (separation).
#
# The score ranges from -1 to 1:
# - Values close to 1 indicate well-separated, compact clusters
# - Values close to 0 indicate overlapping clusters
# - Negative values suggest incorrect cluster assignment
#
# Unlike WCSS, which always decreases as k increases,
# the Silhouette Score typically has a clear maximum,
# making it suitable for automatic k selection.


st.subheader("Bonus: Auto-select k (Silhouette)")

if st.button("Auto-select k"):
    rows = []

    # Iterate over all candidate k values selected by the user
    for k in range(k_min, k_max + 1):

        # Fit a KMeans model for the current k
        model = KMeans(n_clusters=k, random_state=42, n_init=10)

        # Assign each sample to a cluster
        labels_tmp = model.fit_predict(X)

        # Compute the Silhouette Score for the current clustering
        # This score captures both intra-cluster cohesion and
        # inter-cluster separation
        score = silhouette_score(X, labels_tmp)

        # Store the result for later comparison
        rows.append({
            "k": k,
            "silhouette": float(score)
        })

    # Convert results to a DataFrame for visualization
    sil_df = pd.DataFrame(rows)

    # Save the full Silhouette table in session state
    st.session_state["sil_df"] = sil_df

    # Select the k value that maximizes the Silhouette Score
    # This represents the most well-separated clustering
    st.session_state["best_k"] = int(
        sil_df.sort_values("silhouette", ascending=False)
              .iloc[0]["k"]
    )

if st.session_state.get("sil_df") is not None:
    st.dataframe(st.session_state["sil_df"], use_container_width=True)
    st.success(f"Best k by silhouette: {st.session_state['best_k']}")

# Step 3: Cluster + show counts with empty name/desc
st.subheader("Step 3: Choose k and create clusters")

default_k = st.session_state.get("best_k") or k_min
chosen_k = st.slider("Select k", k_min, k_max, default_k, 1)

if st.button("Create clusters"):
    labels = KMeans_cluster_labels(X, chosen_k)

    st.session_state["labels"] = labels
    st.session_state["cluster_labels_table"] = None
    st.session_state["cluster_name_map"] = None

    counts = pd.Series(labels).value_counts().sort_index()
    counts_table = pd.DataFrame({
        "cluster_id": counts.index.astype(int),
        "count": counts.values.astype(int),
        "name": [""] * len(counts),
        "description": [""] * len(counts),
    })

    st.session_state["cluster_counts_table"] = counts_table

if st.session_state["cluster_counts_table"] is not None:
    st.write("Cluster counts (name/description empty for now)")
    st.dataframe(st.session_state["cluster_counts_table"], use_container_width=True)
else:
    st.info("Click 'Create clusters' to generate the clusters")
    st.stop()

# Step 4: Button to call LLM and fill name/description
st.subheader("Step 4: Generate group name + description (LLaMA)")

if st.button("Generate names/descriptions with LLaMA"):
    labels = st.session_state["labels"]
    counts_table = st.session_state["cluster_counts_table"]


    summaries = build_cluster_summary(df_features, labels)

    rows = []
    name_map = {}

    with st.spinner("Calling LLaMA for each cluster..."):
        for cluster_id in counts_table["cluster_id"].tolist():
            summary = summaries[int(cluster_id)]
            name, desc = llama_name_desc_from_summary(summary)
            if not name:
                name = f"cluster_{int(cluster_id)}"
            if desc is None:
                desc = ""

            name_map[int(cluster_id)] = name
            rows.append({
                "cluster_id": int(cluster_id),
                "count": int(counts_table.loc[counts_table["cluster_id"] == cluster_id, "count"].iloc[0]),
                "name": name,
                "description": desc,
            })

    labeled_table = pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)
    st.session_state["cluster_labels_table"] = labeled_table
    st.session_state["cluster_name_map"] = name_map

    st.session_state["cluster_counts_table"] = labeled_table.copy()

if st.session_state["cluster_labels_table"] is not None:
    st.write("Cluster labels (with name + description)")
    st.dataframe(st.session_state["cluster_labels_table"], use_container_width=True)
else:
    st.info("Click 'Generate names/descriptions with LLaMA' to fill Step 4")

# Step 5: Export
st.subheader("Step 5: Export clustered CSV")

labels = st.session_state.get("labels")
if labels is None:
    st.info("Create clusters first (Step 3) to enable export.")
    st.stop()

name_map = st.session_state.get("cluster_name_map") or {}
cluster_names = [name_map.get(int(c), f"cluster_{int(c)}") for c in labels]

df_out = df.copy()
df_out["cluster_name"] = cluster_names

original_name = getattr(uploaded, "name", "input.csv")
out_name = original_name[:-4] + "_clustered.csv" if original_name.lower().endswith(".csv") else original_name + "_clustered.csv"

st.download_button(
    "Download clustered CSV",
    data=df_out.to_csv(index=False).encode("utf-8"),
    file_name=out_name,
    mime="text/csv",
)