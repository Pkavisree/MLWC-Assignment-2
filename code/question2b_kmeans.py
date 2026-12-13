
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLOTS = ROOT / "plots"

# Load dataset
df = pd.read_csv(DATA / "16qam_dataset.csv")

# Use received I and Q coordinates at 25 dB
data = df[df["SNR_dB"] == 25]

X = data[["Rx_I", "Rx_Q"]].to_numpy()

inertias = []
silhouette_scores = []

# Test K from 2 to 20
K_values = range(2, 21)

for k in K_values:

    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X)

    inertias.append(kmeans.inertia_)

    score = silhouette_score(X, labels)
    silhouette_scores.append(score)

    print(
        f"K = {k:2d} | "
        f"Inertia = {kmeans.inertia_:.2f} | "
        f"Silhouette = {score:.4f}"
    )

# Plot 1: Elbow method
plt.figure(figsize=(8, 5))

plt.plot(
    list(K_values),
    inertias,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for K-means")
plt.xticks(list(K_values))
plt.grid(True)
plt.tight_layout()

plt.savefig(PLOTS / "Q2b_Elbow_Plot.png", dpi=300)
plt.show()

# Plot 2: Silhouette score
plt.figure(figsize=(8, 5))

plt.plot(
    list(K_values),
    silhouette_scores,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score vs Number of Clusters")
plt.xticks(list(K_values))
plt.grid(True)
plt.tight_layout()

plt.savefig(PLOTS / "Q2b_Silhouette_Plot.png", dpi=300)
plt.show()

print("\nK-means model selection completed!")
