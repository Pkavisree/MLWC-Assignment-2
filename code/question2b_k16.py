
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLOTS = ROOT / "plots"

from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv(DATA / "16qam_dataset.csv")

#  25 dB samples
data = df[df["SNR_dB"] == 25]

X = data[["Rx_I", "Rx_Q"]].to_numpy()

# K=16
kmeans = KMeans(
    n_clusters=16,
    init="k-means++",
    n_init=10,
    random_state=42
)

labels = kmeans.fit_predict(X)
centroids = kmeans.cluster_centers_


plt.figure(figsize=(8, 8))

plt.scatter(
    X[:, 0], X[:, 1],
    c=labels,
    cmap="tab20",
    s=12,
    alpha=0.55,
    label="Received samples"
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=200,
    c="red",
    edgecolors="black",
    linewidths=1.2,
    label="K-means centroids"
)

plt.xlabel("In-phase (I)")
plt.ylabel("Quadrature (Q)")
plt.title("16-QAM Clustering using K-means (K=16) at 25 dB")
plt.axis("equal")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(PLOTS / "Q2b_K16_Clustering.png", dpi=300)
plt.show()

print("Q2(b) completed!")
print("Number of clusters:", len(centroids))
print("Centroids:\n", centroids)
