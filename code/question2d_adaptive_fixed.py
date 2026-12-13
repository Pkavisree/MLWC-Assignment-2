
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLOTS = ROOT / "plots"

# Load dataset
df = pd.read_csv(DATA / "16qam_dataset.csv")

snr_values = sorted(df["SNR_dB"].unique())

# Purity calculation
def calculate_purity(cluster_labels, true_labels):

    total_correct = 0

    for cluster in np.unique(cluster_labels):

        members = true_labels[cluster_labels == cluster]

        if len(members) > 0:
            counts = np.bincount(members.astype(int))
            total_correct += np.max(counts)

    return total_correct / len(true_labels)


# K-means function
def train_kmeans(X):

    model = KMeans(
        n_clusters=16,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    model.fit(X)

    return model


# 1. Train fixed template using 25 dB data
data_25 = df[df["SNR_dB"] == 25]

X_25 = data_25[["Rx_I", "Rx_Q"]].to_numpy()

fixed_model = train_kmeans(X_25)

fixed_centroids = fixed_model.cluster_centers_

adaptive_results = []
fixed_results = []

# 2. Test at every SNR
for snr in snr_values:

    data = df[df["SNR_dB"] == snr]

    X = data[["Rx_I", "Rx_Q"]].to_numpy()
    truth = data["symbol_id"].to_numpy()

    # Strategy 1: Adaptive K-means
    adaptive_model = train_kmeans(X)

    adaptive_labels = adaptive_model.labels_

    adaptive_purity = calculate_purity(
        adaptive_labels,
        truth
    )

    # Strategy 2: Fixed 25 dB centroids
    distances = np.sum(
        (X[:, None, :] - fixed_centroids[None, :, :])**2,
        axis=2
    )

    fixed_labels = np.argmin(distances, axis=1)

    fixed_purity = calculate_purity(
        fixed_labels,
        truth
    )

    adaptive_results.append(adaptive_purity)
    fixed_results.append(fixed_purity)

    print(
        f"SNR: {snr:2d} dB | "
        f"Adaptive: {adaptive_purity:.4f} | "
        f"Fixed: {fixed_purity:.4f}"
    )


# 3. Save results
results_df = pd.DataFrame({
    "SNR": snr_values,
    "Adaptive_Purity": adaptive_results,
    "Fixed_Purity": fixed_results
})

results_df.to_csv(
    DATA / "q2d_adaptive_fixed_results.csv",
    index=False
)


# 4. Plot comparison
plt.figure(figsize=(9, 6))

plt.plot(
    snr_values,
    np.array(adaptive_results) * 100,
    marker="o",
    linewidth=2,
    label="Adaptive K-means"
)

plt.plot(
    snr_values,
    np.array(fixed_results) * 100,
    marker="s",
    linewidth=2,
    label="Fixed 25 dB Template"
)

plt.xlabel("SNR (dB)")
plt.ylabel("Cluster Purity (%)")
plt.title("Adaptive vs Fixed-Template K-means")
plt.xticks(snr_values)
plt.ylim(0, 105)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

plt.savefig(PLOTS / "Q2d_Adaptive_vs_Fixed.png", dpi=300)
plt.show()

print("\nQ2(d) completed!")
