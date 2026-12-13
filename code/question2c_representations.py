
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLOTS = ROOT / "plots"

# Load dataset
df = pd.read_csv(DATA / "16qam_dataset.csv")

# Select 25 dB data
data = df[df["SNR_dB"] == 25].copy()

# Ground-truth symbol labels (used only for evaluation)
truth = data["symbol_id"].to_numpy()

# Feature set 1: Cartesian
X_cartesian = data[["Rx_I", "Rx_Q"]].to_numpy()

# Feature set 2: Polar
X_polar = data[["Amplitude", "Phase"]].to_numpy()

# Feature set 3: Cartesian + Polar
X_combined = data[
    ["Rx_I", "Rx_Q", "Amplitude", "Phase"]
].to_numpy()

# Standardize combined features
scaler = StandardScaler()
X_combined_scaled = scaler.fit_transform(X_combined)

# Cluster purity function
def calculate_purity(cluster_labels, true_labels):

    total_correct = 0

    for cluster in np.unique(cluster_labels):

        members = true_labels[cluster_labels == cluster]

        if len(members) > 0:
            counts = np.bincount(members.astype(int))
            total_correct += np.max(counts)

    return total_correct / len(true_labels)


# Feature representations
representations = {
    "Cartesian": X_cartesian,
    "Polar": X_polar,
    "Combined + Scaled": X_combined_scaled
}

results = []

for name, X in representations.items():

    kmeans = KMeans(
        n_clusters=16,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    cluster_labels = kmeans.fit_predict(X)

    purity = calculate_purity(cluster_labels, truth)

    results.append({
        "Representation": name,
        "Purity": purity
    })

    print(f"{name:20s} | Purity: {purity:.4f}")


# Save numerical results
results_df = pd.DataFrame(results)
results_df.to_csv(
    DATA / "q2c_representation_results.csv",
    index=False
)

# Plot purity comparison
plt.figure(figsize=(8, 5))

plt.bar(
    results_df["Representation"],
    results_df["Purity"]
)

plt.ylabel("Cluster Purity")
plt.xlabel("Feature Representation")
plt.title("K-means Purity for Different Feature Representations")
plt.ylim(0, 1.05)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()

plt.savefig(PLOTS / "Q2c_Representation_Purity.png", dpi=300)
plt.show()

print("\nQ2(c) completed!")
