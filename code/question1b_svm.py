
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLOTS = ROOT / "plots"

# 1. Load extracted features
df = pd.read_csv(DATA / "los_nlos_features.csv")

# 2. Define the five features
features = [
    "Kurtosis",
    "Skewness",
    "Rising_Time",
    "RMS_Delay_Spread",
    "Rician_K_Factor"
]

# 3. Define six experiments
experiments = {
    "Kurtosis": ["Kurtosis"],
    "Skewness": ["Skewness"],
    "Rising Time": ["Rising_Time"],
    "RMS Delay Spread": ["RMS_Delay_Spread"],
    "Rician K-Factor": ["Rician_K_Factor"],
    "All Five Features": features
}

snr_values = sorted(df["snr_db"].unique())

results = []

# 4. Train and test separately at each SNR
for snr in snr_values:

    snr_data = df[df["snr_db"] == snr]

    y = snr_data["label"]

    for experiment_name, selected_features in experiments.items():

        X = snr_data[selected_features]

        # 80% training, 20% testing
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        # Standardize features and train RBF SVM
        model = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1)
        )

        model.fit(X_train, y_train)

        # Predict test labels
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        results.append({
            "SNR": snr,
            "Feature": experiment_name,
            "Accuracy": accuracy
        })

        print(
            f"SNR: {snr:2d} dB | "
            f"{experiment_name:20s} | "
            f"Accuracy: {accuracy * 100:.2f}%"
        )

# 5. Save results
results_df = pd.DataFrame(results)
results_df.to_csv(DATA / "q1b_svm_results.csv", index=False)

# 6. Plot accuracy versus SNR
plt.figure(figsize=(10, 6))

for experiment_name in experiments:

    subset = results_df[
        results_df["Feature"] == experiment_name
    ]

    plt.plot(
        subset["SNR"],
        subset["Accuracy"] * 100,
        marker="o",
        linewidth=2,
        label=experiment_name
    )

plt.xlabel("SNR (dB)")
plt.ylabel("Classification Accuracy (%)")
plt.title("LOS/NLOS Classification Accuracy using RBF SVM")
plt.xticks(snr_values)
plt.ylim(0, 105)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

plt.savefig(PLOTS / "Q1b_SVM_Accuracy.png", dpi=300)
plt.show()

print("\nQuestion 1(b) completed!")
print("Results saved to q1b_svm_results.csv")
print("Plot saved to Q1b_SVM_Accuracy.png")
