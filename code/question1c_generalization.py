
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLOTS = ROOT / "plots"

# 1. Load dataset
df = pd.read_csv(DATA / "los_nlos_features.csv")

features = [
    "Kurtosis",
    "Skewness",
    "Rising_Time",
    "RMS_Delay_Spread",
    "Rician_K_Factor"
]

snr_values = sorted(df["snr_db"].unique())

# 2. Select only 25 dB data for training
train_data = df[df["snr_db"] == 25]

X_train = train_data[features]
y_train = train_data["label"]

# 80/20 split of the 25 dB dataset
X_train, X_25_test, y_train, y_25_test = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# 3. Train ONE model using 25 dB training data
model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=1)
)

model.fit(X_train, y_train)

# 4. Test this same model at every SNR
fixed_results = []

for snr in snr_values:

    snr_data = df[df["snr_db"] == snr]

    # Use the same test split as Question 1(b)
    _, X_test, _, y_test = train_test_split(
        snr_data[features],
        snr_data["label"],
        test_size=0.20,
        random_state=42,
        stratify=snr_data["label"]
    )

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    fixed_results.append({
        "SNR": snr,
        "Accuracy": accuracy
    })

    print(
        f"Test SNR: {snr:2d} dB | "
        f"Fixed 25 dB Model Accuracy: {accuracy * 100:.2f}%"
    )

fixed_df = pd.DataFrame(fixed_results)

fixed_df.to_csv(DATA / "q1c_fixed_model_results.csv", index=False)

# 5. Load adaptive results from Question 1(b)
adaptive_df = pd.read_csv(DATA / "q1b_svm_results.csv")

adaptive_df = adaptive_df[
    adaptive_df["Feature"] == "All Five Features"
]

# 6. Plot comparison
plt.figure(figsize=(10, 6))

plt.plot(
    adaptive_df["SNR"],
    adaptive_df["Accuracy"] * 100,
    marker="o",
    linewidth=2,
    label="Adaptive SVM (trained at each SNR)"
)

plt.plot(
    fixed_df["SNR"],
    fixed_df["Accuracy"] * 100,
    marker="s",
    linewidth=2,
    label="Fixed SVM (trained only at 25 dB)"
)

plt.xlabel("Testing SNR (dB)")
plt.ylabel("Classification Accuracy (%)")
plt.title("Generalization Performance of SVM")
plt.xticks(snr_values)
plt.ylim(0, 105)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

plt.savefig(PLOTS / "Q1c_SVM_Generalization.png", dpi=300)
plt.show()

print("\nQuestion 1(c) completed!")
print("Results saved to q1c_fixed_model_results.csv")
print("Plot saved to Q1c_SVM_Generalization.png")
