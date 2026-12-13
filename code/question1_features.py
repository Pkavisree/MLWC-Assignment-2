
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Load the generated dataset
df = pd.read_csv(DATA / "los_nlos_dataset.csv")

# Extract the six real and imaginary tap components
real_cols = [f"h_real_{i}" for i in range(6)]
imag_cols = [f"h_imag_{i}" for i in range(6)]
delay_cols = [f"tau_{i}" for i in range(6)]


def extract_features(row):

    # Reconstruct the six complex channel taps
    h = row[real_cols].to_numpy(dtype=float) + 1j * row[imag_cols].to_numpy(dtype=float)

    # Extract tap delays
    tau = row[delay_cols].to_numpy(dtype=float)

    # Calculate received power of each tap
    power = np.abs(h) ** 2

    # Mean power
    mean_power = np.mean(power)

    # Central moments
    centered = power - mean_power
    variance = np.mean(centered ** 2)

    # 1. Kurtosis (Pearson definition)
    kurtosis = np.mean(centered ** 4) / variance**2 if variance > 0 else 0

    # 2. Skewness
    skewness = np.mean(centered ** 3) / variance**1.5 if variance > 0 else 0

    # Index of the strongest tap
    strongest_index = np.argmax(power)

    # 3. Rising time
    rising_time = tau[strongest_index] - np.min(tau)

    # 4. RMS delay spread
    mean_delay = np.sum(power * tau) / np.sum(power)

    rms_delay = np.sqrt(
        np.sum(power * (tau - mean_delay)**2) / np.sum(power)
    ) if np.sum(power) > 0 else 0

    # 5. Empirical Rician K-factor
    scattered_power = np.sum(power) - power[strongest_index]

    if scattered_power > 0 and power[strongest_index] > 0:
        k_factor = 10 * np.log10(
            power[strongest_index] / scattered_power
        )
    else:
        k_factor = 0

    return pd.Series({
        "Kurtosis": kurtosis,
        "Skewness": skewness,
        "Rising_Time": rising_time,
        "RMS_Delay_Spread": rms_delay,
        "Rician_K_Factor": k_factor
    })


# Extract features for every channel realization
features = df.apply(extract_features, axis=1)

# Append the five features to the original dataframe
df = pd.concat([df, features], axis=1)

# Save the feature-enriched dataset
df.to_csv(DATA / "los_nlos_features.csv", index=False)

print("Feature extraction completed!")
print(df.head())

print("\nFeature statistics:")
print(df[[
    "Kurtosis",
    "Skewness",
    "Rising_Time",
    "RMS_Delay_Spread",
    "Rician_K_Factor"
]].describe())
