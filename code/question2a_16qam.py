
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLOTS = ROOT / "plots"

# 1. Assignment parameters
np.random.seed(67)

levels = np.array([-3, -1, 1, 3])
snr_values = [0, 5, 10, 15, 20, 25, 30]
samples_per_symbol = 200

# 2. Generate the 16-QAM constellation
constellation = np.array([
    complex(i, q)
    for i in levels
    for q in levels
])

# Normalize average symbol energy to 1
constellation = constellation / np.sqrt(
    np.mean(np.abs(constellation)**2)
)

print("Average constellation energy:",
      np.mean(np.abs(constellation)**2))

# 3. Generate received samples through AWGN
all_data = []

for snr_db in snr_values:

    snr_linear = 10**(snr_db / 10)

    # Complex noise: total noise power = 1/SNR
    noise_std = np.sqrt(1 / (2 * snr_linear))

    for symbol_id, symbol in enumerate(constellation):

        # Generate 200 noisy samples for each symbol
        noise = noise_std * (
            np.random.randn(samples_per_symbol)
            + 1j * np.random.randn(samples_per_symbol)
        )

        received = symbol + noise

        for sample in received:

            # 4. Extract amplitude and phase
            amplitude = np.abs(sample)
            phase = np.angle(sample)

            all_data.append({
                "SNR_dB": snr_db,
                "symbol_id": symbol_id,
                "Tx_I": symbol.real,
                "Tx_Q": symbol.imag,
                "Rx_I": sample.real,
                "Rx_Q": sample.imag,
                "Amplitude": amplitude,
                "Phase": phase
            })

# 5. Save dataset
df = pd.DataFrame(all_data)

df.to_csv(DATA / "16qam_dataset.csv", index=False)

print("\nDataset generated successfully!")
print("Dataset shape:", df.shape)
print(df.head())

# 6. Plot received constellation at 25 dB
subset = df[df["SNR_dB"] == 25]

plt.figure(figsize=(7, 7))

plt.scatter(
    subset["Rx_I"],
    subset["Rx_Q"],
    s=8,
    alpha=0.5
)

plt.xlabel("In-phase (I)")
plt.ylabel("Quadrature (Q)")
plt.title("Received 16-QAM Constellation at 25 dB")
plt.axis("equal")
plt.grid(True)
plt.tight_layout()

plt.savefig(PLOTS / "Q2a_16QAM_Constellation.png", dpi=300)
plt.show()

print("\nQuestion 2(a) completed!")
