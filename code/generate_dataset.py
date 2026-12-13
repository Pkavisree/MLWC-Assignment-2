

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Parameters
N_SAMPLES       = 1000
L               = 6
K_DB            = 9.0

MEAN_DELAY_LOS  = 30.0
MEAN_DELAY_NLOS = 100.0
SNR_DB_VALUES   = [0, 5, 10, 15, 20, 25, 30]
np.random.seed(67)


def generate_LOS(n_samples):
   
    K = 10 ** (K_DB / 10)

    channels = np.zeros((n_samples, L), dtype=complex)
    delays   = np.zeros((n_samples, L))

    for i in range(n_samples):

        
        raw_delays  = np.random.exponential(scale=MEAN_DELAY_LOS, size=L)
        raw_delays  = np.sort(raw_delays)
        
        delays[i]   = raw_delays - raw_delays[0]

        
        
        phi = np.random.uniform(0, 2 * np.pi)
        channels[i, 0] = np.sqrt(K / (K + 1)) * np.exp(1j * phi)

        
    
        scatter_delays  = delays[i, 1:]
        decay_weights   = np.exp(-scatter_delays / MEAN_DELAY_LOS)

        
        scatter_powers  = (decay_weights / decay_weights.sum()) / (K + 1)

        
        sigma = np.sqrt(scatter_powers / 2)
        channels[i, 1:] = (np.random.randn(L - 1) + 1j * np.random.randn(L - 1)) * sigma

    return channels, delays


def generate_NLOS(n_samples):
    
    channels = np.zeros((n_samples, L), dtype=complex)
    delays   = np.zeros((n_samples, L))

    for i in range(n_samples):

        
        raw_delays  = np.random.exponential(scale=MEAN_DELAY_NLOS, size=L)
        raw_delays  = np.sort(raw_delays)
        delays[i]   = raw_delays - raw_delays[0]

        
        decay_weights = np.exp(-delays[i] / MEAN_DELAY_NLOS)
        
        tap_powers    = decay_weights / decay_weights.sum()

        
        sigma = np.sqrt(tap_powers / 2)
        channels[i]  = (np.random.randn(L) + 1j * np.random.randn(L)) * sigma

    return channels, delays


def add_noise(channels, snr_db):
   
    snr_lin   = 10 ** (snr_db / 10)
    noise_var = 1.0 / (L * snr_lin)
    sigma_n   = np.sqrt(noise_var / 2)

    noise = (  np.random.randn(*channels.shape)
             + 1j * np.random.randn(*channels.shape)) * sigma_n

    return channels + noise


# Blding and exprt dataset
def build_and_save_csv(filename=DATA / 'los_nlos_dataset.csv'):
   

    print("Generating LOS channels ...")
    los_ch, los_delays = generate_LOS(N_SAMPLES)

    print("Generating NLOS channels ...")
    nlos_ch, nlos_delays = generate_NLOS(N_SAMPLES)

    all_rows = []

    for snr_db in SNR_DB_VALUES:
        print(f"  Adding noise at SNR = {snr_db} dB ...")

        los_noisy  = add_noise(los_ch,  snr_db)
        nlos_noisy = add_noise(nlos_ch, snr_db)

     
        for i in range(N_SAMPLES):
            row = {'snr_db': snr_db, 'label': 1}
            for tap in range(L):
                row[f'h_real_{tap}'] = los_noisy[i, tap].real
                row[f'h_imag_{tap}'] = los_noisy[i, tap].imag
                row[f'tau_{tap}']    = los_delays[i, tap]
            all_rows.append(row)

      
        for i in range(N_SAMPLES):
            row = {'snr_db': snr_db, 'label': -1}
            for tap in range(L):
                row[f'h_real_{tap}'] = nlos_noisy[i, tap].real
                row[f'h_imag_{tap}'] = nlos_noisy[i, tap].imag
                row[f'tau_{tap}']    = nlos_delays[i, tap]
            all_rows.append(row)

    df = pd.DataFrame(all_rows)
    df.to_csv(filename, index=False)

    print(f"\nSaved to {filename}")
    print(f"  Total rows   : {len(df)}")
    print(f"  Columns      : {list(df.columns)}")
    print(f"  Rows per SNR : {len(df) // len(SNR_DB_VALUES)}  "
          f"({N_SAMPLES} LOS + {N_SAMPLES} NLOS)")

    return df




def sanity_check(df):
    
    print("\n--- Sanity Checks (clean channels, SNR = 30 dB) ---")

    snr_30 = df[df['snr_db'] == 30]
    los    = snr_30[snr_30['label'] ==  1]
    nlos   = snr_30[snr_30['label'] == -1]

    
    for name, subset in [('LOS', los), ('NLOS', nlos)]:
        pdp_cols = [f'h_real_{t}' for t in range(L)] + \
                   [f'h_imag_{t}' for t in range(L)]
        total_power = sum(
            subset[f'h_real_{t}']**2 + subset[f'h_imag_{t}']**2
            for t in range(L)
        )
        print(f"  Mean total power  {name} : {total_power.mean():.4f}  (expected ≈ 1.0)")

    
    print(f"\n  Mean tau_0  LOS  : {los['tau_0'].mean():.6f} ns  (expected = 0.0)")
    print(f"  Mean tau_0  NLOS : {nlos['tau_0'].mean():.6f} ns  (expected = 0.0)")

    
    for name, subset in [('LOS', los), ('NLOS', nlos)]:
        pdp = np.array([
            subset[f'h_real_{t}'].values**2 + subset[f'h_imag_{t}'].values**2
            for t in range(L)
        ]).T
        peak        = pdp.max(axis=1)
        total       = pdp.sum(axis=1)
        k_est_db    = 10 * np.log10(peak / (total - peak + 1e-12))
        print(f"  Mean K-factor est {name} : {k_est_db.mean():.2f} dB")

    print(f"  (LOS target K = {K_DB} dB, NLOS target K ≈ 0 dB)\n")


df = build_and_save_csv()

sanity_check(df)

print("Class balance check:")
for snr in SNR_DB_VALUES:
    subset = df[df['snr_db'] == snr]
    n_los  = (subset['label'] ==  1).sum()
    n_nlos = (subset['label'] == -1).sum()
    print(f"  SNR {snr:2d} dB  ->  LOS: {n_los},  NLOS: {n_nlos}")
