# COM 837 — Assignment 2

## Contents
- `code/`: Python scripts for Questions 1 and 2 and the LOS/NLOS dataset generator.
- `data/`: input datasets, extracted features, and result CSVs.
- `plots/`: generated figures, including the combined Q2(b) inertia/silhouette plot.
- `Assignment2_Report.pdf`: report with all required sections, plots, tables, and observations.

## Install dependencies
```bash
pip install numpy pandas matplotlib scikit-learn
```

## Run from the repository root
```bash
python code/generate_dataset.py
python code/question1_features.py
python code/question1b_svm.py
python code/question1c_generalization.py
python code/question2a_16qam.py
python code/question2b_kmeans.py
python code/question2b_k16.py
python code/question2c_representations.py
python code/question2d_adaptive_fixed.py
```

The scripts read input files from `data/`, write result CSVs to `data/`, and save plots to `plots/`. The random seeds and model settings are fixed in the scripts for reproducibility.
