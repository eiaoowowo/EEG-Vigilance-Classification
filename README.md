# EEG Microstate and Band-Power Analysis Code
This repository contains code only.Raw or preprocessed EEG data, derived feature tables, subject-level outputs, and subject ID mapping files are not included because of privacy and ethical restrictions associated with human participant recordings.

## Repository Contents

| File | Description |
|---|---|
| `microstate_analysis.m` | MATLAB/EEGLAB script for microstate segmentation, back-fitting, smoothing, and microstate statistics. |
| `band_power.m` | MATLAB/EEGLAB script for computing delta, theta, alpha, and beta band power from `.set` files. |
| `loso_ablation.py` | Python script for LOSO feature-set and module ablation experiments. |
| `README.md` | This file. |

## Data Availability and Privacy

The EEG data are not publicly available due to privacy and ethical restrictions associated with human participant recordings. The data may be available from the corresponding author upon reasonable request and with approval from the ethics committee.

Recommended `.gitignore`:

```gitignore
data/
output/
*.set
*.fdt
*.mat
*.xlsx
*.csv
*.log
*.json
```

## Requirements

### MATLAB scripts

- MATLAB
- EEGLAB on the MATLAB path
- Microstate toolbox providing `pop_micro_selectdata`, `pop_micro_segment`, `pop_micro_selectNmicro`, `pop_micro_import_proto`, `pop_micro_fit`, `pop_micro_smooth`, `pop_micro_stats`, `MicroPlotTopo`, and `MicroPlotSegments`
- Signal Processing Toolbox for `pwelch`

### Python script

- Python 3.9 or later
- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `scipy` (optional; used for Wilcoxon signed-rank tests)

Example installation:

```bash
pip install numpy pandas matplotlib scikit-learn scipy
```

## 1. Microstate Analysis

Script: `microstate_analysis.m`

### Input

A local folder containing preprocessed EEGLAB `.set` files, one file per subject. File names should be anonymized, for example:

```text
data/
  sub-001.set
  sub-002.set
  ...
```

### Configuration

Set the environment variable `EEG_DATA_DIR` to the folder containing the `.set` files.

Windows PowerShell:

```powershell
$env:EEG_DATA_DIR = "D:\path\to\your\data"
matlab -batch "microstate_analysis"
```

Linux/macOS:

```bash
export EEG_DATA_DIR=/path/to/your/data
matlab -batch "microstate_analysis"
```

If `EEG_DATA_DIR` is not set, the script uses `./data`.

### Main Steps

1. Load all `.set` files.
2. Select spontaneous EEG data for microstate analysis.
3. Perform microstate segmentation with `modkmeans` for 3–6 microstates.
4. Plot prototype topographies and select the active number of microstates.
5. Import prototypes and back-fit microstates on each subject.
6. Temporally smooth microstate labels.
7. Compute microstate statistics, including GEV, occurrence, duration, coverage, transition probabilities, and label sequences.

### Output

Results are stored in MATLAB workspace variables, including:

- `GEV`
- `Occurence`
- `Duration`
- `Coverage`
- `TP`
- `sequence`
- `Common_index`
- `all_sequence`

The script also generates microstate topography and segmentation figures. Save workspace variables separately if needed; do not upload subject-level outputs.

## 2. Band-Power Calculation

Script: `band_power.m`

### Input

A local folder containing preprocessed EEGLAB `.set` files. The script searches recursively for `.set` files.

### Configuration

Set the following environment variables:

- `EEG_DATA_DIR`: folder containing `.set` files
- `EEG_OUTPUT_DIR`: folder for output CSV files

Windows PowerShell:

```powershell
$env:EEG_DATA_DIR = "D:\path\to\your\data"
$env:EEG_OUTPUT_DIR = "D:\path\to\your\output"
matlab -batch "band_power"
```

Linux/macOS:

```bash
export EEG_DATA_DIR=/path/to/your/data
export EEG_OUTPUT_DIR=/path/to/your/output
matlab -batch "band_power"
```

If `EEG_DATA_DIR` is not set, the script uses `./data`. If `EEG_OUTPUT_DIR` is not set, the output is written to the current working directory.

### Frequency Bands

| Band | Range |
|---|---|
| Delta | 0.5–4 Hz |
| Theta | 4–8 Hz |
| Alpha | 8–13 Hz |
| Beta | 13–30 Hz |

### Method

Power spectral density is estimated with `pwelch` using a 2-s Hanning window and 50% overlap. PSD is averaged across channels, and mean power density is computed for each frequency band.

### Output

`band_power.csv` with columns:

```text
subject, delta, theta, alpha, beta
```

Subject identifiers are anonymized as `sub-001`, `sub-002`, and so on. Do not upload the output CSV if it contains subject-level information.

## 3. LOSO Ablation Experiments

Script: `loso_ablation.py`

### Input

An Excel file containing one row per 60-s segment. The file must include:

- a subject column
- a label column
- numeric feature columns

The Excel file is not included in this repository.

### Configuration

Use the `--data` argument or the `EEG_FEATURE_XLSX` environment variable to specify the Excel file. Use `--sheet` or `EEG_FEATURE_SHEET` to specify the worksheet. If no sheet is specified, the first worksheet is read.

Example:

```bash
python loso_ablation.py --data data/micro1.xlsx --sheet Sheet1 --out output
```

Windows PowerShell:

```powershell
$env:EEG_FEATURE_XLSX = "D:\path\to\micro1.xlsx"
python loso_ablation.py --out "D:\path\to\output"
```

### Experiments

1. **Feature-set ablation:** `MS`, `MS+Power`, `MS+CGR`, `MS+Power+CGR`
2. **Module ablation:** `Baseline`, `+A`, `+B`, `+A+B`

Here, `A` denotes statistical attention and `B` denotes the Parrot optimizer.

### Validation and Preprocessing

- Leave-one-subject-out validation
- Macro-averaged Accuracy, Precision, Recall, and F1-score
- Per-subject z-score standardization using unlabelled data (`--subject-norm per-subject`)
- Inner group cross-validation for hyperparameter tuning
- Subject IDs are anonymized before outputs are written

### Output

The script creates a timestamped output directory, for example:

```text
output/
  ablation_YYYYMMDD_HHMMSS/
    table_feature_ablation.csv
    table_feature_ablation.tex
    table_module_ablation.csv
    table_module_ablation.tex
    stats_feature_ablation.csv
    stats_module_ablation.csv
    per_subject_feature.csv
    per_subject_module.csv
    metrics_long.csv
    run_config.json
    figures/
      feature_ablation.png
      module_ablation.png
      confusion_AB.png
```

`run_config.json` stores only basenames for data and output paths. Subject-level CSV files use anonymized IDs.

## Reproducibility Notes

- Keep all original subject ID mapping files privately.
- Do not commit EEG data, Excel feature tables, CSV outputs, logs, or figures generated from participant data.
- The Python script reports subject-level metrics using anonymized IDs only.
- The MATLAB scripts expect local data paths through environment variables to avoid hard-coded institutional paths.
- The Python script performs per-subject standardization using unlabelled feature distributions; this should be described in the manuscript as per-subject standardization using unlabelled data.

## Suggested Data Availability Statement

> The EEG data presented in this study are not publicly available due to privacy and ethical restrictions associated with human participant recordings; these data are available from the corresponding author upon reasonable request and with approval from the ethics committee. The analysis code used in this study is publicly available at https://github.com/your-username/EEG-Vigilance-Classification.

## Contact

For questions about the code, please contact the corresponding author.
