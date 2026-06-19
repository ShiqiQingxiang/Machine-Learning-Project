# CIC-IDS2017 Binary Intrusion Detection

This repository contains a reproducible binary intrusion-detection experiment
for the CIC-IDS2017 dataset. It compares Logistic Regression with Random Forest
using CICFlowMeter flow features.

The experiment uses:

- Monday-to-Thursday traffic for model development.
- A stratified 70/15/15 training, validation, and random-test split.
- All Friday traffic as a temporal and attack-family hold-out.
- Precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate, confusion
  matrices, and execution time.

## Main results

| Model | Evaluation | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | Random test | 0.9647 | 0.9861 | 0.9753 | 0.9955 |
| Random Forest | Random test | 0.9994 | 0.9995 | 0.9995 | 1.0000 |
| Logistic Regression | Friday temporal | 0.8937 | 0.4498 | 0.5984 | 0.7269 |
| Random Forest | Friday temporal | 0.9938 | 0.0990 | 0.1800 | 0.8126 |

Random Forest performs almost perfectly on the random test but transfers poorly
to Friday traffic. Logistic Regression is retained as the final model because it
provides substantially higher Friday recall and F1 with lower computational cost.

## Repository structure

```text
cicids2017_coursework/
|-- README.md
|-- requirements.txt
|-- CITATION.cff
|-- notebooks/
|   `-- CICIDS2017_Intrusion_Detection.ipynb
|-- src/
|   |-- data_pipeline.py
|   |-- evaluation.py
|   `-- experiment.py
|-- scripts/
|   |-- prepare_data.py
|   |-- run_experiment.py
|   `-- predict.py
|-- data/
|   |-- README.md
|   `-- raw/
|       `-- MachineLearningCSV.zip
|-- models/
|-- results/
|   |-- figures/
|   `-- tables/
|-- .gitattributes
`-- .gitignore
```

The Notebook is self-contained for coursework review. The `src/` package and
command-line scripts provide the same workflow in a modular form.

## Data and Git LFS

`data/raw/MachineLearningCSV.zip` is tracked with Git Large File Storage because
it is larger than GitHub's normal per-file limit.

Install Git LFS before cloning:

```bash
git lfs install
git clone <repository-url>
cd cicids2017_coursework
git lfs pull
```

If the repository is downloaded using GitHub's **Download ZIP** option, the
repository owner must enable inclusion of Git LFS objects in source archives.
Cloning with Git LFS is the recommended method.

Dataset source:

- Canadian Institute for Cybersecurity, CIC-IDS2017:
  <https://www.unb.ca/cic/datasets/ids-2017.html>
- Sharafaldin, I., Habibi Lashkari, A. and Ghorbani, A.A. (2018),
  “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic
  Characterization”, ICISSP 2018.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Prepare the data

Extract the LFS-tracked archive:

```bash
python scripts/prepare_data.py
```

This creates:

```text
data/raw/MachineLearningCVE/
```

The extracted CSV files and generated development sample are ignored by Git
because they can be reproduced from `MachineLearningCSV.zip`.

## Run the Notebook

```bash
jupyter notebook notebooks/CICIDS2017_Intrusion_Detection.ipynb
```

The Notebook automatically searches for:

```text
data/raw/MachineLearningCVE/
```

It can also use another location through the `CICIDS2017_DATA_DIR` environment
variable.

The Notebook:

1. Profiles all eight CSV files.
2. Builds a reproducible balanced 500,000-row development sample.
3. Trains both classifiers.
4. Selects probability thresholds on validation data.
5. Evaluates random and Friday temporal test sets.
6. Generates plots and saves model artefacts locally.

Approximate execution time depends on the computer; the reference run completed
in approximately seven minutes.

## Run the modular experiment

After preparing the data:

```bash
python scripts/run_experiment.py
```

An alternative data directory can be supplied:

```bash
python scripts/run_experiment.py --data-dir "path/to/MachineLearningCVE"
```

## Load the saved model

```bash
python scripts/predict.py \
  --model models/final_model.joblib \
  --input "path/to/flows.csv" \
  --output "predictions.csv"
```

The prediction script applies the same preprocessing pipeline and uses the
validation-selected probability threshold stored in `models/model_metadata.json`.

## Reproducibility notes

- Random seed: `42`.
- Development sample: 250,000 benign and 250,000 malicious flows.
- Final feature count: 69.
- Constant features and duplicated `Fwd Header Length.1` are removed.
- Infinite values are converted to missing values.
- Median imputation and scaling are fitted only on training data.
- Friday data is not used for model fitting or threshold selection.
