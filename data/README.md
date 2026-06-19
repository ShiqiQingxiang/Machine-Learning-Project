# Data

This directory contains the CIC-IDS2017 machine-learning CSV archive used by the
experiment.

## Included archive

```text
data/raw/MachineLearningCSV.zip
```

The archive is tracked using Git LFS. Run:

```bash
git lfs pull
python scripts/prepare_data.py
```

The extraction script creates:

```text
data/raw/MachineLearningCVE/
```

The extracted files are intentionally ignored by Git because they are generated
from the included archive.

## Expected CSV files

- `Monday-WorkingHours.pcap_ISCX.csv`
- `Tuesday-WorkingHours.pcap_ISCX.csv`
- `Wednesday-workingHours.pcap_ISCX.csv`
- `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`
- `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv`
- `Friday-WorkingHours-Morning.pcap_ISCX.csv`
- `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

## Source and citation

Dataset source:
<https://www.unb.ca/cic/datasets/ids-2017.html>

Recommended citation:

> Sharafaldin, I., Habibi Lashkari, A. and Ghorbani, A.A. (2018).
> Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic
> Characterization. Proceedings of ICISSP 2018, pp. 108-116.
