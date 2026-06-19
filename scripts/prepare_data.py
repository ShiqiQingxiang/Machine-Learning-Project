from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import BadZipFile, ZipFile


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = PROJECT_DIR / "data" / "raw" / "MachineLearningCSV.zip"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "data" / "raw"
EXPECTED_FILES = {
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract the CIC-IDS2017 MachineLearningCSV archive."
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help=f"Archive path (default: {DEFAULT_ARCHIVE})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Extraction directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Extract even when all expected CSV files already exist.",
    )
    return parser.parse_args()


def validate_archive_members(archive: ZipFile, output_dir: Path) -> None:
    output_root = output_dir.resolve()
    for member in archive.infolist():
        destination = (output_root / member.filename).resolve()
        if destination != output_root and output_root not in destination.parents:
            raise ValueError(f"Unsafe archive member: {member.filename}")


def main() -> None:
    args = parse_args()
    archive_path = args.archive.resolve()
    output_dir = args.output_dir.resolve()
    data_dir = output_dir / "MachineLearningCVE"

    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Archive not found: {archive_path}\n"
            "If the repository uses Git LFS, run `git lfs pull` first."
        )

    existing_files = (
        {path.name for path in data_dir.glob("*.csv")}
        if data_dir.is_dir()
        else set()
    )
    if not args.force and EXPECTED_FILES.issubset(existing_files):
        print(f"Data is already prepared: {data_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with ZipFile(archive_path) as archive:
            validate_archive_members(archive, output_dir)
            archive.extractall(output_dir)
    except BadZipFile as error:
        raise BadZipFile(
            f"{archive_path} is not a valid ZIP archive. "
            "Run `git lfs pull` and try again."
        ) from error

    extracted_files = {path.name for path in data_dir.glob("*.csv")}
    missing = sorted(EXPECTED_FILES - extracted_files)
    if missing:
        raise RuntimeError(
            "Extraction completed, but expected CSV files are missing: "
            + ", ".join(missing)
        )

    print(f"Prepared {len(EXPECTED_FILES)} CSV files in: {data_dir}")


if __name__ == "__main__":
    main()
