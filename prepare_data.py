"""Copy the five required data files from the original MNIST ZIP."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


DATA_FILES = (
    "mnist.pkl.gz",
    "train_multi_digit_mini.pkl.gz",
    "train_labels_mini.txt.gz",
    "test_multi_digit_mini.pkl.gz",
    "test_labels_mini.txt.gz",
)
DATA_DIR = Path(__file__).resolve().parent / "Datasets"


def prepare_data(archive_path, destination):
    with ZipFile(archive_path) as archive:
        members = {name: f"mnist/Datasets/{name}" for name in DATA_FILES}
        available = set(archive.namelist())
        missing = [name for name, member in members.items() if member not in available]
        if missing:
            raise ValueError(f"Missing data files in the original ZIP: {', '.join(missing)}")

        destination.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination) as folder:
            staged = []
            for name, member in members.items():
                target = destination / name
                if target.is_file():
                    print(f"Using existing {target}")
                    continue
                if target.exists() or target.is_symlink():
                    raise ValueError(f"Expected a regular file at {target}")
                temporary = Path(folder) / name
                with archive.open(member) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                staged.append((temporary, target))

            for temporary, target in staged:
                temporary.replace(target)
                print(f"Copied {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to the original mnist.zip")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    prepare_data(args.archive, args.data_dir)


if __name__ == "__main__":
    main()
