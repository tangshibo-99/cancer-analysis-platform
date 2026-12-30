import argparse
import tempfile
from datetime import datetime
from pathlib import Path

from .data import load


def main():
    parser = argparse.ArgumentParser(
        prog="tumorml", description="CancerSEEK · public research dataset only"
    )
    parser.add_argument("--archive", type=Path, default=Path("data/cancerseek.zip"))
    parser.add_argument(
        "--download", action="store_true", help="Fetch the pinned Zenodo file if absent"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts") / datetime.now().strftime("run-%Y%m%d-%H%M%S"),
    )
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists. Choose a fresh --out directory.")
    from .study import run

    cohort = load(args.archive, args.download)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        output = Path(temp) / "run"
        output.mkdir()
        run(cohort, output, args.seed)
        output.rename(args.out)
    print("Report:", (args.out / "report.html").resolve())


if __name__ == "__main__":
    main()
