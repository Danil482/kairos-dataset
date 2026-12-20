"""Bundle the experiment code and final deliverables for course upload."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lab1.export_submission import FILES

ROOT = Path(__file__).resolve().parents[1]


def main():
    sources = sorted((ROOT / "lab1").glob("*.py")) + sorted((ROOT / "kairos").glob("*.py"))
    sources += [ROOT / name for name in (".gitignore", "README.md", "LICENSE", "baseline.py", "evaluate.py",
                "requirements.txt", "requirements-lab1.lock.txt", "requirements-report.txt", "lab1/README.md")]
    files = sources + [ROOT / "submission" / name for name in FILES]
    destination = ROOT / "results" / "lab1" / "Lab1_Submission.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, str(path.relative_to(ROOT)))
    print(f"{destination}: {len(files)} files, {destination.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
