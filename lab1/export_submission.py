"""Export the reports, model comparison, test predictions and result summary."""

import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "lab1"
DESTINATION = ROOT / "submission"
FILES = ("Lab1_Report.docx", "Lab1_Report.pdf", "comparison.csv", "predictions_test.csv", "results.json")


def main():
    final = json.loads((SOURCE / "final_test.json").read_text())
    selected = json.loads((SOURCE / "selection.json").read_text())
    validation = json.loads((SOURCE / "validation_results.json").read_text())
    legacy_path = SOURCE / "baseline_legacy_reference.json"
    if not legacy_path.exists():
        legacy_path = SOURCE.parent / "baseline.json"
    legacy = json.loads(legacy_path.read_text())
    with (SOURCE / "comparison_validation.csv").open() as stream:
        rows = [dict(row, protocol="official_8_1_1", n_posts=final["n_test"]) for row in csv.DictReader(stream)]
    for name, metrics in (("baseline", final["baseline_same_test"]), (final["model"], final["metrics"])):
        rows.append(dict(protocol="official_8_1_1", model=name, split="test", n_posts=final["n_test"],
                         **metrics, members="", weights=""))
    rows.append(dict(protocol="legacy_80_20_reference", model="baseline", split="test",
                     n_posts=legacy["n_test"], **legacy["results"]["baseline"], members="", weights=""))
    with (SOURCE / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["protocol", "split", "n_posts", "model", "macro_f1", "qwk", "accuracy", "members", "weights"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "author": "Redkin Danil", "split": "split_811.json", "seed": legacy["seed"],
        "training_posts": validation["n_train"], "training_authors": validation["n_train_authors"],
        "validation_posts": validation["n_val"], "test_posts": final["n_test"],
        "selected_model": {"members": selected["members"], "weights": selected["weights"],
                           "parameters": selected["configs"], "selected_on": "validation Macro-F1",
                           "validation": {key: selected[key] for key in ("macro_f1", "qwk", "accuracy")}},
        "test": final["metrics"], "baseline_same_test": final["baseline_same_test"],
        "macro_f1_improvement": final["macro_f1_delta"],
        "improvement_95_ci": final["macro_f1_delta_author_bootstrap_95_ci"],
        "class_f1": final["f1_by_class"], "confusion_matrix": final["confusion_matrix"],
        "legacy_baseline": {"test_posts": legacy["n_test"], **legacy["results"]["baseline"]},
    }
    (SOURCE / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    DESTINATION.mkdir(exist_ok=True)
    for name in FILES:
        shutil.copy2(SOURCE / name, DESTINATION / name)
    print(f"Exported {len(FILES)} files to {DESTINATION}")


if __name__ == "__main__":
    main()
