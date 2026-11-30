"""Restore the supplied submission IDs and order after model selection (standard library only)."""
import csv
import json
from pathlib import Path
import sys


def restore(source, destination, mapping):
    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        columns = next(reader)
        values = {row[0]: row[1:] for row in reader}
    rows = mapping["rows"]
    if (columns != mapping["model_columns"] or set(values) != {i for i, _ in rows}
            or len(rows) != len(values) or len(rows) != len({s for _, s in rows})):
        raise ValueError("Submission ID mapping does not match the selected predictions")
    with Path(destination).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(mapping["source_columns"])
        writer.writerows([original, *values[neutral]] for neutral, original in rows)


if __name__ == "__main__":
    mapping = json.loads(Path(__file__).with_name("submission_map.json").read_text(encoding="utf-8"))
    restore(sys.argv[1], sys.argv[2], mapping)
