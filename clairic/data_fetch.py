"""Sample: Register source invoices_v1 with hash and license, and reject empty license."""
import csv
import hashlib
from pathlib import Path


def sha256_file(path):
    # Sample: Hash sample file bytes. Return lowercase hex digest string.
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def require_license(record):
    # Sample: Pass source invoices_v1 with empty license. Raise ValueError LICENSE_MISSING: invoices_v1.
    source_id = str(record.get("source_id", "")).strip() or "unknown"
    license_name = str(record.get("license", "")).strip()
    if not license_name:
        raise ValueError(f"LICENSE_MISSING: {source_id}")
    return dict(record, source_id=source_id, license=license_name)


def record_source_csv(csv_path, records):
    # Sample: Write 1 verified source row to data_sources.csv with source_id, license, sha256, and terms_date.
    fieldnames = ["source_id", "uri", "license", "sha256", "terms_version", "terms_date"]
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validated = [require_license(row) for row in records]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in validated:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    return len(validated)
