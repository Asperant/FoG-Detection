"""Download and checksum the immutable FoG-STAR Zenodo record."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

RECORD_ID = 17838806
RECORD_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
EXPECTED_DOI = "10.5281/zenodo.17838806"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
CHUNK_SIZE = 1024 * 1024


def fetch_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "fog-detection-course-project/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def checksum(path: Path, algorithm: str = "md5") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(file_record: dict) -> dict:
    name = file_record["key"]
    if Path(name).name != name:
        raise ValueError(f"Unexpected file name from Zenodo API: {name!r}")
    target = RAW_DIR / name
    expected_algorithm, expected_digest = file_record["checksum"].split(":", 1)
    if target.exists() and target.stat().st_size == file_record["size"]:
        actual_digest = checksum(target, expected_algorithm)
        if actual_digest == expected_digest:
            return {"name": name, "download_url": file_record["links"]["self"], "size_bytes": target.stat().st_size, "checksum": f"{expected_algorithm}:{actual_digest}", "status": "already_valid"}

    url = file_record.get("links", {}).get("self")
    if not url:
        raise ValueError(f"Zenodo API did not provide a download URL for {name}")
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "fog-detection-course-project/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
            while block := response.read(CHUNK_SIZE):
                output.write(block)
    except (urllib.error.URLError, TimeoutError):
        partial.unlink(missing_ok=True)
        raise

    if partial.stat().st_size != file_record["size"]:
        actual_size = partial.stat().st_size
        partial.unlink(missing_ok=True)
        raise ValueError(f"Size mismatch for {name}: expected {file_record['size']}, got {actual_size}")
    actual_digest = checksum(partial, expected_algorithm)
    if actual_digest != expected_digest:
        partial.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for {name}: expected {expected_digest}, got {actual_digest}")
    partial.replace(target)
    return {"name": name, "download_url": url, "size_bytes": target.stat().st_size, "checksum": f"{expected_algorithm}:{actual_digest}", "status": "downloaded"}


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    record = fetch_json(RECORD_URL)
    if record.get("doi", "").lower() != EXPECTED_DOI.lower():
        raise ValueError(f"Zenodo DOI mismatch: expected {EXPECTED_DOI}, got {record.get('doi')!r}")
    metadata = record.get("metadata", {})
    relations = metadata.get("relations", {}).get("version", [])
    version = metadata.get("version") or (relations[0].get("index") if relations else None)
    files = record.get("files", [])
    if not files:
        raise ValueError("Zenodo record has no files")

    downloaded = [download_file(item) for item in files]
    manifest = {
        "record_id": record["id"],
        "doi": record["doi"],
        "concept_doi": record.get("conceptdoi"),
        "version": version,
        "publication_date": metadata.get("publication_date"),
        "updated": record.get("updated"),
        "title": metadata.get("title"),
        "license": metadata.get("license", {}).get("id"),
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "record_url": record.get("links", {}).get("self_html"),
        "files": downloaded,
    }
    (RAW_DIR / "download_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, urllib.error.URLError, TimeoutError, KeyError) as error:
        print(f"Dataset download failed: {error}", file=sys.stderr)
        raise SystemExit(1)
