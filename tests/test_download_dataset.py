import hashlib
import io
from pathlib import Path
from urllib.error import URLError

import pytest

from scripts.download_dataset import download_file


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def record_for(payload: bytes) -> dict:
    return {
        "key": "fixture.csv",
        "size": len(payload),
        "checksum": f"md5:{hashlib.md5(payload).hexdigest()}",
        "links": {"self": "https://example.invalid/fixture.csv"},
    }


def test_download_writes_file_after_size_and_checksum_validation(tmp_path: Path, monkeypatch):
    import scripts.download_dataset as downloader

    payload = b"subjectID,fog\n1,0\n"
    monkeypatch.setattr(downloader, "RAW_DIR", tmp_path)
    monkeypatch.setattr(downloader.urllib.request, "urlopen", lambda *args, **kwargs: Response(payload))

    result = download_file(record_for(payload))

    assert (tmp_path / "fixture.csv").read_bytes() == payload
    assert result["status"] == "downloaded"


def test_corrupt_existing_file_is_replaced_only_with_valid_download(tmp_path: Path, monkeypatch):
    import scripts.download_dataset as downloader

    payload = b"valid"
    (tmp_path / "fixture.csv").write_bytes(b"corrupt")
    monkeypatch.setattr(downloader, "RAW_DIR", tmp_path)
    monkeypatch.setattr(downloader.urllib.request, "urlopen", lambda *args, **kwargs: Response(payload))

    result = download_file(record_for(payload))

    assert result["status"] == "downloaded"
    assert (tmp_path / "fixture.csv").read_bytes() == payload


def test_checksum_mismatch_does_not_publish_partial_file(tmp_path: Path, monkeypatch):
    import scripts.download_dataset as downloader

    monkeypatch.setattr(downloader, "RAW_DIR", tmp_path)
    monkeypatch.setattr(downloader.urllib.request, "urlopen", lambda *args, **kwargs: Response(b"wrong"))
    record = record_for(b"right")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_file(record)

    assert not (tmp_path / "fixture.csv").exists()
    assert not (tmp_path / "fixture.csv.part").exists()
