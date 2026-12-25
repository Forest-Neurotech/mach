"""Test download helpers without network access."""

import hashlib

import pytest

from mach.io import utils

CONTENT = b"0123456789" * 1000
SHA256 = hashlib.sha256(CONTENT).hexdigest()


class FakeResponse:
    def __init__(self, headers: dict[str, str]):
        self.headers = headers

    def raise_for_status(self) -> None:
        pass

    def iter_content(self, chunk_size: int):
        for i in range(0, len(CONTENT), chunk_size):
            yield CONTENT[i : i + chunk_size]


@pytest.mark.parametrize("show_progress", [False, True])
def test_download_without_content_length(tmp_path, monkeypatch, show_progress):
    """A chunked response has no Content-Length; that alone is not a size mismatch."""
    monkeypatch.setattr(utils.requests, "get", lambda *args, **kwargs: FakeResponse({}))

    path = utils.download_file(
        "https://example.invalid/data.bin",
        tmp_path / "data.bin",
        chunk_size=1024,
        expected_size=len(CONTENT),
        expected_hash=SHA256,
        digest=hashlib.sha256,
        show_progress=show_progress,
    )

    assert path.read_bytes() == CONTENT


def test_download_warns_on_reported_size_mismatch(tmp_path, monkeypatch):
    headers = {"content-length": str(len(CONTENT) + 1)}
    monkeypatch.setattr(utils.requests, "get", lambda *args, **kwargs: FakeResponse(headers))

    with pytest.warns(UserWarning, match="Server reports size"):
        utils.download_file(
            "https://example.invalid/data.bin",
            tmp_path / "data.bin",
            expected_size=len(CONTENT),
            show_progress=False,
        )
