"""PRO-45: download_atomic only ever puts a complete body under the final name."""

import os

import httpx
import pytest

from propagation.data.download import download_atomic

_MIB = 1024 * 1024
URL = "https://archive.example/a.bin"


class _DroppingStream(httpx.SyncByteStream):
    """Yields `chunks` chunks of 1 MiB, then raises `exc` mid-body."""

    def __init__(self, chunks: int, exc: BaseException):
        self._chunks = chunks
        self._exc = exc

    def __iter__(self):
        for _ in range(self._chunks):
            yield b"x" * _MIB
        raise self._exc


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_download_atomic_writes_the_whole_body_with_the_umask_mode(tmp_path):
    dest = tmp_path / "raw" / "a.bin"
    client = _client(lambda request: httpx.Response(200, content=b"whole body"))
    old = os.umask(0o022)
    try:
        result = download_atomic(URL, dest, client=client)
    finally:
        os.umask(old)
    assert result == dest
    assert dest.read_bytes() == b"whole body"
    assert dest.stat().st_mode & 0o777 == 0o644
    assert [p.name for p in dest.parent.iterdir()] == ["a.bin"]
    assert client.is_closed is False
    client.close()


@pytest.mark.parametrize(
    "exc",
    [httpx.ReadError("drop"), httpx.RemoteProtocolError("peer closed"), KeyboardInterrupt()],
    ids=["read-error", "remote-protocol-error", "keyboard-interrupt"],
)
def test_download_atomic_leaves_nothing_when_the_body_is_cut_short(tmp_path, exc):
    dest = tmp_path / "raw" / "a.bin"
    client = _client(lambda request: httpx.Response(200, stream=_DroppingStream(3, exc)))
    with pytest.raises(type(exc)):
        download_atomic(URL, dest, client=client)
    assert list(dest.parent.iterdir()) == []


@pytest.mark.parametrize("status", [404, 429, 503])
def test_download_atomic_leaves_nothing_on_an_http_error_status(tmp_path, status):
    dest = tmp_path / "raw" / "a.bin"
    client = _client(lambda request: httpx.Response(status, content=b"error page"))
    with pytest.raises(httpx.HTTPStatusError):
        download_atomic(URL, dest, client=client)
    assert list(dest.parent.iterdir()) == []


def test_download_atomic_failure_keeps_an_existing_complete_file(tmp_path):
    dest = tmp_path / "raw" / "a.bin"
    download_atomic(
        URL, dest, client=_client(lambda request: httpx.Response(200, content=b"whole"))
    )
    dropping = _client(
        lambda request: httpx.Response(200, stream=_DroppingStream(2, httpx.ReadError("drop")))
    )
    with pytest.raises(httpx.ReadError):
        download_atomic(URL, dest, client=dropping)
    assert dest.read_bytes() == b"whole"
    assert [p.name for p in dest.parent.iterdir()] == [dest.name]
