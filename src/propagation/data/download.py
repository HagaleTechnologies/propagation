"""Atomic archive downloads (PRO-45).

The guarantee: a file under its final name only ever holds a complete
response body. The body streams into a hidden temporary file beside the
destination (`.<name>.<random>.tmp`), which is renamed into place with
`os.replace` only after the last byte is written and synced. Any failure --
an HTTP error status, a dropped connection, a KeyboardInterrupt -- removes
the temporary file and re-raises, so the final name never exists half
written, and a complete file already there is left untouched.

Callers guard their downloads with `if not path.exists()`; this guarantee is
what makes that check correct.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import httpx

_CHUNK_SIZE = 1024 * 1024


def download_atomic(
    url: str,
    dest_path: Path | str,
    client: httpx.Client | None = None,
    *,
    timeout: float = 120.0,
) -> Path:
    """Stream `url` to `dest_path` atomically and return `dest_path`.

    An error status raises httpx.HTTPStatusError before anything touches the
    disk. A client passed in by the caller is left open; one created here is
    closed."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    if client is None:
        client = httpx.Client(timeout=timeout)
    try:
        with client.stream("GET", url, follow_redirects=True) as resp:
            resp.raise_for_status()
            fd, tmp = tempfile.mkstemp(
                prefix=f".{dest_path.name}.", suffix=".tmp", dir=dest_path.parent
            )
            try:
                # fdopen first, so the with block closes the fd on any failure below.
                with os.fdopen(fd, "wb") as fh:
                    # mkstemp creates the file 0600; give it the mode a plain open()
                    # would. os.fchmod is absent on Windows before Python 3.13.
                    if hasattr(os, "fchmod"):
                        umask = os.umask(0)
                        os.umask(umask)
                        os.fchmod(fh.fileno(), 0o666 & ~umask)
                    for chunk in resp.iter_bytes(chunk_size=_CHUNK_SIZE):
                        fh.write(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, dest_path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except FileNotFoundError:
                    pass
                raise
    finally:
        if owns_client:
            client.close()
    return dest_path
