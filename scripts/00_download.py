"""Download the sources to data/raw/ as A.csv, B.csv, C.csv and M.csv and record their SHA-256 hashes."""

import hashlib
import io
import urllib.request
import zipfile

from pbc_reliability.config import RAW, SOURCES


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def single_csv(payload: bytes) -> bytes:
    """Kaggle sends a ZIP; read its only CSV without unpacking to disk."""
    if not payload.startswith(b"PK"):
        return payload
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"Expected exactly one CSV, found: {names}")
        return archive.read(names[0])


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, url in SOURCES.items():
        target = RAW / f"{name}.csv"
        if not target.exists():
            target.write_bytes(single_csv(fetch(url)))
        data = target.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        lines.append(f"{digest}  {target.name}")
        print(f"{target.name}: {len(data)} bytes, sha256 {digest[:12]}…")
    (RAW / "SHA256SUMS").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
