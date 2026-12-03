#!/usr/bin/env python3
"""Package a validated sushi-dsv41-loop-v2 adapter release with MIT LICENSE, SHA256SUMS, and training receipts."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

MIT_LICENSE = """MIT License

Copyright (c) {year} {holder}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_release(
    *,
    export_dir: Path,
    out_dir: Path,
    holder: str = "Scott Jordan / Spaceship Creative",
    receipts: Sequence[Path] = (),
) -> Path:
    if not (export_dir / "loop.json").is_file():
        raise FileNotFoundError(f"{export_dir}: missing loop.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dst = out_dir / "adapter"
    if adapter_dst.exists():
        shutil.rmtree(adapter_dst)
    shutil.copytree(export_dir, adapter_dst)

    receipts_dst = out_dir / "receipts"
    receipts_dst.mkdir(parents=True, exist_ok=True)
    for rp in receipts:
        if rp.is_file():
            shutil.copy2(rp, receipts_dst / rp.name)

    year = datetime.now(timezone.utc).year
    (out_dir / "LICENSE").write_text(MIT_LICENSE.format(year=year, holder=holder), encoding="utf-8")

    # Write deterministic SHA256SUMS for every file in adapter/ and receipts/
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            rel = p.relative_to(out_dir).as_posix()
            lines.append(f"{_sha256(p)}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_dir


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Package a sushi-dsv41-loop-v2 adapter release with MIT LICENSE + SHA256SUMS.")
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--holder", type=str, default="Scott Jordan / Spaceship Creative")
    ap.add_argument("--receipt", type=Path, action="append", default=[])
    args = ap.parse_args(argv)
    out = package_release(
        export_dir=args.export_dir,
        out_dir=args.out_dir,
        holder=args.holder,
        receipts=args.receipt,
    )
    print(f"Packaged release bundle at {out} ({len((out / 'SHA256SUMS').read_text().splitlines())} hashed files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
