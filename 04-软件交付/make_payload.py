"""Compress the complete PyInstaller onedir distribution for the Windows wizard."""
from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("application", type=Path)
    parser.add_argument("payload", type=Path)
    args = parser.parse_args()
    required = ("FieldDiagnosis.exe", "_internal/python312.dll",
                "_internal/models/disease.onnx", "_internal/models/pests.onnx")
    for path in required:
        if not (args.application / path).is_file():
            parser.error(f"Missing onedir file: {path}")
    args.payload.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.payload, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(args.application.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(args.application).as_posix())
    print(f"Payload: {args.payload.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    main()
