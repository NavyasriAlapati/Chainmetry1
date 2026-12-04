"""Check the packaged release against its separate manifest; no third-party dependencies."""
import hashlib
import json
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'reports/round4/release_manifest.json').read_text())
for relative,digest in manifest.items():
    if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=digest:
        raise SystemExit(f'Hash mismatch: {relative}')
print(f'PASS: {len(manifest)} release files matched')
