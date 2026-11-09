#!/usr/bin/env python3
"""Portable manifest writer for update_manifest.sh (macOS/Linux)."""
import hashlib
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
paths=sorted(p.decode('utf-8') for p in Path(sys.argv[1]).read_bytes().split(b'\0') if p)
with (root/'MANIFEST.sha256').open('w') as stream:
    for name in paths:
        if name=='MANIFEST.sha256':continue
        if '\n' in name or '\\' in name:raise ValueError('unsupported manifest filename')
        stream.write(hashlib.sha256((root/name).read_bytes()).hexdigest()+'  ./'+name+'\n')
