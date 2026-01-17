from __future__ import annotations

from anatomy.hf.range_fetch import range_get
from anatomy.parse.safetensors_header import parse_safetensors_header, SafetensorsHeader


def fetch_safetensors_header(repo_id: str, filename: str, revision: str = "main") -> SafetensorsHeader:
    # Read first 8 bytes to get header length
    first8 = range_get(repo_id, filename, revision=revision, start=0, end=7)
    header_len = int.from_bytes(first8, byteorder="little", signed=False)

    # Read the entire header region (8 + header_len bytes)
    blob = range_get(repo_id, filename, revision=revision, start=0, end=8 + header_len - 1)
    return parse_safetensors_header(blob)
