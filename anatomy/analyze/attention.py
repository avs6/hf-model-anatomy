from __future__ import annotations
from anatomy.normalize.canonical import CanonicalModelSpec

def attention_type(spec: CanonicalModelSpec) -> str:
    hq = int(spec.heads_q or 0)
    hk = int(spec.heads_kv or 0)
    if hq <= 0 or hk <= 0:
        return "Unknown"
    if hk == hq:
        return "MHA"
    if hk == 1:
        return "MQA"
    return "GQA"
