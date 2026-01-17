from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class GPUProfile:
    name: str
    vram_gib: float
    notes: str = ""


GPU_PROFILES: Dict[str, GPUProfile] = {
    # MVP: keep it simple. H100 has 80GB and 94GB variants in NVIDIA specs.
    "H100 80GB": GPUProfile(name="H100 80GB", vram_gib=80.0, notes="H100 SXM/PCIe common 80GB configs"),
    "H100 94GB": GPUProfile(name="H100 94GB", vram_gib=94.0, notes="Some H100 NVL variants show 94GB"),
    "A100 80GB": GPUProfile(name="A100 80GB", vram_gib=80.0),
    "L40S 48GB": GPUProfile(name="L40S 48GB", vram_gib=48.0),
    "RTX4090 24GB": GPUProfile(name="RTX4090 24GB ", vram_gib=24.0),
}
