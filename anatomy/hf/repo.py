from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple
from urllib.parse import urlparse, parse_qs


HF_HOSTS = {"huggingface.co", "www.huggingface.co"}


@dataclass(frozen=True)
class ModelRef:
    repo_id: str           # "org/model"
    revision: str = "main" # default revision


def parse_model_input(user_input: str) -> ModelRef:
    """
    Accepts:
      - "org/model"
      - "https://huggingface.co/org/model"
      - "https://huggingface.co/org/model/tree/<revision>"
      - optional "?revision=<rev>" query param
    Returns ModelRef(repo_id, revision)
    """
    s = (user_input or "").strip()
    if not s:
        raise ValueError("Empty model input")

    # If it looks like org/model already
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", s):
        return ModelRef(repo_id=s, revision="main")

    # Parse URL
    u = urlparse(s)
    if not u.scheme or not u.netloc:
        raise ValueError("Input must be a Hugging Face model URL or 'org/model'")

    host = u.netloc.lower()
    if host not in HF_HOSTS:
        raise ValueError(f"URL host must be huggingface.co (got {u.netloc})")

    # path examples:
    # /org/model
    # /org/model/tree/rev
    parts = [p for p in u.path.split("/") if p]
    if len(parts) < 2:
        raise ValueError("Could not parse repo_id from URL")

    repo_id = f"{parts[0]}/{parts[1]}"
    revision = "main"

    if len(parts) >= 4 and parts[2] == "tree":
        revision = parts[3]

    qs = parse_qs(u.query or "")
    if "revision" in qs and qs["revision"]:
        revision = qs["revision"][0]

    return ModelRef(repo_id=repo_id, revision=revision)
