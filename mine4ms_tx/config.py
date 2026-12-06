"""YAML profile -> plain dict config (`Aim3Config`), with nested dicts (model, train) merged key by key and a fingerprint for resumable runs."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "aim3.yaml"
SCHEME_TASK = {"crossed": "both_crossed", "facility": "new_facility", "resident": "new_resident", "temporal": "new_resident"}
NON_RESULT_KEYS = {"bootstrap_B", "explain_events", "ig_steps", "n_jobs", "net_benefit_thresholds"}   # report-only settings (not in the fingerprint)


class Aim3Config(dict):
    __getattr__ = dict.get

    def path(self, key: str) -> Optional[Path]:
        v = self.get(key)
        if not v:
            return None
        p = Path(v)
        return p if p.is_absolute() else BASE_DIR / p

    def fingerprint(self) -> str:
        d = {k: v for k, v in self.items() if k not in NON_RESULT_KEYS and not k.startswith("_")}
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(profile: str = "full", path: Optional[Path] = None, **overrides) -> Aim3Config:
    raw = yaml.safe_load(Path(path or CONFIG_PATH).read_text())
    if profile not in raw["profiles"]:
        raise KeyError(f"profile {profile!r} not in {sorted(raw['profiles'])}")
    cfg = _merge(raw["common"], raw["profiles"][profile] or {})
    cfg = _merge(cfg, {k: v for k, v in overrides.items() if v is not None})
    cfg.setdefault("allow_synthetic", False)
    cfg["profile"] = profile
    return Aim3Config(cfg)
