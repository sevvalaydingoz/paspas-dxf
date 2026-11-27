"""Ayar ve katalog yukleme. Katalog salt okunur kullanilir (K11)."""
from __future__ import annotations

import copy
import hashlib
from importlib import resources
from pathlib import Path

import yaml

DATA = Path(__file__).parent / "data"
FONT_PATH = DATA / "LiberationSans-Regular.ttf"


def _deep_update(base, upd):
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(override_path=None, overrides=None):
    cfg = yaml.safe_load((DATA / "config.yaml").read_text(encoding="utf-8"))
    if override_path:
        _deep_update(cfg, yaml.safe_load(Path(override_path).read_text(encoding="utf-8")))
    if overrides:
        _deep_update(cfg, overrides)
    return cfg


def catalog_path():
    return DATA / "catalog.yaml"


def catalog_hash():
    return hashlib.sha256(catalog_path().read_bytes()).hexdigest()


def load_catalog():
    """Katalogu okur; kopyasini dondurur (cagiran degistirse bile dosya degismez)."""
    data = yaml.safe_load(catalog_path().read_text(encoding="utf-8"))
    return copy.deepcopy(data)


def load_pending():
    p = DATA / "pending_decisions.yaml"
    if not p.exists():
        return []
    return yaml.safe_load(p.read_text(encoding="utf-8")) or []
