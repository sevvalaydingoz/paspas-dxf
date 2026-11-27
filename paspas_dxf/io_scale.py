"""Adim 2: TIFF okuma, fiziksel olcu ve orantili olcek (R01-R04)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import tifffile

MM_PER_INCH = 25.4


class InputError(Exception):
    """Girdi kurallara uymuyor; sistem durur ve raporlar."""


@dataclass
class ImageInfo:
    path: str
    sha256: str
    w_px: int
    h_px: int
    dpi_x: float
    dpi_y: float
    w_mm_exact: float
    h_mm_exact: float
    mat_w_mm: int          # R03: en yakin mm
    mat_h_mm: int


@dataclass
class ScaleInfo:
    border_w: float        # R02: G - 50
    border_h: float
    s: float               # R04: iki eksende ayni olcek
    px_mm: float           # 1 piksel kac mm (olcek oncesi)
    img_w_scaled: float
    img_h_scaled: float
    offset_x: float        # olceklenen goruntunun sinir icindeki sol kenari
    offset_y: float        # olceklenen goruntunun sinir icindeki alt kenari
    extra_x: float
    extra_y: float

    def px_to_mm(self, xy_px):
        """TIFF piksel (y asagi) -> DXF mm (y yukari), sinirin sol-alt kosesi orijin."""
        xy = np.asarray(xy_px, dtype=float)
        x = self.offset_x + xy[..., 0] * self.px_mm * self.s
        y = self.offset_y + (self.img_h_px - xy[..., 1]) * self.px_mm * self.s
        return np.stack([x, y], axis=-1)

    img_h_px: int = 0


def read_tiff(path, cfg):
    try:
        with tifffile.TiffFile(path) as t:
            pg = t.pages[0]
            tags = {k.name: k.value for k in pg.tags.values()}
            arr = pg.asarray()
    except FileNotFoundError:
        raise
    except Exception as e:
        raise InputError(f"TIFF dosyasi okunamadi (bozuk ya da desteklenmeyen bicim): {e}") from e
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise InputError(f"RGB bekleniyordu, bulunan sekil {arr.shape}")
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        raise InputError(f"8 bit/kanal bekleniyordu, bulunan {arr.dtype}")

    def res(tag):
        v = tags.get(tag)
        if v is None:
            return None
        return v[0] / v[1] if isinstance(v, tuple) else float(v)
    dx, dy = res("XResolution"), res("YResolution")
    unit = tags.get("ResolutionUnit")
    unit = int(unit) if unit is not None else None
    if dx is None or dy is None:
        raise InputError("DPI etiketi yok")
    if unit == 3:      # santimetre
        dx, dy = dx * 2.54, dy * 2.54
    exp = cfg["olcu"]["dpi_beklenen"]
    if abs(dx - exp) > 1e-6 or abs(dy - exp) > 1e-6:
        raise InputError(f"DPI {dx}x{dy}; beklenen {exp} (R03)")
    h, w = arr.shape[:2]
    px_mm = MM_PER_INCH / exp
    wmm, hmm = w * px_mm, h * px_mm
    W, H = int(round(wmm)), int(round(hmm))
    lim = cfg["olcu"]["yuvarlama_siniri_px"] * px_mm + 1e-9
    if abs(W - wmm) > lim or abs(H - hmm) > lim:
        raise InputError(f"Fiziksel olcu tam mm'ye yakin degil: {wmm:.2f} x {hmm:.2f} mm (R03)")
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return arr, ImageInfo(str(path), sha, w, h, dx, dy, wmm, hmm, W, H)


def compute_scale(info: ImageInfo, cfg) -> ScaleInfo:
    """K1: olcek iki eksende ayni; tasarim 1:1 sigsa da sinirla birlikte kuculur; ortali."""
    m = cfg["olcu"]["kenar_payi_mm"]
    bw, bh = info.mat_w_mm - m, info.mat_h_mm - m
    px_mm = MM_PER_INCH / info.dpi_x
    s = min(bw / info.w_mm_exact, bh / info.h_mm_exact)
    sw, sh = info.w_mm_exact * s, info.h_mm_exact * s
    ox, oy = (bw - sw) / 2.0, (bh - sh) / 2.0
    si = ScaleInfo(bw, bh, s, px_mm, sw, sh, ox, oy, bw - sw, bh - sh)
    si.img_h_px = info.h_px
    return si
