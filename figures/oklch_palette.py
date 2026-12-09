"""OKLCH -> sRGB hex, for building validated categorical palettes.

Usage: python oklch_palette.py  -> prints the study palette candidates as hex.
"""
import numpy as np


def oklch_to_hex(L, C, h):
    a = C * np.cos(np.deg2rad(h))
    b = C * np.sin(np.deg2rad(h))
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    out = []
    for v in (r, g, bb):
        v = np.clip(v, 0, 1)
        v = 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
        out.append(int(round(np.clip(v, 0, 1) * 255)))
    return "#{:02X}{:02X}{:02X}".format(*out)


def hex_to_oklch(hx):
    hx = hx.lstrip("#")
    rgb = [int(hx[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    r, g, b = lin
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    L = 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s
    a = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
    bb = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    return L, float(np.hypot(a, bb)), float(np.rad2deg(np.arctan2(bb, a)) % 360)


if __name__ == "__main__":
    import sys
    for hx in sys.argv[1:]:
        L, C, h = hex_to_oklch(hx)
        print(f"{hx}  L={L:.3f} C={C:.3f} h={h:.0f}")
