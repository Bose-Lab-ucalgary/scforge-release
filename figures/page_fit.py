"""Make a figure's SAVED page exactly one Nature double column wide.

S.save() writes with bbox_inches="tight", so the file is as wide as the ink, not as
wide as the canvas (which can leave it narrower or wider than the 183 mm column).
fit_width() replaces that crop by an explicit one:
exactly `mm` wide, centred on the ink (so left and right margins are equal), and still
tight (plus the same 0.02 in pad) vertically. It does not move or resize anything on
the canvas, so panel content is untouched. Ink wider than the column cannot fit in
183 mm without cropping: by default (strict=True) fit_width() raises AssertionError
naming the overhanging artists; with strict=False it only prints a warning and the
saved page then crops the ink at the column edges.

Call it once, after the last artist is added and before S.save(fig, ...).
"""
from matplotlib.transforms import Bbox

from hnscope_style import scale_text

PAD_IN = 0.02          # the pad S.save() uses


def _ink_overhang(fig, renderer, w_in):
    """Artists whose extent leaves the canvas horizontally: [(x0_mm, x1_mm, what)]."""
    out = []
    for ax in fig.axes:
        for a in ax.get_children():
            if not a.get_visible():
                continue
            try:
                bb = a.get_tightbbox(renderer) if hasattr(a, "get_tightbbox") else a.get_window_extent(renderer)
            except Exception:       # artists that cannot report an extent
                continue
            if bb is None or not (bb.width > 0):
                continue
            x0, x1 = bb.x0 / fig.dpi, bb.x1 / fig.dpi
            if x0 < -0.004 or x1 > w_in + 0.004:
                txt = a.get_text() if hasattr(a, "get_text") else ""
                out.append((x0 * 25.4, x1 * 25.4, f"{type(a).__name__} {txt!r:.40}"))
    return out


def _visible_ink(fig, dpi=200, margin_mm=12.0, thresh=250):
    """Bounding box (inches, figure coordinates) of everything that actually renders.

    fig.get_tightbbox() is not the visible ink: it adds the boxes of invisible or
    padded artists (legend frames, hidden tick labels) and misses some axis labels.
    So the
    figure is rasterised onto a canvas `margin_mm` larger than the page on every side
    (artists that overhang the page still render there) and the non-white pixels are
    measured. Returns (x0, y0, x1, y1) in inches, origin bottom-left of the figure.
    """
    import io
    import numpy as np
    from PIL import Image
    W, H = fig.get_figwidth(), fig.get_figheight()
    m = margin_mm / 25.4
    buf = io.BytesIO()
    orig = type(fig).savefig            # bypass any patched instance attribute
    orig(fig, buf, format="png", dpi=dpi, bbox_inches=Bbox([[-m, -m], [W + m, H + m]]), pad_inches=0)
    buf.seek(0)
    a = np.asarray(Image.open(buf).convert("RGB"))
    ink = (a < thresh).any(axis=2)
    rows, cols = np.where(ink)
    h_px = a.shape[0]
    x0, x1 = cols.min() / dpi - m, (cols.max() + 1) / dpi - m
    y1, y0 = (h_px - rows.min()) / dpi - m, (h_px - (rows.max() + 1)) / dpi - m
    return x0, y0, x1, y1


def fit_width(fig, mm=183.0, strict=True):
    """Crop the saved page to exactly `mm` wide, centred on the VISIBLE ink (pixel-measured,
    see _visible_ink), tight plus PAD_IN vertically."""
    w_in = mm / 25.4
    scale_text(fig)       # bigger text first, so the ink measurement below includes it
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tb = fig.get_tightbbox(r)                       # inches, kept only for the printout
    x0, y0, x1, y1 = _visible_ink(fig)
    ink_mm = (x1 - x0) * 25.4
    canvas_mm = fig.get_figwidth() * 25.4
    print(f"  page_fit: canvas {canvas_mm:.2f} mm, visible ink x {x0 * 25.4:.2f}..{x1 * 25.4:.2f} "
          f"= {ink_mm:.2f} mm wide, {(y1 - y0) * 25.4:.2f} mm high "
          f"(tight bbox said x {tb.x0 * 25.4:.2f}..{tb.x1 * 25.4:.2f})")
    if ink_mm + 2 * PAD_IN * 25.4 > mm + 1e-6:
        msg = (f"visible ink {ink_mm:.2f} mm + pad exceeds the {mm:.0f} mm column; "
               f"overhanging artists: {_ink_overhang(fig, r, fig.get_figwidth())}")
        if strict:
            raise AssertionError(msg)
        print("  page_fit WARNING:", msg)
    cx = (x0 + x1) / 2
    box = Bbox([[cx - w_in / 2, y0 - PAD_IN], [cx + w_in / 2, y1 + PAD_IN]])
    print(f"  page_fit: margins left {(x0 - (cx - w_in / 2)) * 25.4:.2f} mm, "
          f"right {((cx + w_in / 2) - x1) * 25.4:.2f} mm")
    orig = fig.savefig

    def _savefig(*a, **k):
        k["bbox_inches"] = box
        k["pad_inches"] = 0
        return orig(*a, **k)

    fig.savefig = _savefig
    return box
