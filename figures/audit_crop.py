"""Crop Figure 3 into per-panel PNGs at readable zoom, for visual audit.

    python figures/audit_crop.py [panel ...]       reads $HNSCOPE_OUT_DIR/Figure3_atlas.png,
                                                   writes $HNSCOPE_OUT_DIR/_crop/p<panel>.png

Rects are figure-fraction (left, bottom, right, top), matching the GridSpec /
MM_* / RECT_* constants in fig3_atlas.py.
"""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S

# Panel letters follow citation order: a | b / c | d | e / f | g. Boxes are the MM_*
# millimetre boxes of fig3_atlas.py (183 x 222 mm canvas) plus ~2-3 mm of margin,
# as (left, bottom, right, top) fractions of the canvas.
PANELS = {
    "a":  (0.000, 0.640, 0.519, 1.000),   # mm x 0-95,   y 0-80
    "b":  (0.497, 0.631, 1.000, 1.000),   # mm x 91-183, y 0-82
    "c":  (0.000, 0.315, 0.361, 0.631),   # mm x 0-66,   y 82-152
    "d":  (0.317, 0.324, 0.678, 0.631),   # mm x 58-124, y 82-150
    "e":  (0.656, 0.378, 1.000, 0.631),   # mm x 120-183, y 82-138
    "f":  (0.000, 0.000, 0.481, 0.342),   # mm x 0-88,   y 146-222
    "g":  (0.470, 0.000, 1.000, 0.342),   # mm x 86-183, y 146-222
}
out_root = S.out_dir()
im = Image.open(out_root / "Figure3_atlas.png")
W, H = im.size
dest = out_root / "_crop"
dest.mkdir(exist_ok=True)
for k in (sys.argv[1:] or PANELS):
    l, b, r, t = PANELS[k]
    c = im.crop((int(l * W), int((1 - t) * H), int(r * W), int((1 - b) * H)))
    c.thumbnail((1000, 1000))
    c.save(dest / f"p{k}.png")
    print(k, c.size)
