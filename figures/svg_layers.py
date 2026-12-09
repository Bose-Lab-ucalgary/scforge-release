"""Restructure a matplotlib SVG into a named, editable layer hierarchy.

Matplotlib already emits one <g> per axes and one per artist, but the ids are
positional noise (``text_47``, ``line2d_9``, ``patch_212``) and the tree is flat
inside each axes. Opening that in Illustrator or Inkscape gives you a correct
drawing and an unusable object list.

This module rewrites the tree into:

    Figure N — <title>
      panel a
        background          axes rectangle
        marks               the data (bars, lines, points, rasterised layers)
        axis-x / axis-y     ticks, tick labels, axis title
        frame               spines
        legend
        annotations         direct labels drawn after the axes
        panel-letter
      panel b
        ...

Panels are marked as Inkscape layers, so Inkscape shows them in the layer
palette by name and Illustrator imports them as named top-level groups. The
sub-groups are plain named <g> elements, which both applications show as a
nested, expandable object tree.

The grouping is derived from matplotlib's *emission order*, which is stable:
an axes writes its background patch first, then its artists, then
``matplotlib.axis_1`` (x) and ``matplotlib.axis_2`` (y), then its spines, then
any text and legends added afterwards. Nothing here guesses from geometry.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

try:  # only ever parses SVG this package just wrote, but no reason to be lax
    from defusedxml.ElementTree import parse as _parse
except ImportError:
    _parse = ET.parse

SVG = "http://www.w3.org/2000/svg"
INK = "http://www.inkscape.org/namespaces/inkscape"
SODI = "http://sodipodi.sourceforge.net/DTD/sodipodi-0.0.dtd"

ET.register_namespace("", SVG)
ET.register_namespace("inkscape", INK)
ET.register_namespace("sodipodi", SODI)

# matplotlib numbers axis groups per *figure*, not per axes -- the second panel
# gets matplotlib.axis_3 / axis_4. Match the family, then take them in order:
# the x axis is always written before the y axis.
_AXIS = re.compile(r"^matplotlib\.axis_\d+$")
_PANEL = re.compile(r"^panel-([a-z])$")


def _g(parent, gid, label=None):
    el = ET.SubElement(parent, f"{{{SVG}}}g")
    el.set("id", gid)
    if label:
        el.set(f"{{{INK}}}label", label)
    return el


def _is(el, prefix):
    return (el.get("id") or "").startswith(prefix)


def _regroup_panel(panel):
    """Rewrite one axes group's flat children into named sub-groups."""
    kids = list(panel)
    for k in kids:
        panel.remove(k)

    # Split on the axis groups, which matplotlib always emits together and
    # always after the artists.
    axes_groups = [k for k in kids if _AXIS.match(k.get("id") or "")]
    ix = [i for i, k in enumerate(kids) if k in axes_groups]
    split = min(ix) if ix else len(kids)

    head, tail = kids[:split], kids[split:]

    background = [k for k in head if _is(k, "patch_")][:1]
    marks = [k for k in head if k not in background]

    buckets = {
        "background": background,
        "marks": marks,
        "axis-x": axes_groups[:1],
        "axis-y": axes_groups[1:2],
        "frame": [k for k in tail if _is(k, "patch_")],
        "legend": [k for k in tail if _is(k, "legend_")],
        "panel-letter": [k for k in tail if k.get("id") == "panel-letter"],
    }
    claimed = {id(k) for group in buckets.values() for k in group}
    buckets["annotations"] = [k for k in tail if id(k) not in claimed]

    # The panel letter is drawn through panel_label(), which may put it in
    # either half depending on draw order.
    for k in list(marks):
        if k.get("id") == "panel-letter":
            marks.remove(k)
            buckets["panel-letter"].append(k)

    order = ["background", "marks", "axis-x", "axis-y", "frame",
             "legend", "annotations", "panel-letter"]
    pid = panel.get("id")
    for name in order:
        members = buckets[name]
        if not members:
            continue
        sub = _g(panel, f"{pid}--{name}", name)
        for k in members:
            sub.append(k)


def relayer(path, title=None):
    """Rewrite ``path`` in place into the named hierarchy. Returns the path."""
    path = Path(path)
    tree = _parse(path)
    root = tree.getroot()
    root.set(f"{{{INK}}}version", "1.0")

    if title:
        t = root.find(f"{{{SVG}}}title")
        if t is None:
            t = ET.Element(f"{{{SVG}}}title")
            root.insert(0, t)
        t.text = title

    figure = root.find(f".//{{{SVG}}}g[@id='figure_1']")
    if figure is None:
        return path, 0
    if title:
        figure.set(f"{{{INK}}}label", title)

    # Collect before rewriting -- _regroup_panel mutates each panel's children,
    # and walking a tree you are reparenting is how you lose panels.
    panels = [(el, m.group(1)) for el in figure.iter(f"{{{SVG}}}g")
              if (m := _PANEL.match(el.get("id") or ""))]

    for el, letter in panels:
        el.set(f"{{{INK}}}groupmode", "layer")
        el.set(f"{{{INK}}}label", f"panel {letter}")
        _regroup_panel(el)
    n = len(panels)

    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path, n
