import importlib.util
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / "scforge" / "config.py"


def _load_config():
    spec = importlib.util.spec_from_file_location("scforge_config", CONFIG)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_fine_marker_has_coarse_entry():
    """Every HNSCC_MARKERS key maps to a coarse bucket."""
    cfg = _load_config()
    fine = set(cfg.HNSCC_MARKERS.keys())
    coarse_keys = set(cfg.COARSE_CELL_TYPES.keys())
    missing = fine - coarse_keys
    assert not missing, f"fine labels missing from COARSE_CELL_TYPES: {sorted(missing)}"
    assert cfg.COARSE_CELL_TYPES["Epithelial_Tumor"] == "Epithelial"


def test_coarse_map_has_no_orphan_keys():
    """COARSE_CELL_TYPES keys only labels that exist as a marker set."""
    cfg = _load_config()
    orphans = set(cfg.COARSE_CELL_TYPES.keys()) - set(cfg.HNSCC_MARKERS.keys())
    assert not orphans, f"COARSE_CELL_TYPES has orphan keys: {sorted(orphans)}"


def test_no_inflammatory_state_label_in_marker_sets():
    """A pure IL1B/CXCL8/S100A8/9/12 set is not a HNSCC_MARKERS lineage entry; a
    myeloid lineage set carries >=1 canonical lineage anchor."""
    cfg = _load_config()
    INFLAMMATORY_ONLY = {"IL1B", "CXCL8", "S100A8", "S100A9", "S100A12"}
    for name, genes in cfg.HNSCC_MARKERS.items():
        gs = set(genes)
        if gs and gs.issubset(INFLAMMATORY_ONLY):
            raise AssertionError(
                f"HNSCC_MARKERS['{name}']={genes} is a pure inflammatory STATE "
                f"signature with no lineage anchor; move it to STATE_SIGNATURES."
            )
    assert "IL1B_Myeloid" not in cfg.HNSCC_MARKERS, (
        "IL1B_Myeloid (lineage-free alarmin set) must be removed/renamed"
    )


def test_no_gene_duplicated_across_marker_sets():
    """A defining gene does not appear in >1 lineage set."""
    cfg = _load_config()
    from collections import Counter
    c = Counter(g for genes in cfg.HNSCC_MARKERS.values() for g in genes)
    dups = {g: n for g, n in c.items() if n > 1}
    assert not dups, f"genes duplicated across marker sets: {dups}"


def test_celltypist_coarse_map_is_idempotent():
    """obs['celltypist_label'] stores already-coarse tokens for non-immune cells;
    CELLTYPIST_COARSE_MAP round-trips coarse class names."""
    cfg = _load_config()
    coarse_classes = set(cfg.COARSE_CELL_TYPES.values())
    for c in coarse_classes:
        assert cfg.CELLTYPIST_COARSE_MAP.get(c) == c, (
            f"coarse token '{c}' not self-mapped in CELLTYPIST_COARSE_MAP -> "
            f"already-coarsened celltypist_label falls to Unknown (agreement=0)"
        )


def test_marker_sets_meet_three_gene_floor():
    """run_marker_scoring skips any set with <3 present genes; keep >=4 to be safe."""
    cfg = _load_config()
    thin = {k: v for k, v in cfg.HNSCC_MARKERS.items() if len(v) < 4}
    assert not thin, f"marker sets below 4-gene floor (scorer may skip): {thin}"
