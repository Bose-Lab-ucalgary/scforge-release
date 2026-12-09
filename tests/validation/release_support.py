"""Shared helper of the validation tests: a directory of release metadata tables that passes scforge.release_tables.assert_tables."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from scforge import release_tables as rt


def write_release_tables(directory, master: pd.DataFrame, drop_columns=()) -> Path:
    """Write the metadata tables into ``directory``; ``master`` is metadata_master_full.tsv (and metadata.tsv).

    The columns of ``scforge.release_tables.REQUIRED_COLUMNS`` are added blank when ``master`` lacks them; ``drop_columns``
    removes columns afterwards (to build a table that must be refused).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    m = master.copy()
    for c in rt.REQUIRED_COLUMNS:
        if c not in m.columns:
            m[c] = ""
    m = m.drop(columns=list(drop_columns))
    m.to_csv(directory / "metadata_master_full.tsv", sep="\t", index=False)
    m.to_csv(directory / "metadata.tsv", sep="\t", index=False)
    pd.DataFrame({"study": ["S"], "n_donors": [1]}).to_csv(directory / "study_summary.tsv", sep="\t", index=False)
    pd.DataFrame({"sample_id": []}).to_csv(directory / "hpv_expression_concordance.tsv", sep="\t", index=False)
    return directory
