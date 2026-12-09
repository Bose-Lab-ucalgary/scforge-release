"""Independent HPV strain sequence verification.

A check of the reference's gene_id prefix (`HPV16_E6` -> `HPV16`) cannot see a
contig labelled with one strain that carries the genome of another. This verifies
strain identity by SEQUENCE against independent canonical genomes, so a mislabel fails.

The discrimination is by k-mer Jaccard: inter-HPV-type divergence is large, so the
canonical with the highest k-mer overlap is unambiguously the true strain.

Run: uv run --no-project --with pytest pytest tests/reference/test_verify_hpv_strains.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
MODPATH = REPO / "bin" / "verify_hpv_strains.py"
TYPES_TSV = REPO / "assets" / "hpv_types.tsv"


def _load():
    spec = importlib.util.spec_from_file_location("verify_hpv_strains", MODPATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_hpv_strains"] = mod
    spec.loader.exec_module(mod)
    return mod


# --- toy "genomes": distinct enough that k-mer overlap separates them cleanly ---
def _rand_seq(seed: int, n: int = 400) -> str:
    import random
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(n))


CANON = {
    "HPV16": _rand_seq(16),
    "HPV18": _rand_seq(18),
    "HPV52": _rand_seq(52),
}


def test_kmer_jaccard_identical_is_one():
    m = _load()
    s = _rand_seq(1)
    assert m.kmer_jaccard(s, s, k=21) == pytest.approx(1.0)


def test_kmer_jaccard_disjoint_is_low():
    m = _load()
    # two unrelated random sequences share almost no 21-mers
    assert m.kmer_jaccard(_rand_seq(1), _rand_seq(2), k=21) < 0.05


def test_best_match_picks_the_true_strain():
    m = _load()
    # a contig that IS the HPV52 canonical must best-match HPV52
    strain, score = m.best_match_strain(CANON["HPV52"], CANON, k=21)
    assert strain == "HPV52"
    assert score == pytest.approx(1.0)


def test_correctly_labelled_contig_passes():
    m = _load()
    res = m.verify_contig("chrHPV52", CANON["HPV52"], CANON, k=21, min_score=0.5)
    assert res.ok is True
    assert res.best_match == "HPV52"


def test_mislabelled_contig_fails_loudly():
    m = _load()
    # a contig LABELLED HPV52 that actually carries the HPV16 genome
    res = m.verify_contig("chrHPV52", CANON["HPV16"], CANON, k=21, min_score=0.5)
    assert res.ok is False
    assert res.best_match == "HPV16"
    assert res.label_strain == "HPV52"


def test_label_parsing_strips_chr_prefix():
    m = _load()
    assert m.strain_from_contig("chrHPV52") == "HPV52"
    assert m.strain_from_contig("HPV16") == "HPV16"


# --- the types table (assets/hpv_types.tsv) is the single source of accessions ---
EXPECTED_ACCESSIONS = {  # test oracle only; the script holds no accession table
    "HPV16": "NC_001526.4",
    "HPV18": "X05015.1",
    "HPV31": "J04353.1",
    "HPV33": "M12732.1",
    "HPV35": "X74477.1",
    "HPV45": "X74479.1",
    "HPV52": "X74481.1",
    "HPV58": "D90400.1",
}


def _tsv_rows():
    lines = TYPES_TSV.read_text().splitlines()
    header = lines[0].split("\t")
    return [dict(zip(header, ln.split("\t"))) for ln in lines[1:] if ln.strip()]


def test_script_has_no_hardcoded_accession_table():
    m = _load()
    assert not hasattr(m, "CANONICAL_ACCESSIONS")


def test_repo_types_tsv_holds_the_verified_eight():
    assert {r["type"]: r["genbank"] for r in _tsv_rows()} == EXPECTED_ACCESSIONS


def test_load_types_reads_the_repo_table():
    m = _load()
    rows = m.load_types(TYPES_TSV)
    assert [(r["type"], r["contig"], r["genbank"]) for r in rows] == [
        (r["type"], r["contig"], r["genbank"]) for r in _tsv_rows()]
    assert m.accessions_from_types(rows) == EXPECTED_ACCESSIONS


def test_load_types_rejects_a_table_without_required_columns(tmp_path):
    m = _load()
    bad = tmp_path / "t.tsv"
    bad.write_text("type\tcontig\nHPV16\tchrHPV16\n")
    with pytest.raises(SystemExit):
        m.load_types(bad)


# --- offline cache: canonicals come from a FASTA file, never from NCBI ---------
def _acc(m):
    return m.accessions_from_types(m.load_types(TYPES_TSV))


def _genome(seed: int, n: int = 7800) -> str:
    return _rand_seq(seed, n)  # inside the 7700-8050 bp gate


def _write_cache(path: Path, accessions: dict[str, str], n: int = 7800) -> dict[str, str]:
    seqs = {t: _genome(100 + i, n) for i, t in enumerate(accessions)}
    path.write_text("".join(f">{t} {accessions[t]}\n{s}\n" for t, s in seqs.items()))
    return seqs


def test_offline_cache_loads_all_canonicals_without_network(tmp_path, monkeypatch):
    m = _load()
    acc = _acc(m)
    seqs = _write_cache(tmp_path / "canon.fasta", acc)
    monkeypatch.setattr(m, "_efetch_fasta", lambda a: pytest.fail("network was used"))
    got = m.load_canonicals(acc, None, offline_cache=tmp_path / "canon.fasta")
    assert got == seqs


def test_offline_cache_missing_strain_is_an_error(tmp_path, monkeypatch):
    m = _load()
    acc = _acc(m)
    _write_cache(tmp_path / "canon.fasta", {k: acc[k] for k in ("HPV16", "HPV18")})
    monkeypatch.setattr(m, "_efetch_fasta", lambda a: pytest.fail("network was used"))
    with pytest.raises(SystemExit) as exc:
        m.load_canonicals(acc, None, offline_cache=tmp_path / "canon.fasta")
    assert "HPV31" in str(exc.value)


def test_offline_cache_missing_file_is_an_error(tmp_path):
    m = _load()
    with pytest.raises(SystemExit):
        m.load_canonicals(_acc(m), None, offline_cache=tmp_path / "does_not_exist.fasta")


def test_offline_cache_with_wrong_accession_is_rejected(tmp_path):
    m = _load()
    acc = _acc(m)
    _write_cache(tmp_path / "canon.fasta", {**acc, "HPV35": "M74117.1"})  # a different HPV35 accession
    with pytest.raises(SystemExit) as exc:
        m.load_canonicals(acc, None, offline_cache=tmp_path / "canon.fasta")
    assert "HPV35" in str(exc.value) and "X74477.1" in str(exc.value)


def test_offline_cache_without_accession_in_header_is_rejected(tmp_path):
    m = _load()
    acc = _acc(m)
    seqs = _write_cache(tmp_path / "ok.fasta", acc)
    (tmp_path / "bare.fasta").write_text("".join(f">{t}\n{s}\n" for t, s in seqs.items()))
    with pytest.raises(SystemExit):
        m.load_canonicals(acc, None, offline_cache=tmp_path / "bare.fasta")


@pytest.mark.parametrize("n", [400, 9000], ids=["truncated", "too-long"])
def test_offline_cache_with_implausible_length_is_rejected(tmp_path, n):
    m = _load()
    acc = _acc(m)
    _write_cache(tmp_path / "canon.fasta", acc, n=n)
    with pytest.raises(SystemExit) as exc:
        m.load_canonicals(acc, None, offline_cache=tmp_path / "canon.fasta")
    assert "length" in str(exc.value)


def _run_cli(tmp_path, ref, cache, *extra):
    import subprocess
    return subprocess.run(
        [sys.executable, str(MODPATH), "--reference-fasta", str(ref),
         "--offline-cache", str(cache), "--json", str(tmp_path / "o.json"), *extra],
        capture_output=True, text=True)


def _ref_fasta(tmp_path, name, contigs):
    p = tmp_path / name
    p.write_text(">1\nACGT\n" + "".join(f">{c}\n{s}\n" for c, s in contigs.items()))
    return p


def test_cli_end_to_end_with_offline_cache(tmp_path):
    """The CLI passes on a correct reference and fails (exit 1) on a mislabelled contig."""
    m = _load()
    acc = _acc(m)
    cache = tmp_path / "canon.fasta"
    seqs = _write_cache(cache, acc)
    good = _ref_fasta(tmp_path, "good.fa", {f"chr{t}": s for t, s in seqs.items()})
    r = _run_cli(tmp_path, good, cache)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("PASS") == 8

    bad = _ref_fasta(tmp_path, "bad.fa", {f"chr{t}": (seqs["HPV16"] if t == "HPV52" else s) for t, s in seqs.items()})
    r = _run_cli(tmp_path, bad, cache)
    assert r.returncode == 1
    assert "MISLABEL" in r.stdout


def test_cli_defaults_require_every_contig_of_the_types_table(tmp_path):
    m = _load()
    cache = tmp_path / "canon.fasta"
    seqs = _write_cache(cache, _acc(m))
    ref = _ref_fasta(tmp_path, "ref.fa", {f"chr{t}": s for t, s in seqs.items() if t != "HPV58"})
    r = _run_cli(tmp_path, ref, cache)
    assert r.returncode == 2
    assert "chrHPV58" in r.stderr


def test_cli_honours_a_custom_types_table(tmp_path):
    """A different accession and contig name in --types-tsv is what gets verified."""
    m = _load()
    custom = tmp_path / "types.tsv"
    custom.write_text("type\tcontig\tpave_id\tgenbank\nHPV16\tvirus_16\tHPV16REF\tAB123456.1\nHPV18\tvirus_18\tHPV18REF\tCD654321.1\n")
    acc = {"HPV16": "AB123456.1", "HPV18": "CD654321.1"}
    cache = tmp_path / "canon.fasta"
    seqs = _write_cache(cache, acc)
    ref = _ref_fasta(tmp_path, "ref.fa", {"virus_16": seqs["HPV16"], "virus_18": seqs["HPV18"]})
    r = _run_cli(tmp_path, ref, cache, "--types-tsv", str(custom), "--prefix", "virus_")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("PASS") == 2
    # the repo table (other accessions) rejects the same cache
    r = _run_cli(tmp_path, ref, cache, "--prefix", "virus_")
    assert r.returncode != 0


def test_label_comes_from_the_table_not_from_the_contig_name(tmp_path):
    m = _load()
    cache = tmp_path / "canon.fasta"
    seqs = _write_cache(cache, _acc(m))
    # contig named chrHPV18 but table says it is HPV16 -> labelled HPV16, matches HPV16
    res = m.verify_contig("chrHPV18", seqs["HPV16"], seqs, label="HPV16")
    assert res.ok and res.label_strain == "HPV16"


def test_stale_cache_with_other_accessions_is_refetched(tmp_path, monkeypatch):
    """A --cache file written for different accessions must not be trusted."""
    m = _load()
    acc = _acc(m)
    cache = tmp_path / "canon.fasta"
    cache.write_text("".join(f">{t} OLD.1\n{_rand_seq(7)}\n" for t in acc))
    fetched = []

    def fake_fetch(a):
        fetched.append(a)
        return _genome(len(fetched))

    monkeypatch.setattr(m, "_efetch_fasta", fake_fetch)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    got = m.load_canonicals(acc, cache)
    assert fetched == list(acc.values())
    assert set(got) == set(acc)
    fetched.clear()  # the rewritten cache is current and is reused without fetching
    assert m.load_canonicals(acc, cache) == got
    assert fetched == []


def test_cli_fails_on_a_prefixed_contig_missing_from_the_table(tmp_path):
    m = _load()
    cache = tmp_path / "canon.fasta"
    seqs = _write_cache(cache, _acc(m))
    contigs = {f"chr{t}": s for t, s in seqs.items()}
    contigs["chrHPV99"] = _genome(999)
    r = _run_cli(tmp_path, _ref_fasta(tmp_path, "ref.fa", contigs), cache)
    assert r.returncode == 1
    assert "not in the types table" in r.stdout
