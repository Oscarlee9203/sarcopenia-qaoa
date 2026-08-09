"""Offline tests for novelty scoring (PubMed HTTP is mocked)."""

from sarcopenia_qaoa.novelty import (
    score_gene_novelty, offline_novelty, format_novelty, GeneNovelty,
)


def test_score_flags_novel_with_mock_counts():
    # Mock PubMed: WNT11 well studied + linked to sarcopenia; NEWGENE studied but
    # not linked; OBSCURE barely studied.
    counts = {
        '"WNT11"[Title/Abstract]': 400,
        '"WNT11"[Title/Abstract] AND (sarcopenia)': 12,
        '"NEWGENE"[Title/Abstract]': 150,
        '"NEWGENE"[Title/Abstract] AND (sarcopenia)': 0,
        '"OBSCURE"[Title/Abstract]': 2,
        '"OBSCURE"[Title/Abstract] AND (sarcopenia)': 0,
    }
    rows = score_gene_novelty(["WNT11", "NEWGENE", "OBSCURE"],
                              count_fn=lambda t: counts[t], delay=0)
    by = {r.gene: r for r in rows}
    assert by["NEWGENE"].novel is True         # studied but 0 disease hits
    assert by["WNT11"].novel is False          # 12 disease hits
    assert by["OBSCURE"].novel is False        # too few gene hits (< min_gene_hits)
    # sorted most-novel (fewest disease hits) first
    assert rows[0].disease_hits <= rows[-1].disease_hits


def test_offline_novelty_uses_known_set():
    rows = offline_novelty(["MSTN", "WNT11", "FZD1"])
    by = {r.gene: r for r in rows}
    assert by["MSTN"].novel is False           # known
    assert by["WNT11"].novel is True           # not in curated set
    assert by["FZD1"].novel is True


def test_format_runs():
    rows = [GeneNovelty("A", 100, 0, True), GeneNovelty("B", 50, 5, False)]
    out = format_novelty(rows)
    assert "Novel candidates (1): A" in out


if __name__ == "__main__":
    test_score_flags_novel_with_mock_counts()
    test_offline_novelty_uses_known_set()
    test_format_runs()
    print("novelty tests passed")
