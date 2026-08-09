"""
Literature-novelty scoring for candidate genes (proposal section 5.6).

For each candidate gene we ask PubMed two counts: how many articles mention the
gene at all, and how many mention it together with the disease term (e.g.
"sarcopenia"). Few co-mentions relative to a well-studied gene flags a *novel*
candidate — a gene with real literature but little prior link to sarcopenia is
more interesting than an obscure gene nobody has studied.

Queries use NCBI E-utilities over HTTPS. The HTTP call is isolated in
``_eutils_count`` so the scoring/formatting logic is unit-tested offline. If the
network blocks eutils, ``offline_novelty`` compares against a small curated set
of known sarcopenia-associated genes instead.
"""

from __future__ import annotations

import time
import urllib.parse
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence


EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"


def _eutils_count(term: str, api_key: Optional[str] = None, timeout: int = 20) -> int:
    """Return the PubMed article count for a search term (E-utilities esearch)."""
    import requests

    params = {"db": "pubmed", "term": term, "retmode": "json", "rettype": "count"}
    if api_key:
        params["api_key"] = api_key
    url = EUTILS + "?" + urllib.parse.urlencode(params)
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return int(r.json()["esearchresult"]["count"])


@dataclass
class GeneNovelty:
    gene: str
    gene_hits: int          # PubMed articles mentioning the gene
    disease_hits: int       # articles mentioning gene AND disease
    novel: bool             # disease_hits <= novel_threshold
    def as_dict(self):
        return {"gene": self.gene, "gene_hits": self.gene_hits,
                "disease_hits": self.disease_hits, "novel": self.novel}


def score_gene_novelty(
    genes: Sequence[str],
    disease: str = "sarcopenia",
    novel_threshold: int = 2,
    min_gene_hits: int = 5,
    count_fn: Callable[[str], int] = None,
    delay: float = 0.34,
    api_key: Optional[str] = None,
) -> List[GeneNovelty]:
    """Score novelty for each gene by PubMed co-occurrence with ``disease``.

    A gene is flagged ``novel`` when it co-occurs with the disease in at most
    ``novel_threshold`` articles *and* has at least ``min_gene_hits`` articles
    overall (i.e. it is a real, studied gene that is simply under-linked to the
    disease). ``count_fn`` is injectable for testing; ``delay`` throttles the
    default live E-utilities queries (<=3/s without an API key).

    Returns a list sorted by disease_hits ascending (most novel first).
    """
    cf = count_fn or (lambda term: _eutils_count(term, api_key=api_key))
    rows: List[GeneNovelty] = []
    for g in genes:
        gene_hits = cf(f'"{g}"[Title/Abstract]')
        if delay and count_fn is None:
            time.sleep(delay)
        # ``disease`` may be a boolean expression of synonyms, e.g.
        #   'sarcopenia OR "muscle aging" OR "muscle atrophy"'
        disease_hits = cf(f'"{g}"[Title/Abstract] AND ({disease})')
        if delay and count_fn is None:
            time.sleep(delay)
        novel = (disease_hits <= novel_threshold) and (gene_hits >= min_gene_hits)
        rows.append(GeneNovelty(g, gene_hits, disease_hits, novel))
    rows.sort(key=lambda r: (r.disease_hits, -r.gene_hits))
    return rows


def format_novelty(rows: Sequence[GeneNovelty], disease: str = "sarcopenia") -> str:
    """Render a novelty table as text (most novel first)."""
    header = f"{'gene':<12}{'PubMed hits':>12}{'+'+disease:>16}{'novel?':>9}"
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(f"{r.gene:<12}{r.gene_hits:>12}{r.disease_hits:>16}"
                     f"{('YES' if r.novel else ''):>9}")
    novel = [r.gene for r in rows if r.novel]
    lines.append("")
    lines.append(f"Novel candidates ({len(novel)}): " + (", ".join(novel) if novel else "none"))
    return "\n".join(lines)


# A small curated set of genes with established sarcopenia / muscle-aging links,
# for the offline fallback. NOT exhaustive — extend as needed.
KNOWN_SARCOPENIA_GENES = {
    "MSTN", "IGF1", "FBXO32", "TRIM63", "FOXO1", "FOXO3", "PPARGC1A", "ACTN3",
    "MYOD1", "MYF6", "PAX7", "CAPN3", "IL6", "TNF", "AKT1", "MTOR", "APOE",
    "VDR", "CNTF", "ACVR2B", "MYH1", "MYH2", "TWEAK", "TNFSF12", "SIRT1",
}


def offline_novelty(genes: Sequence[str],
                    known: Optional[set] = None) -> List[GeneNovelty]:
    """Fallback novelty flag using a curated known-gene set (no network).

    Genes not in the known set are flagged novel; hit counts are unavailable
    (reported as -1).
    """
    known = known or KNOWN_SARCOPENIA_GENES
    rows = [GeneNovelty(g, -1, -1, novel=(g.upper() not in known)) for g in genes]
    rows.sort(key=lambda r: (not r.novel, r.gene))
    return rows
