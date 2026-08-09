"""
Data loading.

In the real project this module downloads and integrates public skeletal-muscle
transcriptomes (GTEx / GEO) plus UK Biobank GWAS summary statistics as genetic
priors. Individual-level UK Biobank data require application/approval, so the
default path uses public GWAS summaries only (see the proposal, section 4).

For a self-contained, runs-anywhere demo we generate a **synthetic** case/control
expression matrix with a known ground-truth set of informative genes, some
redundant (correlated) copies, and many noise genes. This lets us objectively
score whether a solver recovers the truly informative, non-redundant panel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ExpressionDataset:
    """A gene-expression case/control dataset.

    Attributes
    ----------
    X : (n_samples, n_genes) float array of expression values.
    y : (n_samples,) binary label array (1 = sarcopenia case, 0 = control).
    gene_names : list of gene identifiers, length n_genes.
    informative : indices of ground-truth informative genes (synthetic only).
    redundant : indices of genes that are redundant copies of informative ones.
    gwas_prior : optional (n_genes,) non-negative per-gene genetic-prior weight.
    """

    X: np.ndarray
    y: np.ndarray
    gene_names: list
    informative: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    redundant: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    gwas_prior: Optional[np.ndarray] = None

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_genes(self) -> int:
        return self.X.shape[1]

    def subset(self, gene_idx) -> "ExpressionDataset":
        """Return a new dataset restricted to the given gene indices."""
        gene_idx = np.asarray(gene_idx, dtype=int)
        idx_map = {old: new for new, old in enumerate(gene_idx)}
        informative = np.array([idx_map[i] for i in self.informative if i in idx_map], dtype=int)
        redundant = np.array([idx_map[i] for i in self.redundant if i in idx_map], dtype=int)
        return ExpressionDataset(
            X=self.X[:, gene_idx],
            y=self.y.copy(),
            gene_names=[self.gene_names[i] for i in gene_idx],
            informative=informative,
            redundant=redundant,
            gwas_prior=None if self.gwas_prior is None else self.gwas_prior[gene_idx],
        )


def make_synthetic_expression(
    n_samples: int = 300,
    n_informative: int = 6,
    n_redundant: int = 6,
    n_noise: int = 88,
    effect: float = 1.2,
    redundancy_noise: float = 0.25,
    class_balance: float = 0.5,
    seed: int = 0,
) -> ExpressionDataset:
    """Generate a synthetic sarcopenia case/control expression matrix.

    The generative model:

    * ``n_informative`` genes are drawn with a mean shift ``effect`` between
      cases and controls -- these carry real signal about the label.
    * ``n_redundant`` genes are near-copies of informative genes (informative
      value + small noise). They are individually predictive but *redundant*:
      a good mRMR/QUBO objective should avoid stacking them.
    * ``n_noise`` genes are pure Gaussian noise, uncorrelated with the label.
    * A synthetic ``gwas_prior`` places most of its weight on informative genes,
      emulating UK Biobank genetic-prior fusion.

    Returns
    -------
    ExpressionDataset with ground-truth ``informative`` / ``redundant`` indices.
    """
    rng = np.random.default_rng(seed)
    n_genes = n_informative + n_redundant + n_noise

    y = (rng.random(n_samples) < class_balance).astype(int)

    X = rng.standard_normal((n_samples, n_genes))

    informative_idx = np.arange(n_informative)
    # Each informative gene gets its own effect direction/magnitude.
    signs = rng.choice([-1.0, 1.0], size=n_informative)
    mags = effect * (0.6 + 0.8 * rng.random(n_informative))
    for j, s, m in zip(informative_idx, signs, mags):
        X[:, j] += s * m * y

    # Redundant genes: noisy copies of a randomly chosen informative gene.
    redundant_idx = np.arange(n_informative, n_informative + n_redundant)
    parents = rng.integers(0, n_informative, size=n_redundant)
    for j, p in zip(redundant_idx, parents):
        X[:, j] = X[:, p] + redundancy_noise * rng.standard_normal(n_samples)

    gene_names = [f"GENE_{i:04d}" for i in range(n_genes)]
    # Give informative/redundant genes recognizable, sarcopenia-flavored names.
    muscle_tokens = [
        "ACTN3", "MSTN", "IGF1", "FBXO32", "TRIM63", "MYH7", "PPARGC1A",
        "FOXO3", "MYOD1", "PAX7", "CAPN3", "TTN",
    ]
    for k, j in enumerate(list(informative_idx) + list(redundant_idx)):
        if k < len(muscle_tokens):
            gene_names[j] = muscle_tokens[k]

    # Synthetic GWAS prior: strong on informative genes, weak elsewhere.
    gwas_prior = 0.1 + 0.9 * rng.random(n_genes)
    gwas_prior[informative_idx] += 1.5
    gwas_prior = gwas_prior / gwas_prior.max()

    return ExpressionDataset(
        X=X,
        y=y,
        gene_names=gene_names,
        informative=informative_idx,
        redundant=redundant_idx,
        gwas_prior=gwas_prior,
    )
