"""Signed pathway fields on a prespecified and shared measured feature universe."""
import numpy as np
from scipy import sparse


def common_gene_universe(sections, *, panel_key="measured"):
    shared = None
    for adata in sections:
        measured = adata.var[panel_key].to_numpy() if panel_key in adata.var else np.ones(adata.n_vars,bool)
        if measured.dtype.kind not in "biu" or not np.isin(measured,[0,1]).all():
            raise ValueError("invalid panel mask")
        genes = set(adata.var_names[measured.astype(bool)])
        shared = genes if shared is None else shared & genes
    return tuple(sorted(shared or ()))


def signed_field(values, genes, weights, *, universe):
    """Sum fixed external signed coefficients times linear-scale fields, without refitting."""
    genes, universe = list(genes), set(universe)
    if len(set(genes))!=len(genes) or not universe.issubset(genes):
        raise ValueError("nonunique gene IDs or missing common-panel feature")
    if len(values.shape)!=2 or values.shape[1]!=len(genes):
        raise ValueError("expected sites by genes")
    selected = [(j,float(weights[g])) for j,g in enumerate(genes) if g in universe and g in weights]
    if not selected or not np.isfinite([w for _,w in selected]).all():
        raise ValueError("no valid external weights on the common universe")
    ids, w = zip(*selected)
    block = values[:,list(ids)] if sparse.issparse(values) else np.asarray(values)[:,list(ids)]
    out = np.asarray(block @ np.asarray(w)).ravel()
    if not np.isfinite(out).all():
        raise ValueError("nonfinite pathway field")
    return out
