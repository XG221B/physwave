"""Inference with patients as independent replicates."""
from itertools import combinations
from math import comb
from .scales import validate_nugget_power
import numpy as np
import pandas as pd
from scipy import optimize, special, stats


def adjust_pvalues(pvalues, method="BH"):
    p = np.asarray(pvalues, float)
    out = np.full(p.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    vals = p.flat[valid]
    if ((vals < 0)|(vals > 1)).any():
        raise ValueError("p-values outside [0,1]")
    order = np.argsort(vals)
    sorted_p = vals[order]
    n = len(order)
    if method.upper() == "BH":
        adjusted = np.minimum.accumulate((sorted_p*n/np.arange(1,n+1))[::-1])[::-1]
    elif method.lower() == "holm":
        adjusted = np.maximum.accumulate(sorted_p*np.arange(n,0,-1))
    else:
        raise ValueError("expected BH or Holm")
    out.flat[valid[order]] = np.minimum(1., adjusted)
    return out


def aggregate_patients(sections, *, endpoint="adjusted", weighting="equal"):
    """Tidy input: patient_id, section_id, group, gene, wavelength and endpoint."""
    if weighting not in ("equal", "area"):
        raise ValueError("unknown section weighting")
    df = sections.copy()
    keys = ["patient_id", "group", "gene", "wavelength"]
    keys += [k for k in ("unit", "channel") if k in df]
    if df[keys+["section_id"]].isna().any().any() or df.groupby("patient_id").group.nunique().max() > 1:
        raise ValueError("missing identifiers or inconsistent patient group")
    if df.duplicated(keys+["section_id"]).any():
        raise ValueError("duplicate section endpoint")
    if "eligible" in df:
        df = df[df.eligible.eq(True)].copy()
    df = df.loc[np.isfinite(df[endpoint])].copy()
    df["_weight"] = df.area if weighting == "area" else 1.
    if (df._weight <= 0).any() or not np.isfinite(df._weight).all():
        raise ValueError("positive eligible section areas required")
    df["_weighted"] = df[endpoint]*df._weight
    out = df.groupby(keys, sort=False, observed=True).agg(
        summed=("_weighted","sum"), weight=("_weight","sum"), n_sections=("section_id","size")).reset_index()
    out[endpoint] = out.pop("summed")/out.pop("weight")
    return out


def _student(y, selected):
    a, b = y[selected], y[~selected]
    effect = a.mean(0)-b.mean(0)
    ss = np.sum((a-a.mean(0))**2, axis=0)+np.sum((b-b.mean(0))**2, axis=0)
    se = np.sqrt(ss/(len(y)-2)*(1/len(a)+1/len(b)))
    result = np.divide(effect, se, out=np.zeros_like(effect), where=se>0)
    return np.where((se == 0)&(effect != 0), np.copysign(np.inf, effect), result)


def patient_randomization(values, groups, *, exact_limit=20000, draws=9999, seed=0):
    """Values have shape patients × [genes ×] scales. Omnibus uses the same label draws."""
    y = np.asarray(values, float)
    labels, codes = np.unique(groups, return_inverse=True)
    if (y.ndim < 1 or y.ndim > 3 or y.shape[0] != len(groups) or len(labels) != 2 or
            np.bincount(codes).min() < 2 or not np.isfinite(y).all() or draws < 1 or exact_limit < 0):
        raise ValueError("need two groups of at least two complete patients and a positive draw count")
    if y.ndim == 1:
        y = y[:,None]
    observed = _student(y, codes == 1)
    obs = np.abs(observed)
    omnibus = obs.max(axis=-1)
    band_hits = np.zeros_like(obs, dtype=int)
    max_hits = np.zeros_like(omnibus, dtype=int)
    n, k = len(codes), int(codes.sum())
    exact = comb(n,k) <= exact_limit
    rng = np.random.default_rng(seed)
    assignments = combinations(range(n), k) if exact else (rng.choice(n,k,False) for _ in range(draws))
    count = 0
    def extreme(candidate, reference):
        return (candidate >= reference) | np.isclose(candidate, reference, rtol=1e-12, atol=0.)
    for ids in assignments:
        selected = np.zeros(n,bool)
        selected[list(ids)] = True
        sample = np.abs(_student(y,selected))
        band_hits += extreme(sample,obs)
        max_hits += extreme(sample.max(axis=-1),omnibus)
        count += 1
    plus = int(not exact)
    return dict(t=observed, omnibus=omnibus, p_band=(band_hits+plus)/(count+plus),
                p_omnibus=(max_hits+plus)/(count+plus), exact=exact,
                assignments=count, contrast=(labels[1],labels[0]))


def moderated_model(values, design, contrast):
    """Smyth scaled-inverse-chi-square variance prior; columns are comparable genes."""
    y, x, c = np.asarray(values,float), np.asarray(design,float), np.asarray(contrast,float)
    if y.ndim == 1:
        y = y[:,None]
    if (x.ndim != 2 or y.ndim != 2 or len(x)!=len(y) or c.shape != (x.shape[1],) or
            not all(np.isfinite(v).all() for v in (x,y,c)) or not c.any()):
        raise ValueError("invalid patient-level design, values or contrast")
    beta, _, rank, _ = np.linalg.lstsq(x,y,rcond=None)
    df = len(y)-rank
    if rank != x.shape[1] or df <= 0:
        raise ValueError("need a full-rank design and positive residual degrees of freedom")
    residual = y-x@beta
    s2 = np.sum(residual**2, axis=0)/df
    pos = s2[s2>0]
    d0, prior = 0., np.nan
    if len(s2) >= 2 and len(pos):
        logs = np.log(np.maximum(s2, np.median(pos)*1e-8))
        excess = logs.var(ddof=1)-special.polygamma(1, df/2)
        location = logs.mean()-special.digamma(df/2)+np.log(df/2)
        if excess <= 1e-12:
            d0, prior = np.inf, np.exp(location)
        else:
            half = optimize.brentq(lambda z: special.polygamma(1,z)-excess,
                                    min(1e-8, .1/np.sqrt(excess)), max(2., 2/excess))
            d0 = 2*half
            prior = np.exp(location+special.digamma(half)-np.log(half))
    post = (np.full_like(s2,prior) if np.isinf(d0) else
            (df*s2+d0*prior)/(df+d0) if d0 else s2.copy())
    scale = np.linalg.norm(np.linalg.pinv(x).T@c)
    effect = c@beta
    se = scale*np.sqrt(post)
    t = np.divide(effect, se, out=np.full_like(effect,np.nan), where=se>0)
    # limma caps posterior df at total residual df available across the family.
    df_total = min(df+d0, df*len(s2))
    p = 2*stats.t.sf(np.abs(t),df_total)
    return dict(effect=effect,t=t,p=p,bh=adjust_pvalues(p),holm=adjust_pvalues(p,"holm"),
                residual_variance=s2,posterior_variance=post,prior_variance=prior,
                prior_df=d0,df=df,df_total=df_total)


def nested_lmm(data, formula, *, patient="patient_id", section="section_id", reml=True):
    """Patient random intercept; add nested section intercept for repeated within-section rows."""
    import statsmodels.formula.api as smf
    vc = {"section": f"0+C({section})"} if data.duplicated([patient,section]).any() else None
    model = smf.mixedlm(formula, data, groups=data[patient], re_formula="1",
                        vc_formula=vc, missing="raise")
    return model.fit(reml=reml, method=["lbfgs","powell"], disp=False)


def scale_contrast(values, wavelengths, *, fine, coarse):
    """Mean of prespecified fine bands minus mean of prespecified coarse bands."""
    ell = list(wavelengths)
    if not fine or not coarse or set(fine)&set(coarse) or len(set(ell))!=len(ell):
        raise ValueError("distinct wavelengths and disjoint nonempty scale sets required")
    y = np.asarray(values,float)
    if y.shape[-1] != len(ell):
        raise ValueError("wavelength axis mismatch")
    return y[..., [ell.index(v) for v in fine]].mean(-1)-y[..., [ell.index(v) for v in coarse]].mean(-1)


def analyze_cohort(sections, *, endpoint=None, nugget_power: int | None = 2,
                   weighting="equal", **randomization):
    """Band tests use all eligible patients at that band. The omnibus uses the intersection.

    By default, new section tables supply their signed debiased endpoint.
    nugget_power=None selects adjusted energy. Legacy raw tables are accepted,
    and an explicit endpoint selects that column directly.
    Families are separated by physical unit and channel. Each result reports the
    patient count and number of assignments for its own randomization population.
    """
    validate_nugget_power(nugget_power)
    if endpoint is None:
        endpoint = "adjusted"
        if nugget_power is not None and "nugget_power" in sections:
            if sections.nugget_power.notna().any():
                if not sections.nugget_power.eq(nugget_power).all():
                    raise ValueError("section nugget powers disagree with the requested cohort power")
                endpoint = "debiased"
    patients = aggregate_patients(sections, endpoint=endpoint, weighting=weighting)
    band_rows, omni_rows = [], []
    strata = [k for k in ("unit","channel") if k in patients]
    for key, frame in patients.groupby(strata+["gene"],sort=False,observed=True):
        metadata = dict(zip(strata+["gene"],key if isinstance(key,tuple) else (key,)))
        pivot = frame.pivot(index=["patient_id","group"],columns="wavelength",values=endpoint)
        complete = pivot.dropna()

        def test(observed):
            groups = observed.index.get_level_values("group")
            counts = pd.Series(groups).value_counts()
            if len(counts)==2 and counts.min()>=2:
                return patient_randomization(observed.to_numpy(),groups,**randomization)
            missing = np.full(len(observed.columns),np.nan)
            return dict(t=missing,p_band=missing,p_omnibus=np.nan,omnibus=np.nan,
                        exact=False,assignments=0)

        joint = test(complete)
        omni_rows.append(dict(**metadata,n_patients=len(complete),exact=joint["exact"],
                              assignments=joint["assignments"],p=float(joint["p_omnibus"]),
                              statistic=float(joint["omnibus"])))
        for j, wavelength in enumerate(pivot):
            observed = pivot[[wavelength]].dropna()
            result, pos = (joint,j) if len(observed)==len(complete) else (test(observed),0)
            band_rows.append(dict(**metadata,n_patients=len(observed),exact=result["exact"],
                                  assignments=result["assignments"],wavelength=wavelength,
                                  t=result["t"][pos],p=result["p_band"][pos]))
    bands, omnibus = pd.DataFrame(band_rows), pd.DataFrame(omni_rows)
    for table, family in [(bands,strata+["wavelength"]),(omnibus,strata)]:
        if len(table):
            by = family[0] if len(family)==1 else family
            families = table.groupby(by,sort=False).groups.values() if family else [table.index]
            for rows in families:
                for name in ("BH","Holm"):
                    table.loc[rows,name.lower()] = adjust_pvalues(table.loc[rows,"p"],name)
    return dict(patients=patients,bands=bands,omnibus=omnibus)
