"""Fit 4-parameter logistic dose-response curves to real qHTS readings.

Data: PubChem AID 1030, an NIH/NCATS quantitative high-throughput screen.
Each compound was read at 26 concentrations. The file also carries the
screening centre's own published fit (Fit_LogAC50, Fit_HillSlope, Fit_R2,
Fit_CurveClass), which is held out and used only to check this fitter.
"""
import re, sys, numpy as np, pandas as pd
from scipy.optimize import curve_fit

CSV = 'raw/aid1030.csv'

def four_pl(logx, bottom, top, log_ac50, hill):
    """Percent activity as a function of log10 concentration (M).

    Inhibition in this screen is reported as negative percent activity, so the
    curve may run downward; bottom and top are both free."""
    return bottom + (top - bottom) / (1.0 + 10.0 ** ((log_ac50 - logx) * hill))

def load():
    df = pd.read_csv(CSV, low_memory=False)
    df = df[pd.to_numeric(df.PUBCHEM_SID, errors='coerce').notna()].copy()
    cols = [c for c in df.columns if c.startswith('Activity at ')]
    # column header carries the concentration in micromolar
    conc_uM = np.array([float(re.search(r'at ([\d.eE+-]+) uM', c).group(1)) for c in cols])
    order = np.argsort(conc_uM)
    cols = [cols[i] for i in order]
    conc_uM = conc_uM[order]
    logM = np.log10(conc_uM * 1e-6)
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    for c in ('Fit_LogAC50','Fit_HillSlope','Fit_R2','Fit_CurveClass','Potency','Efficacy'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df, cols, logM, conc_uM

def fit_one(logM, y):
    """Fit one concentration-response series.

    Bounds on the asymptotes come from the compound's own readings. Fixed
    bounds were wrong here: inhibition is reported as negative % activity and
    some readings run to -38,950, so a fixed window silently clipped the fit.
    Returns (log_ac50, hill, bottom, top, r2, n_points, response_span) or None.
    """
    ok = np.isfinite(y)
    if ok.sum() < 5:
        return None
    x, yy = logM[ok], y[ok]
    lo_y, hi_y = float(np.min(yy)), float(np.max(yy))
    span = hi_y - lo_y
    pad = max(50.0, span)                      # generous, data-driven
    ylo, yhi = lo_y - pad, hi_y + pad
    # start from the low-concentration plateau and the extreme reading
    p0 = [float(np.median(yy[:2])), float(yy[np.argmax(np.abs(yy))]),
          float(np.median(x)), 1.0]
    bounds = ([ylo, ylo, x.min() - 1.0, 0.2],
              [yhi, yhi, x.max() + 1.0, 6.0])
    p0 = [float(np.clip(v, bounds[0][i], bounds[1][i])) for i, v in enumerate(p0)]
    try:
        popt, _ = curve_fit(four_pl, x, yy, p0=p0, bounds=bounds, maxfev=10000)
    except Exception:
        return None
    resid = yy - four_pl(x, *popt)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((yy - yy.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    bottom, top, log_ac50, hill = popt
    return log_ac50, hill, bottom, top, r2, int(ok.sum()), span


if __name__ == '__main__':
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    df, cols, logM, conc_uM = load()
    print(f"records {len(df):,}  concentrations {len(cols)}  "
          f"range {conc_uM.min():.2g}-{conc_uM.max():.4g} uM", flush=True)
    sub = df[df.Fit_LogAC50.notna()]
    if limit:
        sub = sub.sample(limit, random_state=7)
    Y = sub[cols].to_numpy(dtype=float)
    import time; t0 = time.time()
    rows = []
    for i, (idx, y) in enumerate(zip(sub.index, Y)):
        r = fit_one(logM, y)
        if r is None:
            continue
        rows.append((idx, *r))
        if limit and i and i % 2000 == 0:
            print(f"  {i}/{len(sub)} {time.time()-t0:.0f}s", flush=True)
    out = pd.DataFrame(rows, columns=['idx','my_log_ac50','my_hill','my_bottom',
                                      'my_top','my_r2','n_points','response_span']).set_index('idx')
    res = sub.join(out, how='inner')
    print(f"fitted {len(res):,} of {len(sub):,} in {time.time()-t0:.0f}s", flush=True)
    res.to_pickle('out/fits.pkl' if not limit else 'out/fits_sample.pkl')
