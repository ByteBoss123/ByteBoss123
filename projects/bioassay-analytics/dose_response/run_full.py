"""Fit every compound that carries a published AC50, in parallel, then
measure agreement against the screening centre's own fit."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, time
from concurrent.futures import ProcessPoolExecutor
from fit4pl import load, fit_one, four_pl

def work(args):
    logM, Y, idxs = args
    out = []
    for i, y in zip(idxs, Y):
        r = fit_one(logM, y)
        if r is not None:
            out.append((i, *r))
    return out

if __name__ == '__main__':
    df, cols, logM, conc = load()
    sub = df[df.Fit_LogAC50.notna()]
    Y = sub[cols].to_numpy(dtype=float)
    idx = np.array(sub.index)
    print(f"fitting {len(sub):,} compounds over {len(cols)} concentrations", flush=True)
    t0 = time.time()
    chunks = 24
    parts = [(logM, Y[s], idx[s]) for s in np.array_split(np.arange(len(sub)), chunks)]
    rows = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for k, res in enumerate(ex.map(work, parts), 1):
            rows.extend(res)
            print(f"  chunk {k}/{chunks}  {len(rows):,} fits  {time.time()-t0:.0f}s", flush=True)
    out = pd.DataFrame(rows, columns=['idx','my_log_ac50','my_hill','my_bottom','my_top',
                                      'my_r2','n_points','response_span']).set_index('idx')
    res = sub.join(out, how='inner')

    # Curve quality judged from the data alone, not from the published class.
    lo, hi = logM.min(), logM.max()
    res['ac50_inside_tested_range'] = res.my_log_ac50.between(lo, hi)
    res['margin_to_edge_log'] = np.minimum(res.my_log_ac50 - lo, hi - res.my_log_ac50)
    res['fit_quality'] = np.where(
        (res.my_r2 >= 0.9) & res.ac50_inside_tested_range & (res.margin_to_edge_log >= 0.5)
        & (res.response_span >= 30), 'complete',
        np.where((res.my_r2 >= 0.8) & res.ac50_inside_tested_range, 'partial', 'poor'))
    res.to_pickle('out/fits_full.pkl')
    print(f"done: {len(res):,} fits in {time.time()-t0:.0f}s", flush=True)
