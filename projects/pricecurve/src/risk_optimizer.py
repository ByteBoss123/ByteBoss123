"""Scenario-constrained promotion optimization; no causal revenue claim."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, kron, vstack

LEVELS = np.array([0., .10, .20, .30])


def response(base, beta):
    quantity_multiplier = (1 - LEVELS[None, :, None]) ** beta[:, None, :]
    cost = base[:, None, None] * LEVELS[None, :, None] * quantity_multiplier
    revenue = base[:, None, None] * ((1 - LEVELS[None, :, None]) * quantity_multiplier - 1)
    return revenue, cost


def solve(revenue, cost, budget):
    n, k, s = revenue.shape
    choices = kron(eye(n, format='csr'), np.ones((1, k)), format='csr')
    scenario_cost = csr_matrix(cost.reshape(n*k, s).T)
    matrix = vstack([choices, scenario_cost], format='csr')
    result = milp(-revenue.mean(axis=2).ravel(), integrality=np.ones(n*k),
                  bounds=Bounds(0, 1), constraints=LinearConstraint(matrix,
                  np.r_[np.ones(n), np.full(s, -np.inf)],
                  np.r_[np.ones(n), np.full(s, budget)]),
                  options={'time_limit': 60, 'mip_rel_gap': 0.001})
    if result.x is None:
        raise RuntimeError(result.message)
    x = result.x.reshape(n, k)
    picked = x.argmax(axis=1)
    if not np.allclose(x, np.eye(k)[picked], atol=1e-5):
        raise RuntimeError('Noninteger incumbent')
    if np.any(cost[np.arange(n), picked].sum(axis=0) > budget + 1e-5):
        raise RuntimeError('Infeasible incumbent')
    return picked, {'status': int(result.status), 'message': result.message,
                    'mip_gap': float(result.mip_gap) if result.mip_gap is not None else None}


def evaluate(revenue, cost, picked, budget):
    rows = np.arange(len(picked))
    r = revenue[rows, picked].sum(axis=0)
    c = cost[rows, picked].sum(axis=0)
    return {'mean_incremental_revenue': float(r.mean()),
            'revenue_p05': float(np.quantile(r, .05)),
            'cost_p95': float(np.quantile(c, .95)),
            'over_budget_share': float((c > budget + 1e-5).mean()),
            'discounted_products': int((picked != 0).sum())}


def compare(base, beta, budget=5000., design_size=100, seed=42):
    base, beta = np.asarray(base, float), np.asarray(beta, float)
    if beta.ndim != 2 or base.shape != (beta.shape[0],) or not np.isfinite(beta).all() or not np.isfinite(base).all() or (base <= 0).any() or not np.isfinite(budget) or budget <= 0:
        raise ValueError('Invalid baseline, posterior or budget')
    if not 1 <= design_size < beta.shape[1]:
        raise ValueError('Need separate design and evaluation draws')
    order = np.random.default_rng(seed).permutation(beta.shape[1])
    design, held = order[:design_size], order[design_size:]
    rd, cd = response(base, beta[:, design])
    rh, ch = response(base, beta[:, held])
    # Same design draws and decision space for both competitors.
    mean_pick, mean_status = solve(rd.mean(axis=2, keepdims=True), cd.mean(axis=2, keepdims=True), budget)
    robust_pick, robust_status = solve(rd, cd, budget)
    report = {'budget_gbp': budget, 'design_draws': len(design), 'evaluation_draws': len(held), 'seed': seed,
              'mean_cost_plan': evaluate(rh, ch, mean_pick, budget),
              'scenario_constrained_plan': evaluate(rh, ch, robust_pick, budget),
              'mean_solver': mean_status, 'scenario_solver': robust_status,
              'note': 'Held-out posterior draws assess conditional model risk, not real-world predictive or causal validation.'}
    return report, mean_pick, robust_pick


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--budget', type=float, default=5000.)
    parser.add_argument('--design-size', type=int, default=100)
    args = parser.parse_args()
    panel = pd.read_csv(args.root/'clean/model_input_top300.csv', dtype={'StockCode': str})
    last = panel.sort_values('month').groupby('StockCode').tail(1).set_index('StockCode')
    with np.load(args.root/'clean/beta_draws.npz', allow_pickle=False) as post:
        codes = post['products'].astype(str)
        beta = post['beta']
    if len(set(codes)) != len(codes) or set(codes) != set(last.index):
        raise ValueError('Posterior products do not match baseline')
    base = (last['price'] * last['qty']).reindex(codes).to_numpy()
    report, mean, robust = compare(base, beta, args.budget, args.design_size)
    output = args.root/'results'; output.mkdir(exist_ok=True)
    (output/'risk_optimizer_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    pd.DataFrame({'StockCode': codes, 'mean_discount': LEVELS[mean], 'scenario_discount': LEVELS[robust]}).to_csv(output/'risk_optimizer_solution.csv', index=False)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
