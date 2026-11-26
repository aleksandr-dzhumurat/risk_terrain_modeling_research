"""Territorial area budgets and paired moving-block uncertainty for CDMX."""

import numpy as np

from research.chicago.evaluation import budget_select


def selections(scores, areas, budget):
    return np.stack([budget_select(s, areas, budget) for s in scores])


def components(scores, y, areas, budget=.05):
    mask = selections(scores, areas, budget)
    return mask, (mask*y).sum(1), mask @ (areas / areas.sum())


def validate(scores, y, areas):
    if (scores.shape != y.shape or y.ndim != 2 or not len(y) or areas.shape != (y.shape[1],)
            or (areas <= 0).any() or not np.isfinite(areas).all() or not np.isfinite(scores).all()
            or not np.isfinite(y).all() or (y < 0).any() or (scores < 0).any()):
        raise ValueError('Invalid score, target, or area arrays')


def metrics(scores, y, areas):
    validate(scores, y, areas)
    actual = y.sum(1)
    yes = actual > 0
    mu = np.maximum(scores, 1e-9)
    dev = 2 * (np.where(y > 0, y*np.log(np.maximum(y, 1e-9)/mu), 0) - y + mu)
    out = dict(mae=float(np.abs(y-scores).mean()), poisson_deviance=float(dev.mean()),
               observed_total=float(y.sum()), predicted_total=float(scores.sum()), event_days=int(yes.sum()))
    for budget in (.01, .05, .10):
        mask, hits, share = components(scores, y, areas, budget)
        hr = float(hits.sum()/actual.sum()) if yes.any() else None
        inter = (mask[1:] & mask[:-1]).sum(1)
        union = (mask[1:] | mask[:-1]).sum(1)
        out[f'{int(budget*100)}%'] = dict(hit_rate=hr, pai=hr/float(share[yes].mean()) if yes.any() else None,
                                         mean_selected_share=float(share.mean()), mean_overshoot=float((share-budget).mean()),
                                         mean_selected_nodes=float(mask.sum(1).mean()),
                                         adjacent_jaccard=float((inter/union).mean()) if len(union) else None)
    return out


def paired(scores, ref, y, areas, *, block=7, resamples=10_000, seed=0):
    validate(scores, y, areas)
    validate(ref, y, areas)
    n = len(y)
    if not 1 <= block <= n or not y.any() or resamples <= 0:
        raise ValueError('Need event days and enough contiguous observations for the block length')
    _, h, s = components(scores, y, areas)
    _, h0, s0 = components(ref, y, areas)
    totals = y.sum(1)

    def delta(idx):
        active = totals[idx] > 0
        event_days = active.sum(-1)
        divider = totals[idx].sum(-1)
        with np.errstate(divide='ignore', invalid='ignore'):
            return (h[idx].sum(-1)/(s[idx]*active).sum(-1) - h0[idx].sum(-1)/(s0[idx]*active).sum(-1))*event_days/divider

    rng = np.random.default_rng(seed)
    values = []
    for lo in range(0, resamples, 128):
        starts = rng.integers(0, n-block+1, (min(128, resamples-lo), (n+block-1)//block))
        idx = (starts[..., None]+np.arange(block)).reshape(len(starts), -1)[:, :n]
        values.extend(delta(idx).tolist())
    use = np.asarray(values)
    use = use[np.isfinite(use)]
    return dict(delta=float(delta(np.arange(n))), ci95=np.percentile(use, [2.5, 97.5]).tolist() if len(use) else None,
                block_days=block, draws=int(len(use)), requested_draws=resamples)
