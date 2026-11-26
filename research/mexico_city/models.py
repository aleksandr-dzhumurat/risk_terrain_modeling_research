"""Matched history/environment/graph models with day-chunked fitting and prediction."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dataset import ewm


class Forecast(nn.Module):
    def __init__(self, method, width, features, graph):
        super().__init__()
        self.method, self.graph = method, graph
        self.encoder = nn.GRU(1, width, batch_first=True) if method == 'gru' else nn.Sequential(
            nn.Conv1d(1, width, 3, padding=2), nn.GELU(), nn.Conv1d(width, width, 3, dilation=2, padding=4), nn.GELU())
        self.context = nn.Sequential(nn.Linear(width + features + 3, width), nn.GELU())
        self.mix = nn.Linear(width, width, bias=False) if graph != 'none' else None
        self.head = nn.Linear(width, 1)

    def forward(self, x, static, calendar, edge):
        days, nodes, window = x.shape
        if self.method == 'gru':
            _, hidden = self.encoder(x.reshape(days*nodes, window, 1))
            h = hidden[-1]
        else:
            h = self.encoder(x.reshape(days*nodes, 1, window))[:, :, window-1]
        h = self.context(torch.cat([h.reshape(days, nodes, -1), static.expand(days, -1, -1),
                                    calendar[:, None, :].expand(-1, nodes, -1)], dim=-1))
        if self.graph != 'none':
            if self.graph == 'self':
                neighbors = h
            elif self.graph == 'dense':
                neighbors = (h.sum(1, keepdim=True) - h) / max(1, nodes-1)
            else:
                src, dst = edge
                deg = torch.bincount(dst, minlength=nodes).clamp_min(1)
                neighbors = torch.zeros_like(h).index_add_(1, dst, h[:, src]) / deg[None, :, None]
            h = F.gelu(h + self.mix(neighbors))
        return F.softplus(self.head(h).squeeze(-1)) + 1e-6


def day_chunks(days, size):
    for i in range(0, len(days), size):
        yield days[i:i+size]


def fit(panel, config, train, evaluate, out):
    method, length = config['method'], config.get('window', 28)
    y = panel.total
    hist_days = (panel.split == 0) & panel.observed
    if method == 'static':
        return np.tile(y[hist_days].mean(0), (len(evaluate), 1))
    if method == 'weekday':
        weekday = panel.calendar[:, 0]
        means = {i: y[hist_days & (weekday == i)].mean(0) if np.any(hist_days & (weekday == i)) else y[hist_days].mean(0)
                 for i in range(7)}
        return np.stack([means[weekday[t]] for t in evaluate])
    if method == 'ewm':
        return ewm(panel)[evaluate]

    seed = config.get('seed', 0)
    rng = np.random.default_rng(seed)
    use_osm = config.get('osm', False)
    if use_osm and not panel.static.shape[1]:
        raise ValueError('This arm requires a pinned OSM snapshot')
    static = panel.static.copy() if use_osm else np.empty((y.shape[1], 0), dtype=np.float32)
    if use_osm:
        # Geography/features are fixed before the split; no target or date-dependent scaling.
        static = (static - static.mean(0)) / np.maximum(static.std(0), 1e-6)
    if config.get('shuffle_osm'):
        if not use_osm:
            raise ValueError('shuffle_osm requires OSM')
        static = static[rng.permutation(len(static))]
    cal = np.column_stack([np.sin(2*np.pi*panel.calendar[:, 0]/7), np.cos(2*np.pi*panel.calendar[:, 0]/7),
                           panel.calendar[:, 2]]).astype(np.float32)
    if method == 'poisson':
        from sklearn.linear_model import PoissonRegressor

        if not use_osm:
            raise ValueError('Poisson RTM baseline needs OSM features')
        # For fixed features, training on per-node daily means is equivalent to the full day panel.
        model = PoissonRegressor(alpha=config.get('alpha', .1), max_iter=300).fit(static, y[train].mean(0))
        import joblib
        joblib.dump(model, out / 'model.joblib')
        return np.tile(model.predict(static), (len(evaluate), 1))
    if method == 'lightgbm':
        from lightgbm import LGBMRegressor

        def table(ts):
            return np.concatenate([np.column_stack((panel.history(int(t), length), static,
                                                    np.broadcast_to(cal[t], (y.shape[1], 3)))) for t in ts])
        size = len(train)*y.shape[1]*(length+static.shape[1]+3)*4
        if size > config.get('max_design_bytes', 512 << 20):
            raise ValueError(f'LightGBM design needs at least {size} bytes before concatenation; benchmark and budget explicitly')
        model = LGBMRegressor(objective='poisson', n_estimators=config.get('trees', 100), n_jobs=2,
                              random_state=seed, verbosity=-1)
        model.fit(table(train), y[train].ravel())
        model.booster_.save_model(str(out / 'model.txt'))
        return np.concatenate([model.predict(table(chunk)).reshape(len(chunk), -1) for chunk in day_chunks(evaluate, 4)])
    if method not in ('gru', 'tcn'):
        raise ValueError(f'Unknown model: {method}')
    graph = config.get('graph', 'none')
    if graph not in ('none', 'self', 'physical', 'rewired', 'dense'):
        raise ValueError('Unknown graph control')
    edge = panel.edge
    if graph == 'rewired':
        edge = rng.permutation(y.shape[1])[edge]  # preserves edge count and degree distribution, not locations
        if y.shape[1] >= 4 and set(map(tuple, edge.T)) == set(map(tuple, panel.edge.T)):
            raise ValueError('Rewired control did not change graph edges')
    dev = torch.device(config.get('device', 'cpu'))
    if dev.type not in ('cpu', 'cuda') or (dev.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested device is not available; no silent fallback')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model = Forecast(method, config.get('width', 32), static.shape[1], graph).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=config.get('learning_rate', 0.001))
    st = torch.tensor(static, device=dev)
    ed = torch.tensor(edge, dtype=torch.long, device=dev)
    size, epochs = config.get('batch_days', 2), config.get('epochs', 5)
    if min(size, epochs) <= 0:
        raise ValueError('Positive epochs and batch size required')

    def forward(ts):
        x = torch.tensor(np.stack([panel.history(int(t), length) for t in ts]), device=dev)
        return model(x, st, torch.tensor(cal[ts], device=dev), ed)

    for _ in range(epochs):
        for ts in day_chunks(rng.permutation(train), size):
            opt.zero_grad()
            targets = torch.tensor(y[ts], dtype=torch.float32, device=dev)
            loss = F.poisson_nll_loss(forward(ts), targets, log_input=False)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    torch.save(model.state_dict(), out / 'model.pt')
    model.eval()
    with torch.no_grad():
        return np.concatenate([forward(ts).cpu().numpy() for ts in day_chunks(evaluate, size)])
