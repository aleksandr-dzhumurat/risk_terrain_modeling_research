> Историческая спецификация. Сохранена для сопоставления замысла и реализации.
> Размеры тензоров, CLI и статусы ниже относятся к моменту составления плана.
> Действующие команды и контракты: [Lima research](../lima_research.md).
> В частности, текущая res8-сетка содержит 2 120 ячеек; Phase 2 настраивается env-переменными, а не предложенными в плане CLI-флагами.

# Прогноз вероятности преступления по H3-ячейкам и времени на основе контекста OSM

План реализации. Источник данных: точки преступлений (timestamp, lat, lon, тип). Контекст: дамп OSM (`.osm.pbf`). Пространственная единица: Uber H3.

---

## 0. Постановка задачи

**Таргет:** `y[c, t] = 1`, если в ячейке H3 `c` за временной слот `t` было ≥ 1 преступление, иначе `0`.
**Выход модели:** `P(y[c, t] = 1 | контекст карты, история)`, откалиброванная вероятность.

| Параметр | Значение по умолчанию | Комментарий |
|---|---|---|
| Разрешение H3 | **res 9** (~0.1 км², ребро ~174 м) | res 8 для MVP (меньше разреженность), res 10 для улиц / near-repeat |
| Временной слот | **3 часа** (8 слотов в сутки) | для MVP можно 1 день; 1 час почти всегда слишком разрежен |
| Горизонт прогноза | следующий слот(ы) / следующие сутки | |
| Типы преступлений | одна модель на «все», потом multi-task по типам | |

Почему вероятность, а не счётчик: на мелких ячейках и слотах счётчики почти всегда 0 или 1 (это отмечено и в HAGEN, AAAI 2022), поэтому подходит бинарная классификация с BCE/focal loss.

---

## 1. Структура проекта

```
crime_h3/
├── config.yaml
├── data/
│   ├── raw/            # crimes.parquet, region.osm.pbf, boundary.geojson
│   ├── interim/        # crimes_clean.parquet, cells.parquet
│   └── features/       # static_features.parquet, panel.parquet, graph.npz
├── src/
│   ├── prep_crimes.py      # шаг 2
│   ├── build_cells.py      # шаг 3
│   ├── osm_features.py     # шаг 4
│   ├── build_graph.py      # шаг 5
│   ├── build_panel.py      # шаг 6
│   ├── baselines.py        # шаг 7
│   ├── gnn/
│   │   ├── dataset.py
│   │   ├── model.py        # шаг 8
│   │   └── train.py
│   └── evaluate.py         # шаг 9
└── notebooks/
```

`config.yaml`:
```yaml
city: lima
h3_res: 9
slot_hours: 3
tz: America/Lima
train_end: "2025-12-31"
val_end:   "2026-03-31"
test_end:  "2026-06-30"
history_slots: 56        # 7 дней * 8 слотов
poi_radii_k: [0, 1, 2]   # k-ring для агрегации POI
osm_pbf: data/raw/peru-lima.osm.pbf
boundary: data/raw/lima_boundary.geojson
```

Зависимости:
```
h3>=4.0  pandas  pyarrow  geopandas  shapely>=2  pyrosm  osmnx  networkx
lightgbm  scikit-learn  torch  torch_geometric
```

> Код ниже использует **API h3 v4** (`latlng_to_cell`, `grid_disk`, `cell_to_boundary`, ...). В v3 названия функций другие.

---

## 2. Подготовка точек преступлений

Входная схема `crimes.parquet`: `event_id, ts (UTC или локальное), lat, lon, crime_type`.

Обязательные проверки:
1. **Фейковые координаты.** Точки в центроиде района, комиссарии или (0,0). В перуанских данных SIDPOL у ~66% записей по Лиме нет собственной координаты (`ESTADO_COORD = 'CERO_AMBAS'`): их **исключаем из точек**, но учитываем в весе района (см. ниже).
2. **Дубликаты:** одно событие часто записано несколько раз (одинаковые ts+координаты+тип).
3. **Часовой пояс:** все признаки времени считаем в локальном времени.
4. **Дата события ≠ дата заявления:** если есть обе, берём дату события.

```python
# src/prep_crimes.py
import pandas as pd, numpy as np, h3, yaml

cfg = yaml.safe_load(open("config.yaml"))
df = pd.read_parquet("data/raw/crimes.parquet")

df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(cfg["tz"])
df = df.dropna(subset=["lat", "lon"])
df = df[(df.lat != 0) & (df.lon != 0)]

# 1) выкидываем "стопки": координаты, на которых лежит аномально много событий
coord_cnt = df.groupby([df.lat.round(5), df.lon.round(5)]).size()
stack = coord_cnt[coord_cnt > coord_cnt.quantile(0.999)].index
is_stack = pd.MultiIndex.from_arrays([df.lat.round(5), df.lon.round(5)]).isin(stack)
df = df[~is_stack]                      # (опционально: флаг вместо удаления)

# 2) дедуп
df = df.drop_duplicates(subset=["ts", "lat", "lon", "crime_type"])

# 3) H3 + слот
res, slot_h = cfg["h3_res"], cfg["slot_hours"]
df["cell"] = [h3.latlng_to_cell(a, b, res) for a, b in zip(df.lat, df.lon)]
df["slot_start"] = df["ts"].dt.floor(f"{slot_h}h")

df.to_parquet("data/interim/crimes_clean.parquet")
```

**Поправка на недостающие координаты (опционально).** Если известно, что в районе `d` координата есть только у доли `p_d` событий, считаем вес `w_d = 1/p_d` и используем его как `sample_weight` для позитивов из этого района, либо как отдельный признак «надёжность разметки».

---

## 3. Сетка H3 над регионом

```python
# src/build_cells.py
import geopandas as gpd, h3, pandas as pd, yaml
from shapely.geometry import Polygon

cfg = yaml.safe_load(open("config.yaml"))
res = cfg["h3_res"]

boundary = gpd.read_file(cfg["boundary"]).to_crs(4326).union_all()
polys = [boundary] if boundary.geom_type == "Polygon" else list(boundary.geoms)

cells = set()
for p in polys:
    cells |= set(h3.geo_to_cells(p.__geo_interface__, res))   # h3 v4: geo_to_cells

def cell_poly(c):
    return Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)])

gdf = gpd.GeoDataFrame({"cell": sorted(cells)},
                       geometry=[cell_poly(c) for c in sorted(cells)], crs=4326)
gdf["lat"], gdf["lon"] = zip(*[h3.cell_to_latlng(c) for c in gdf.cell])
gdf.to_parquet("data/interim/cells.parquet")
print(len(gdf), "cells")
```

Оценка объёма: Lima Metropolitana ≈ 2 800 км² → ~27 000 ячеек res 9. Ячейки без застройки (пустыня, горы, океан) отфильтровываем после шага 4 по `n_buildings == 0 and road_len == 0`, иначе они раздувают датасет нулями.

---

## 4. Статический контекст из OSM (признаки ячейки)

### 4.1 Извлечение слоёв

```python
# src/osm_features.py
from pyrosm import OSM
import geopandas as gpd, pandas as pd, numpy as np, h3, yaml

cfg = yaml.safe_load(open("config.yaml"))
osm = OSM(cfg["osm_pbf"])

pois = osm.get_pois(custom_filter={
    "amenity": True, "shop": True, "tourism": True, "leisure": True,
    "public_transport": True, "office": True, "healthcare": True,
})
roads = osm.get_network(network_type="all")      # линии дорог
buildings = osm.get_buildings()
landuse = osm.get_landuse()
```

### 4.2 Категории POI (с опорой на криминологию)

Группируем сотни OSM-значений в ~20–30 осмысленных групп («генераторы» и «аттракторы» преступности по Routine Activity Theory):

```python
POI_GROUPS = {
    "nightlife":   {"amenity": ["bar", "pub", "nightclub", "casino", "stripclub"]},
    "food":        {"amenity": ["restaurant", "fast_food", "cafe", "food_court"]},
    "alcohol_shop":{"shop": ["alcohol", "kiosk", "convenience"]},
    "retail":      {"shop": ["supermarket", "mall", "clothes", "mobile_phone",
                             "electronics", "department_store"]},
    "market":      {"amenity": ["marketplace"]},
    "atm_bank":    {"amenity": ["atm", "bank", "bureau_de_change"]},
    "transit":     {"amenity": ["bus_station"], "public_transport": ["station", "platform", "stop_position"]},
    "school":      {"amenity": ["school", "university", "college", "kindergarten"]},
    "health":      {"amenity": ["hospital", "clinic", "pharmacy"]},
    "police":      {"amenity": ["police"]},
    "worship":     {"amenity": ["place_of_worship"]},
    "parking":     {"amenity": ["parking", "parking_entrance"]},
    "fuel":        {"amenity": ["fuel"]},
    "hotel":       {"tourism": ["hotel", "hostel", "guest_house"]},
    "park":        {"leisure": ["park", "playground", "pitch", "sports_centre"]},
    "office":      {"office": None},       # None = любое значение
}

def assign_group(row):
    for g, rule in POI_GROUPS.items():
        for key, vals in rule.items():
            v = row.get(key)
            if v is not None and (vals is None or v in vals):
                return g
    return "other"

pois = pois.copy()
pois["geometry"] = pois.geometry.representative_point()
pois["group"] = pois.apply(assign_group, axis=1)
pois["cell"] = [h3.latlng_to_cell(p.y, p.x, cfg["h3_res"]) for p in pois.geometry]
```

### 4.3 Агрегация по ячейке и окрестности (k-ring)

```python
cells = gpd.read_parquet("data/interim/cells.parquet")
cell_set = set(cells.cell)

cnt = (pois.groupby(["cell", "group"]).size()
           .unstack(fill_value=0).add_prefix("poi_"))
cnt = cnt.reindex(cells.cell, fill_value=0)

def kring_sum(df, k):
    out = {}
    for c in df.index:
        nb = [n for n in h3.grid_disk(c, k) if n in df.index]
        out[c] = df.loc[nb].sum().values
    return pd.DataFrame.from_dict(out, orient="index", columns=[f"{col}_k{k}" for col in df.columns])

static = pd.concat([cnt.add_suffix("_k0"), kring_sum(cnt, 1), kring_sum(cnt, 2)], axis=1)

# Разнообразие POI (энтропия), mixed-use
p = cnt.div(cnt.sum(1).replace(0, np.nan), axis=0)
static["poi_entropy"] = -(p * np.log(p)).sum(1).fillna(0)
```

> `kring_sum` в цикле медленный. Для 30k ячеек это терпимо, для продакшена лучше переписать через разреженную матрицу смежности `A_k` (шаг 5): `X_k = A_k @ X`.

### 4.4 Дороги, здания, землепользование

```python
cells_m = cells.to_crs(32718)          # UTM 18S для Лимы; для другого города — свой UTM
roads_m = roads.to_crs(32718)
bld_m   = buildings.to_crs(32718)

# длина дорог по классам в ячейке
inter = gpd.overlay(roads_m[["highway", "geometry"]], cells_m[["cell", "geometry"]],
                    how="intersection", keep_geom_type=True)
inter["len"] = inter.length
road_feat = (inter.assign(hw=inter.highway.str.split(";").str[0])
                  .pivot_table(index="cell", columns="hw", values="len", aggfunc="sum", fill_value=0)
                  .add_prefix("road_len_"))
# оставить основные классы: primary, secondary, tertiary, residential, footway, service, ...

# здания: число, площадь застройки, средняя площадь
bld_m["area"] = bld_m.area
bld_m["geometry"] = bld_m.centroid
bj = gpd.sjoin(bld_m[["area", "geometry"]], cells_m[["cell", "geometry"]], predicate="within")
bld_feat = bj.groupby("cell").agg(n_buildings=("area", "size"),
                                  bld_area=("area", "sum"),
                                  bld_area_mean=("area", "mean"))
bld_feat["bld_coverage"] = bld_feat.bld_area / cells_m.set_index("cell").area

# landuse: доля площади по типам (residential, commercial, industrial, retail, ...)
```

### 4.5 Топология уличной сети (centrality)

```python
import osmnx as ox, networkx as nx
G = ox.graph_from_polygon(boundary, network_type="drive")       # или из pbf через pyrosm.to_graph
Gp = ox.project_graph(G)
bc = nx.betweenness_centrality(nx.Graph(Gp), k=2000, weight="length", seed=0)  # аппроксимация
nodes = ox.graph_to_gdfs(Gp, edges=False).to_crs(4326)
nodes["bc"] = nodes.index.map(bc)
nodes["cell"] = [h3.latlng_to_cell(p.y, p.x, cfg["h3_res"]) for p in nodes.geometry]
topo = nodes.groupby("cell").agg(bc_max=("bc", "max"), bc_mean=("bc", "mean"),
                                 n_intersections=("bc", "size"))
```

### 4.6 Итог

```python
static = (static.join(road_feat, how="left").join(bld_feat, how="left")
                .join(topo, how="left").fillna(0))
static = np.log1p(static)            # счётчики сильно скошены
static.to_parquet("data/features/static_features.parquet")
```

Опционально, **эмбеддинги регионов** (RegionDCL, KDD 2023; код: github.com/LightChaser666/RegionDCL). Обучаются на контурах зданий и POI из OSM, регионы задаются вашими H3-ячейками. Полученный вектор (~64 dim) конкатенируем к `static`.

Внешние признаки, если доступны: население (WorldPop / Kontur Population, тоже на H3), уровень бедности района (INEI), освещённость (VIIRS nightlights), плотность поездок или спроса inDrive по ячейке и часу как прокси потока людей (**самый сильный ожидаемый признак после истории**).

---

## 5. Граф ячеек

Узлы — ячейки H3. Рёбра трёх типов (можно объединить в одну взвешенную матрицу или передавать как multi-relational):

| Тип ребра | Как строим | Смысл |
|---|---|---|
| `adj` | `grid_disk(c, 1)` (6 соседей) | пространственная близость, near-repeat |
| `road` | число или длина дорог, пересекающих границу между ячейками | реальная связность (реки, магистрали, заборы режут смежность) |
| `poi_sim` | kNN (k=10) по косинусу static-признаков | функционально похожие районы (как в HAGEN / ST-SHN) |

```python
# src/build_graph.py
import numpy as np, pandas as pd, h3, scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

cells = pd.read_parquet("data/interim/cells.parquet").cell.tolist()
idx = {c: i for i, c in enumerate(cells)}
N = len(cells)

# adj
rows, cols = [], []
for c in cells:
    for n in h3.grid_disk(c, 1):
        if n != c and n in idx:
            rows.append(idx[c]); cols.append(idx[n])
A_adj = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N)).tocsr()

# road: для каждого ребра дороги (u,v) из osmnx берём ячейки концов
# если cell(u) != cell(v) и они соседи -> +length
def road_adjacency(G_edges_gdf, res):
    r, c_, w = [], [], []
    for (u, v, _), row in G_edges_gdf.iterrows():
        cu = h3.latlng_to_cell(row.u_lat, row.u_lon, res)
        cv = h3.latlng_to_cell(row.v_lat, row.v_lon, res)
        if cu != cv and cu in idx and cv in idx:
            r += [idx[cu], idx[cv]]; c_ += [idx[cv], idx[cu]]; w += [row.length] * 2
    return sp.coo_matrix((w, (r, c_)), shape=(N, N)).tocsr()

# poi_sim
X = pd.read_parquet("data/features/static_features.parquet").reindex(cells).values
nn = NearestNeighbors(n_neighbors=11, metric="cosine").fit(X)
_, nbr = nn.kneighbors(X)
r = np.repeat(np.arange(N), 10); c_ = nbr[:, 1:].ravel()
A_sim = sp.coo_matrix((np.ones_like(r, dtype=float), (r, c_)), shape=(N, N)).tocsr()

sp.save_npz("data/features/A_adj.npz", A_adj)
sp.save_npz("data/features/A_sim.npz", A_sim)
# A_road -> аналогично
```

Как edge_index для PyG:
```python
from torch_geometric.utils import from_scipy_sparse_matrix
edge_index, edge_weight = from_scipy_sparse_matrix(A_adj + A_road_norm)
```

---

## 6. Панель «ячейка × слот» и динамические признаки

### 6.1 Каркас

Полная панель `N × T`: 27k ячеек × 8 слотов × 365 дней ≈ 80M строк в год. Для GBM это много, поэтому:
- **для GBM:** все позитивы + сэмпл негативов (например, 5%) с `sample_weight = 1/rate`, либо коррекция вероятностей после обучения;
- **для GNN:** храним плотный тензор `Y[T, N]` (uint8, 80M байт/год, нормально) и считаем признаки «на лету».

```python
# src/build_panel.py
import pandas as pd, numpy as np, yaml
cfg = yaml.safe_load(open("config.yaml"))
crimes = pd.read_parquet("data/interim/crimes_clean.parquet")
cells = pd.read_parquet("data/interim/cells.parquet").cell.tolist()
idx = {c: i for i, c in enumerate(cells)}

slots = pd.date_range(crimes.slot_start.min(), crimes.slot_start.max(),
                      freq=f"{cfg['slot_hours']}h", tz=cfg["tz"])
sidx = {s: i for i, s in enumerate(slots)}

Y = np.zeros((len(slots), len(cells)), dtype=np.uint8)
c = crimes[crimes.cell.isin(idx)]
np.add.at(Y, (c.slot_start.map(sidx).values, c.cell.map(idx).values), 1)
Ybin = (Y > 0).astype(np.uint8)
np.save("data/features/Y_counts.npy", Y)
np.save("data/features/Y_bin.npy", Ybin)
pd.Series(slots).to_frame("slot_start").to_parquet("data/features/slots.parquet")
```

### 6.2 Динамические признаки (строго из прошлого, без утечки)

| Признак | Описание |
|---|---|
| `lag_1..lag_8` | события в ячейке в предыдущих слотах |
| `cnt_7d, cnt_30d, cnt_90d, cnt_365d` | скользящие суммы |
| `cnt_same_slot_4w` | события в тот же слот суток за последние 4 недели |
| `nbr_cnt_7d` | сумма по k=1 соседям (`A_adj @ cnt_7d`) |
| `nbr2_cnt_30d` | по k=2 |
| `hours_since_last` | время с последнего события в ячейке и у соседей (near-repeat) |
| `ewm_cnt` | экспоненциальное сглаживание (half-life 7 и 30 дней) |
| `slot_of_day, dow, month, is_holiday, is_payday` | календарь (`is_payday`: 15-е и последнее число месяца, актуально для LatAm) |
| `demand_inDrive[c, t-1]` | если есть: заказы и активные водители в ячейке (прокси потока людей) |

```python
def rolling_counts(Y, w):
    """Y[T,N] -> сумма за предыдущие w слотов (не включая текущий)."""
    # cs[t] = сумма Y[0..t-1]; признак для слота t = cs[t] - cs[max(0, t-w)]
    cs = np.vstack([np.zeros((1, Y.shape[1]), dtype=np.float32),
                    np.cumsum(Y, axis=0, dtype=np.float32)])
    T = Y.shape[0]
    t = np.arange(T)
    return cs[t] - cs[np.maximum(0, t - w)]

slots_per_day = 24 // cfg["slot_hours"]
F_7d   = rolling_counts(Y, 7 * slots_per_day)
F_30d  = rolling_counts(Y, 30 * slots_per_day)
F_nbr7 = (A_adj_norm @ F_7d.T).T          # соседи
```

---

## 7. Бейзлайны (обязательно до GNN)

Каждый следующий уровень должен побить предыдущий на валидации, иначе дальше не идём.

1. **Historical rate:** `P = частота событий в ячейке в тот же slot_of_day × dow за последние N недель`.
2. **KDE / ProMap:** пространственно-временное ядро по прошлым событиям (классика predictive policing).
3. **LightGBM на static + dynamic признаках.** Основной бейзлайн. Признаки соседей (`nbr_*`) уже дают GBM «одношаговую свёртку графа», и его часто трудно побить.

```python
# src/baselines.py (GBM)
import lightgbm as lgb
params = dict(objective="binary", learning_rate=0.05, num_leaves=127,
              min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1)
dtr = lgb.Dataset(X_tr, y_tr, weight=w_tr)
dva = lgb.Dataset(X_va, y_va, weight=w_va)
m = lgb.train(params, dtr, 3000, valid_sets=[dva],
              callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])

# если негативы сэмплированы с долей r: поправка логита
# p_true = p / (p + (1 - p) / r)
```

SHAP по GBM даёт первый ответ на вопрос «какие элементы карты связаны с риском»; это полезно и бизнесу, и для sanity check.

---

## 8. ST-GNN

### 8.1 Архитектура (MVP)

```
static_x[N, Fs] ──► MLP ──► h_static[N, d]
                                  │
dyn_x[T_hist, N, Fd] ─► per-step Linear ─┐
                                         ▼
               for t in T_hist:  h_t = GRUCell( GAT(x_t ⊕ h_static, edge_index), h_{t-1} )
                                         │
                                         ▼
                         head: MLP(h_T ⊕ h_static ⊕ time_emb(t+1)) ─► logit[N, H]
```

- Пространство: `GATv2Conv` по объединённому графу (`adj + road`), опционально второй слой по `poi_sim`.
- Время: GRU по истории (`history_slots = 56`, т.е. 7 дней по 3 часа).
- Выход: логиты на `H` будущих слотов (например, H = 8, следующие сутки).
- Улучшения второго этапа: адаптивная матрица смежности (Graph WaveNet / HAGEN), multi-task по типам преступлений, гиперграфы (ST-SHN / ST-HSL).

```python
# src/gnn/model.py
import torch, torch.nn as nn
from torch_geometric.nn import GATv2Conv

class STCrimeGNN(nn.Module):
    def __init__(self, f_static, f_dyn, d=64, horizon=8, heads=4, n_slot_types=56):
        super().__init__()
        self.static_enc = nn.Sequential(nn.Linear(f_static, d), nn.ReLU(), nn.Linear(d, d))
        self.dyn_enc = nn.Linear(f_dyn, d)
        self.gat = GATv2Conv(2 * d, d // heads, heads=heads, edge_dim=1, dropout=0.1)
        self.gru = nn.GRUCell(d, d)
        self.slot_emb = nn.Embedding(n_slot_types, 16)      # slot_of_day * dow
        self.head = nn.Sequential(nn.Linear(2 * d + 16, d), nn.ReLU(), nn.Linear(d, horizon))

    def forward(self, x_static, x_dyn, edge_index, edge_weight, next_slot_type):
        # x_static [N, Fs], x_dyn [T, N, Fd], next_slot_type [N] (или скаляр, broadcast)
        hs = self.static_enc(x_static)
        h = torch.zeros_like(hs)
        for t in range(x_dyn.shape[0]):
            z = torch.cat([self.dyn_enc(x_dyn[t]), hs], dim=-1)
            z = torch.relu(self.gat(z, edge_index, edge_attr=edge_weight.unsqueeze(-1)))
            h = self.gru(z, h)
        te = self.slot_emb(next_slot_type)
        return self.head(torch.cat([h, hs, te], dim=-1))     # logits [N, H]
```

### 8.2 Датасет и обучение

Одно обучающее окно — один «снимок» всего графа. При N ≈ 27k и T_hist = 56 это помещается на одну GPU. Если не помещается, используем подграфы через `NeighborLoader` / кластеризацию H3-родителями (res 6–7).

```python
# src/gnn/dataset.py
class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, X_dyn, Y, t_indices, hist, horizon):
        self.X, self.Y, self.t, self.hist, self.H = X_dyn, Y, t_indices, hist, horizon
    def __len__(self): return len(self.t)
    def __getitem__(self, i):
        t = self.t[i]                                         # t = первый прогнозируемый слот
        x = self.X[t - self.hist:t]                           # [hist, N, Fd]
        y = self.Y[t:t + self.H].T                            # [N, H]
        return torch.as_tensor(x), torch.as_tensor(y, dtype=torch.float32), t
```

```python
# src/gnn/train.py (фрагмент)
pos_rate = Y_train.mean()
crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos_rate) / pos_rate).clamp(max=50))
# альтернатива: focal loss (gamma=2), часто стабильнее при сильном дисбалансе

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
for epoch in range(50):
    model.train()
    for x, y, t in train_loader:                  # batch_size=1 (один снимок графа)
        x, y = x[0].to(dev), y[0].to(dev)
        logits = model(Xs, x, edge_index, edge_weight, slot_type_of(t))
        loss = crit(logits, y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    val_metrics = evaluate(model, val_loader)     # PAI@k, PR-AUC; early stopping по PAI@5%
```

После обучения калибруем вероятности (isotonic или Platt) на валидации: `pos_weight` смещает их.

---

## 9. Оценка

### 9.1 Разбиение: только по времени

```
|------ train ------|-- gap 1 нед --|--- val ---|-- gap --|--- test ---|
```
Gap нужен, чтобы rolling-признаки валидации не пересекались с таргетом трейна. Никакого случайного split по строкам.

Дополнительно: **spatial holdout** (часть родительских H3 res 6 целиком в тест), чтобы проверить перенос контекста карты в районы без истории. Это особенно важно, если модель потом переносим в другие города и страны.

### 9.2 Метрики

| Метрика | Зачем |
|---|---|
| **Hit rate@k%**: доля событий, попавших в top-k% ячеек слота (k = 1, 5, 10) | стандарт predictive policing, понятна бизнесу |
| **PAI@k** = hit_rate / (доля площади) | нормировка на площадь, сравнимо между городами |
| **PR-AUC** | при сильном дисбалансе информативнее ROC-AUC |
| **Brier / ECE, reliability plot** | нужна именно *вероятность* |
| Стабильность top-k между соседними слотами | слишком прыгающая карта неюзабельна |

```python
# src/evaluate.py
def hit_rate_pai(p, y, k=0.05):
    """p, y: [T, N]. Возвращает средние hit rate и PAI по слотам с событиями."""
    n_top = max(1, int(k * p.shape[1]))
    hrs = []
    for pt, yt in zip(p, y):
        if yt.sum() == 0: continue
        top = np.argpartition(-pt, n_top)[:n_top]
        hrs.append(yt[top].sum() / yt.sum())
    hr = float(np.mean(hrs))
    return hr, hr / k
```

### 9.3 Абляции (то, ради чего вообще используем OSM)

1. только история (без static);
2. история + POI;
3. + дороги/здания/centrality;
4. + граф (GNN vs GBM с `nbr_*`);
5. + эмбеддинги RegionDCL;
6. + спрос inDrive.

---

## 10. Риски и оговорки

- **Смещение разметки.** Данные — это *заявления* в полицию. Модель частично учит, где чаще заявляют и где больше патрулей, а не где больше преступлений. Нельзя интерпретировать её как «опасность района» без этой оговорки.
- **Feedback loop.** Если по предсказаниям изменится поведение (маршруты, патрули), распределение данных сдвинется. Мониторим дрейф.
- **Неточные координаты.** «Стопки» в центроидах района или в комиссарии нужно чистить (шаг 2), иначе модель выучит адрес комиссарии.
- **Разреженность.** Если на res 9 + 3 часа позитивов < 0.1%, переходим на res 8 или 6-часовые слоты, либо предсказываем на res 8 и детализируем до res 9 через static-контекст.
- **Перенос между городами и странами.** Для стран без точечных данных (Сербия, Черногория) модель, обученная на Перу, переносится только через static-контекст OSM. Нужна калибровка на национальных или районных агрегатах; без проверки результату доверять нельзя.
- **Этика и PII.** Не храним адреса и персональные данные, только агрегаты по ячейкам. Перед использованием в продукте (например, предупреждения водителям) нужно отдельно согласовать формат, чтобы не стигматизировать районы.

---

## 11. План работ

| # | Этап | Результат | Оценка |
|---|---|---|---|
| 1 | Очистка точек, H3, панель (шаги 2, 3, 6) | `Y_bin.npy`, отчёт о качестве данных | 2–3 дня |
| 2 | OSM static-признаки (шаг 4) | `static_features.parquet` | 2–3 дня |
| 3 | Граф (шаг 5) | `A_adj`, `A_road`, `A_sim` | 1 день |
| 4 | Бейзлайны 1–3 + оценка (шаги 7, 9) | таблица метрик, SHAP | 3 дня |
| 5 | ST-GNN MVP (шаг 8) | модель, сравнение с GBM | 4–5 дней |
| 6 | Абляции, калибровка, spatial holdout | финальный отчёт | 2–3 дня |
| 7 | (опц.) RegionDCL, multi-task, адаптивный граф | улучшения | по результатам |

Критерий успеха MVP: GNN или GBM выигрывает у historical rate по PAI@5% на тесте с отрывом не меньше X% (X фиксируем после этапа 4). Абляция показывает ненулевой вклад OSM-признаков.

---

## 12. Логирование экспериментов

GNN и абляции (§8, §9.3) дают десятки запусков. Метрики по эпохам (loss, val PAI@5%, PR-AUC) должны сохраняться вне процесса обучения, чтобы запуски можно было сравнивать.

TensorBoard-логи — это обычные event-файлы, их можно смотреть тем же TensorBoard. При запуске в облаке файлы сначала нужно перенести из контейнера туда, где они переживут завершение джобы. В Nebius это Object Storage (S3-совместимый). **Это обязательно:** после завершения джобы Serverless AI освобождает ресурсы и удаляет контейнерный диск, и всё, что осталось только на нём, пропадает. При локальном запуске (Mac) шаг синхронизации не нужен: достаточно `tensorboard --logdir /tmp/tb`.

### 12.1 Пишем логи и синхронизируем в бакет

Самый надёжный способ: `SummaryWriter` пишет локально, а фоновый поток периодически копирует папку в бакет.

```python
# src/gnn/train.py
from torch.utils.tensorboard import SummaryWriter
import os, subprocess, threading, time

RUN = os.environ.get("JOB_ID", "local")
LOGDIR = f"/tmp/tb/{RUN}"
DEST = f"s3://my-tb-bucket/crime-h3/{RUN}"
S3 = ["--endpoint-url", "https://storage.eu-north1.nebius.cloud"]   # регион вашего проекта

def sync():
    subprocess.run(["aws", "s3", "sync", LOGDIR, DEST, *S3, "--only-show-errors"])

def sync_loop(every=60):
    while True:
        time.sleep(every); sync()

writer = SummaryWriter(LOGDIR)
threading.Thread(target=sync_loop, daemon=True).start()
try:
    for epoch in range(n_epochs):
        ...
        writer.add_scalar("loss/train", loss, epoch)
        writer.add_scalar("val/pai5", pai5, epoch)
finally:
    writer.close()
    sync()            # финальный flush обязателен
```

Ключи доступа к бакету (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` сервисного аккаунта) передаются в джобу через переменные окружения или секреты, но не через код и не через `config.yaml`.

### 12.2 Где смотреть

| Вариант | Как | Когда подходит |
|---|---|---|
| **Локальный TensorBoard** | `aws s3 sync s3://my-tb-bucket/crime-h3 ./tb --endpoint-url https://storage.eu-north1.nebius.cloud && tensorboard --logdir ./tb` | смотрите сами, самый простой вариант. Во время обучения sync можно запускать в цикле (`watch -n 60 ...`) |
| **Смонтировать бакет** | Mountpoint for S3 (только Linux): `mount-s3 my-tb-bucket ./tb --endpoint-url https://storage.eu-north1.nebius.cloud:443`, затем `tensorboard --logdir ./tb` | без ручного sync, данные видны почти вживую |
| **TensorBoard в облаке Nebius** | поднять TensorBoard в DevPod или в маленьком Serverless Endpoint, логи читать из бакета | если графики нужно показывать команде по ссылке |

### 12.3 Альтернатива: MLflow

В Nebius есть Managed Service for MLflow: tracking server и база метаданных работают в управляемом кластере, артефакты лежат в бакете Object Storage. Для одиночных экспериментов TensorBoard достаточно. Но если запусков будет много (абляции §9.3, перебор гиперпараметров GNN), сравнивать их в MLflow заметно удобнее: таблица запусков, фильтры по параметрам, model registry. Можно писать в оба: скаляры в MLflow, а TensorBoard оставить для детальных графиков (гистограммы весов, PR-кривые).

Источники:
- [Nebius: Serverless AI jobs quickstart](https://docs.nebius.com/serverless/quickstart/jobs)
- [Nebius: Object Storage через AWS CLI](https://docs.nebius.com/object-storage/interfaces/aws-cli)
- [Nebius: Mountpoint for S3](https://docs.nebius.com/object-storage/interfaces/mountpoint-s3)
- [Nebius: Managed MLflow quickstart](https://docs.nebius.com/mlflow/quickstart)

---

## 13. Литература

### 13.1 Граф уличной сети (узел = сегмент улицы)
Ближе всего к задаче «конкретное место в конкретное время». Граф строится прямо из OSM (`osmnx`). Пригодится, если со временем перейдём с H3 на сегменты улиц или добавим уличные признаки в ячейки (шаг 4.5).

- **GLDNet**: gated localised diffusion network for network-level crime forecasting (UCL, Zhang & Cheng). Сравнение с сетевым KDE (NTKDE, Rosser et al. 2017) — сильный классический бейзлайн.
- **Graph Representation Learning for Street-Level Crime Prediction** (Gu, Sui, Chen; IJGI 2024, 13(7):229). Гетерогенная сеть «улицы + городские объекты», эмбеддинги через link prediction. Эмбеддинги с объектами дают больший вклад, чем чисто топологические.
- **Deep Spatio-Temporal GAT for Street-Level 110 Call Incident Prediction** (Sui, Chen, Gu; Applied Sciences 2024, 14(20):9334). GAT на уличной сети.
- **RW-STGCN**: Road-Weighted ST-GCN for street crime (J. Geo-inf. Sci. 2023, 25(10)). Веса доступности и затухание по расстоянию, кражи в Чикаго.
- **Street Segment Risk Score (SSRS)** + Graph WaveNet / STGCN (Hakyemez & Badur, 2026, doi:10.1007/s12061-025-09789-6). Дневные и внутридневные hotspot-модели, теоретический environmental risk + GNN.
- **Takizawa & Tanaka**: GCN по сегментам улиц в Осаке с 3D-зданиями и пешеходным потоком, интерпретация через integrated gradients (Jxiv preprint).

### 13.2 Точечные процессы + GNN (непрерывные время и место)
Если нужна интенсивность λ(t, x), а не счётчики по ячейкам. Хорошо моделирует near-repeat.

- **Spatio-Temporal-Network Point Processes for Modeling Crime Events with Landmarks** (Dong, Mateu, Xie; arXiv:2409.10882). События лежат на рёбрах уличной сети, расстояния считаются по сети, GAT учит взаимодействия между метками; landmarks и функциональные зоны используются как контекст.

### 13.3 Граф регионов: ST-GNN на сетке или районах
Основная линия ML-конференций, прямой аналог нашего шага 8 (узлы = H3-ячейки). Стандартные датасеты: Chicago, NYC.

- **HAGEN**: Homophily-Aware Graph Convolutional Recurrent Network for Crime Forecasting (AAAI 2022, arXiv:2109.12846). Обучаемый граф + диффузионная свёртка + GRU. Паттерны преступности не совпадают ни с географической близостью, ни с похожестью POI, поэтому граф лучше обучать; на мелких ячейках задача — классификация.
- **ST-SHN** (Xia et al., IJCAI 2021). Spatial-temporal sequential hypergraph network.
- **ST-HSL**: Spatial-Temporal Hypergraph Self-Supervised Learning for Crime Prediction (ICDE 2022, arXiv:2204.08587).
- **GraphST** (arXiv:2306.10683), **AutoST** (arXiv:2305.03920). Контрастивное предобучение графа регионов по POI и мобильности, crime — один из downstream-таргетов.
- Классика и общие ST-бейзлайны: CrimeForecaster, DeepCrime / MiST (Huang et al.), STGCN, DCRNN, Graph WaveNet, MTGNN.

### 13.4 Эмбеддинги регионов из OSM (контекст карты как признаки)
Предобучаются отдельно и подаются в любую модель из 13.1–13.3 (наш шаг 4.6).

- **RegionDCL**: Urban Region Representation Learning with OpenStreetMap Building Footprints (KDD 2023). Контуры зданий + POI из OSM, работает с произвольным разбиением на регионы (подходит для H3). Код: github.com/LightChaser666/RegionDCL
- **Crime Spatiotemporal Prediction Through Urban Region Representation by Using Building Footprints** (BDCC 2025, 9(12):301). Эмбеддинги RegionDCL → граф регионов → прогноз 4 типов преступлений, абляции по вкладу зданий. Готовый рецепт «OSM → эмбеддинг → прогноз».
- **RGSCL**: Urban region representation learning via dual spatial contrasts (Qin et al.). Многоракурсные графы из POI, зданий и пространственной близости.
- Универсальные эмбеддинги регионов, где crime часто идёт downstream-таргетом: HAFusion, UrbanVerse (arXiv:2602.15750), «Less is More» multimodal region representation (arXiv:2505.18178).
