"""Building footprint patches for v3_u2 (spec §5.5): 32×32 binary rasters of building
coverage per cell, metric local projection, frozen OSM snapshot. Cached to npz.
"""
from __future__ import annotations

import numpy as np

from ...common import OSM_BRONZE, log, path
from .kernels import CEN, COSLAT, KM, cell_grid, _cells


def footprint_patches(size: int = 32) -> np.ndarray:
    """[R, size, size] float32 building-coverage rasters over each cell's bounding box."""
    import h3
    import shapely
    from shapely import STRtree
    from pyrosm import OSM
    f = path("footprints.npz")
    if f.exists():
        return np.load(f)["patches"]
    osm = OSM(sorted(OSM_BRONZE.glob("snapshot=*/lima.osm.pbf"))[-1])
    bld = osm.get_buildings()
    log.info("phase2 footprints: %d buildings", len(bld))
    pts, _ = cell_grid()
    cells = _cells()
    R = len(cells)
    patches = np.zeros((R, size, size), np.float32)
    geoms = np.array(bld.geometry.to_list(), dtype=object)
    tree = STRtree(geoms)
    for i, cell in enumerate(cells):
        cx, cy = pts[i]                                   # metric cell centre
        half = 0.4                                        # km, ~ res-8 hexagon half-extent
        # metric grid -> lon/lat degrees (buildings stay in degree space; pip in degrees is
        # fine at sub-km scale)
        xs_m = np.linspace(cx - half, cx + half, size)
        ys_m = np.linspace(cy - half, cy + half, size)
        XXm, YYm = np.meshgrid(xs_m, ys_m)
        XX = XXm / (COSLAT * KM) + CEN[1]
        YY = YYm / KM + CEN[0]
        pad = 0.5 / (COSLAT * KM)
        pad_y = 0.5 / KM
        cand = tree.query(shapely.box(XX.min() - pad, YY.min() - pad_y,
                                      XX.max() + pad, YY.max() + pad_y))
        for j in cand:
            g = geoms[j]
            if not g.is_valid:
                g = g.buffer(0)
            if g.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            inside = np.asarray(shapely.contains_xy(g, XX.ravel(), YY.ravel()),
                                dtype=bool).reshape(size, size)
            patches[i][inside] = 1.0
        if i % 400 == 0:
            log.info("phase2 footprints: %d/%d cells", i, R)
    np.savez_compressed(f, patches=patches)
    cov = float((patches.sum((1, 2)) > 0).mean())
    dens = float(patches.mean())
    log.info("phase2 footprints: %.3f cells with buildings, mean patch density %.3f", cov, dens)
    return patches


if __name__ == "__main__":
    from ...common import setup_logging
    setup_logging()
    footprint_patches()
