"""One-off Phase 2 data preparation: road-distance matrix + SSRS fields (cached)."""
from crime_h3.common import setup_logging
from crime_h3.stshn.v3.kernels import road_cell_distances, ssrs_fields

setup_logging()
D = road_cell_distances()
import numpy as np
finite = np.isfinite(D)
print("road dist matrix:", D.shape, "finite share (<=5km):",
      round(float(finite.sum()) / D.shape[0] ** 2, 4))
s = ssrs_fields()
print("ssrs fields:", s.shape, s["group"].n_unique(), "groups x", s["bw"].n_unique(), "bw")
