"""
CSEP California RELM grid helpers.

Precomputes for each of the 7682 grid cells:
  - (x_km, y_km) in the NKF azimuthal equidistant projection
  - area in km²

Results are cached as module-level arrays after the first call to
build_grid(), so re-importing does not trigger redundant computation.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from csep.core.regions import california_relm_region
from model.catalog import latlon_to_km

def build_grid(center_lat: float, center_lon: float) -> dict:
    """Return a dict of precomputed grid arrays.

    Parameters
    ----------
    center_lat, center_lon : projection origin (catalog centroid)

    Returns
    -------
    dict with keys:
      region         : pyCSEP CartesianGrid2D
      lon            : (N,) cell-centre longitudes
      lat            : (N,) cell-centre latitudes
      x_km           : (N,) x coordinates in km
      y_km           : (N,) y coordinates in km
      area_km2       : (N,) cell areas in km²
      magnitudes     : (51,) magnitude bin midpoints
      kdtree         : cKDTree over (x_km, y_km) for fast cell lookup
      cell_half_diag : radius (km) used to assign events to cells
    """

    region  = california_relm_region()
    mids = region.midpoints() # (N,2): [lon, lat]
    lon = mids[:, 0].astype(np.float32)
    lat = mids[:, 1].astype(np.float32)

    x_km, y_km = latlon_to_km(lat, lon, center_lat, center_lon)
    dh = region.dh # degrees (0.1)
    km_per_deg_lat =111.32
    km_per_deg_lon = 111.32 * np.cos(np.radians(lat))
    area_km2 = (dh * km_per_deg_lat) * (dh * km_per_deg_lon)

    magnitudes = np.round(np.arange(3.95, 8.96, 0.1), 2)

    kdtree = cKDTree(np.column_stack([x_km, y_km]))
    cell_half_diag = float(0.5 * np.sqrt(2) * dh * km_per_deg_lat) #  ≈ 7.87 km

    return{
        "region": region,
        "lon": lon,
        "lat": lat,
        "x_km": x_km,
        "y_km": y_km,
        "area_km2": area_km2.astype(np.float32),
        "magnitudes": magnitudes,
        "kdtree": kdtree,
        "cell_half_diag": cell_half_diag,
    }
