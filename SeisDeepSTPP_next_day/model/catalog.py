"""
ComCat catalog loader and coordinate helpers for SeisDeepSTPP → CSEP forecasting.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CATALOG_PATH = (
    Path(__file__).resolve().parents[2] / "Datasets" / "Comcat"
    / "data" / "Preprocessed_catalog" / "ComCat_catalog-1971.csv"
)



# we use the processed catalog directly, so we need to calculte the time_days here
def load_catalog(path: Path = CATALOG_PATH):
    """
    Load a preprocessed ComCat catalog CSV and add Unix-day time_days. (columns: id, time, longitude, latitude, magnitude, time_days, x, y).
    """
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["time_days"] = df["time"].astype("int64") / 1e9 / 86400.0
    df = df.sort_values("time_days").reset_index(drop=True)

    cols = [c for c in df.columns if c not in {"time_days", "x", "y"}]
    df = df[cols + ["time_days", "x", "y"]]
    return df

# extract the history for daily forecast
def history_window(
        catalog: pd.DataFrame, 
        t_days: float,
        seq_len: int,) -> pd.DataFrame:
    """
    Return the most-recent `seq_len` events strictly before `t_days`.
    """
    past = catalog[catalog["time_days"] < t_days]
    hist = past.iloc[-seq_len:].reset_index(drop=True) 
    return hist


def catalog_centroid(catalog: pd.DataFrame) -> tuple[float, float]:
    """
    Return (center_lat, center_lon) as the projection origin.
    """
    return float(catalog["latitude"].mean()), float(catalog["longitude"].mean())


def deg2rad(deg):
    return deg * np.pi / 180


def rad2deg(rad):
    return rad * 180 / np.pi


# This version is same to what is used in the catalog preprocessing (new_azimuthal_equidistant_projection function) and would be more precise.
def _azimuthal_equidistant(lat, lon, lat0, lon0, R=6371):
    """
    Forward azimuthal equidistant projection.
    Converts (lat, lon) to (x, y) with respect to a center (lat0, lon0).
    Parameters:
    - lat, lon: Coordinates to project (degrees)
    - lat0, lon0: Center of the projection (degrees)
    - R: Radius of the sphere (default: Earth radius in km)
    Returns:
    - x, y: Projected coordinates (km)
    """
    lat, lon, lat0, lon0 = map(deg2rad, [lat, lon, lat0, lon0])
    delta_lambda = lon - lon0
    c = np.arccos(np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(delta_lambda))
    k = np.where(c == 0, 0, R * c / np.sin(c))
    y = k * np.cos(lat) * np.sin(delta_lambda)
    x = k * (np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(delta_lambda))
    return x, y


def latlon_to_km(
    lat: np.ndarray,
    lon: np.ndarray,
    center_lat: float,
    center_lon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project geographic coordinates to km using azimuthal equidistant projection.
    """
    x, y = _azimuthal_equidistant(lat, lon, center_lat, center_lon)
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)
