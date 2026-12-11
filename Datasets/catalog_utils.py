"""Shared numerical and I/O helpers for the catalog notebooks.

Both forward projection implementations are retained to reproduce the original
catalog coordinates without changing their floating-point calculations.
"""

import numpy as np
import pandas as pd


def combine_csv_files(filenames, destination_path, chunksize=100000):
    with open(destination_path, 'w') as wfd:
        for i, f in enumerate(filenames):
            for chunk in pd.read_csv(f, chunksize=chunksize):
                chunk.to_csv(wfd, header=(i == 0), index=False)


def fmd(mag, mbin):
    mag = np.array(mag)
    mi = np.arange(min(np.round(mag/mbin)*mbin), max(np.round(mag/mbin)*mbin),mbin)

    nbm = len(mi)
    cumnbmag = np.zeros(nbm)
    nbmag = np.zeros(nbm)

    for i in range(nbm):
        cumnbmag[i] = sum((mag > mi[i]-mbin/2)) 
    cumnbmagtmp = np.append(cumnbmag,0)
    nbmag = abs(np.ediff1d(cumnbmagtmp))

    res = {'m':mi, 'cum':cumnbmag, 'noncum':nbmag}
    return res


def maxc(mag, mbin):
    FMD = fmd(mag, mbin)
    if len(FMD['noncum'])>0:
        Mc = FMD['m'][np.where(FMD['noncum']==max(FMD['noncum']))[0]][0]
    else:
        Mc = None
    return Mc


def deg2rad(deg):
    return deg * np.pi / 180


def rad2deg(rad):
    return rad * 180 / np.pi


def azimuthal_equidistant_projection(latitude, longitude, center_latitude, center_longitude):
    R = 6371  # Earth's radius in kilometers
    phi1 = np.radians(center_latitude)
    phi2 = np.radians(latitude)
    delta_lambda = np.radians(longitude - center_longitude)

    delta_sigma = np.arccos(np.sin(phi1) * np.sin(phi2) + np.cos(phi1) * np.cos(phi2) * np.cos(delta_lambda))
    azimuth = np.arctan2(np.sin(delta_lambda), np.cos(phi1) * np.tan(phi2) - np.sin(phi1) * np.cos(delta_lambda))

    x = R * delta_sigma * np.cos(azimuth)
    y = R * delta_sigma * np.sin(azimuth)
    return x, y


def new_azimuthal_equidistant_projection(lat, lon, lat0, lon0, R=6371):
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


def azimuthal_equidistant_inverse(x, y, lat0, lon0, R=6371):
    """
    Inverse azimuthal equidistant projection.
    Converts (x, y) back to (lat, lon) from a center (lat0, lon0).
    Parameters:
    - x, y: Projected coordinates (km)
    - lat0, lon0: Center of the projection (degrees)
    - R: Radius of the sphere (default: Earth radius in km)
    Returns:
    - lat, lon: Geographic coordinates (degrees)
    """
    lat0, lon0 = deg2rad(lat0), deg2rad(lon0)
    r = np.sqrt(x**2 + y**2)
    c = r / R
    lat = np.where(r == 0, lat0, np.arcsin(np.cos(c) * np.sin(lat0) + (x * np.sin(c) * np.cos(lat0) / r)))
    lon = lon0 + np.arctan2(y * np.sin(c), r * np.cos(lat0) * np.cos(c) - x * np.sin(lat0) * np.sin(c))
    return rad2deg(lat), rad2deg(lon)
