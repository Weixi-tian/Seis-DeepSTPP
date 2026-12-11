import csv
import io
import os
import sys
import time
import requests
import numpy as np
import pandas as pd 
import urllib.request
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from urllib.parse import urlencode
from shapely.geometry import box, Polygon, MultiPolygon
from shapely.ops import unary_union

from catalog_utils import (
    combine_csv_files,
    fmd,
    maxc,
    deg2rad,
    rad2deg,
    azimuthal_equidistant_projection,
    new_azimuthal_equidistant_projection,
    azimuthal_equidistant_inverse,
)


# # for GNS catalog 
def build_url(cql_filter: str) -> str:

    BASE_URL = "https://wfs.geonet.org.nz/geonet/ows"
    TYPE_NAME = "geonet:quake_search_v1"

    params = {
        "service": "WFS",
        "version": "1.0.0",
        "request": "GetFeature",
        "typeName": TYPE_NAME,
        "outputFormat": "csv",
        "cql_filter": cql_filter,
    }
    return f"{BASE_URL}?{urlencode(params)}"


def fetch_csv_text(url: str, timeout: int = 120, retries: int = 5, retry_sleep: float = 2.0) -> str:
    last_err = None
    for i in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception as e:
            last_err = e
            time.sleep(retry_sleep)
    raise RuntimeError(f"Failed to fetch after {retries} retries: {last_err}")


def parse_csv_rows(csv_text: str):
    """
    返回 (header, rows)：
    - header: list[str]
    - rows: list[list[str]]
    """
    f = io.StringIO(csv_text)
    reader = csv.reader(f)
    header = next(reader, None)
    rows = list(reader)
    return header, rows


def download_GNS(start: int, end: int, out_dir: str):
    """
    Download GeoNet (GNS) earthquake catalogue via WFS
    for years [start, end] (inclusive) and save to CSV.
    """

    out_csv = os.path.join(out_dir, "GNS.csv")
    os.makedirs(out_dir, exist_ok=True)

    all_rows = []

    print("START downloading WFS data...")

    for year in range(start, end + 1):
        start_date = f"{year}-01-01"
        end_date = f"{year + 1}-01-01"

        cql = f"origintime>='{start_date}' AND origintime<'{end_date}'"
        url = build_url(cql)

        print(f"Requesting URL: {url}")

        csv_text = fetch_csv_text(url)
        header, rows = parse_csv_rows(csv_text)

        if rows:
            all_rows.extend(rows)

    # sort by modificationtime (4th column, 0-based index = 3)
    all_rows.sort(key=lambda r: r[3])

    with open(out_csv, "w", newline="", encoding="utf-8") as wf:
        writer = csv.writer(wf)
        writer.writerow(header)
        writer.writerows(all_rows)

    print(f"DONE data saved to {out_csv}")


def extract_polygons(geom):
    """ extract all Polygons from geom, return list"""
    gtype = geom.geom_type
    if gtype == "Polygon":
        return [geom]
    elif gtype == "MultiPolygon":
        return list(geom.geoms)
    
def round_geometry_coords(geom, ndigits=2):
    """round the coordinates"""
    if geom.geom_type == "Polygon":
        ext = [(round(x, ndigits), round(y, ndigits)) for x, y in geom.exterior.coords]
        poly = Polygon(ext)
        return poly

def build_region_from_nodes(dat_path, dx=0.1, dy=0.1):
    """
    dat_path: points with lon and lat; each points represent the epicenter of a grid dx*dy
    return: region_geom and polys(list[Polygon])
    """
    data = np.loadtxt(dat_path)
    lon,lat = data[:, 0], data[:, 1]

    hx, hy = dx / 2.0, dy / 2.0
    cells = [box(x - hx, y - hy, x + hx, y + hy) for x, y in zip(lon, lat)]

    # combine all cells to a region geom
    region_geom = unary_union(cells)
    
    # geometry fix 
    eps = 0.0001
    merged_geom = region_geom.buffer(eps).buffer(-eps)

    # round the data 
    merged_geom = round_geometry_coords(merged_geom, ndigits=2)

    # extract Polygon
    polys = extract_polygons(merged_geom)

    return merged_geom, polys


def drop_duplicates(xy, close_ring=True):
    """
    remove all duplication points and save the first point.
    close_ring=True: copy the first point to the last point.
    """
    xy = np.asarray(xy, float)

    # 1) remove shapely ring (last point)
    if np.allclose(xy[0], xy[-1]):
        xy = xy[:-1]

    # 2) remove all duplication points
    seen = set()
    keep_pts = []
    for x, y in xy:
        key = (x, y)  
        if key in seen:
            continue
        seen.add(key)
        keep_pts.append([x, y])

    keep_pts = np.asarray(keep_pts, float)

    # close ring again
    if close_ring and len(keep_pts) > 0:
        keep_pts = np.vstack([keep_pts, keep_pts[0]])

    return keep_pts


# # For ComCat
def download_USGS_data(start_time, end_time, max_lat, min_lat, max_lon, min_lon, minimum_magnitude):
	url = (
		"https://earthquake.usgs.gov/fdsnws/event/1/query.csv?"
		f"starttime={start_time.strftime('%Y-%m-%dT%H:%M:%S')}&endtime={end_time.strftime('%Y-%m-%dT%H:%M:%S')}"
		f"&maxlatitude={max_lat}&minlatitude={min_lat}&maxlongitude={max_lon}"
		f"&minlongitude={min_lon}&minmagnitude={minimum_magnitude}&eventtype=earthquake&orderby=time-asc"
	)

	filename = f"data/raw/{start_time.strftime('%Y%m%d')}_{end_time.strftime('%Y%m%d')}.csv"
	os.makedirs("data/raw", exist_ok=True)
	urllib.request.urlretrieve(url, filename)
	return filename

def download_USGS_in_windows(start_year, start_month, end_year, end_month, window_size_months, max_lat, min_lat, max_lon, min_lon, minimum_magnitude):
	filenames = []
	current_start = datetime(start_year, start_month, 1)
	end_time = datetime(end_year, end_month, 1) + relativedelta(months=1) - timedelta(seconds=1)
	
	while current_start <= end_time:
		current_end = current_start + relativedelta(months=window_size_months) - timedelta(seconds=1)
		if current_end > end_time:
			current_end = end_time
		filenames.append(download_USGS_data(current_start, current_end, max_lat, min_lat, max_lon, min_lon, minimum_magnitude))
		current_start = current_end + timedelta(seconds=1)
	return filenames


