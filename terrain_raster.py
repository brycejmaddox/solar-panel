import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
import httpx
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds, transform_geom
from rasterio.windows import Window
from config import PROJECT_PROFILES
from land_cover import (BUILDABLE_GROUPS, CLASS_GROUPS, VALID_CLASSES,
                        cell_polygon, get_nlcd_clip)

# --- Data source -------------------------------------------------------------
# USGS 3DEP seamless DEM, 1/3 arc-second (about 10 m): bare-earth ground height
# in meters. One file per 1 x 1 degree tile, named after its NORTHWEST corner
# (n42w073 covers 41-42 N, 72-73 W). The files are cloud-optimized GeoTIFFs, so
# we read only the blocks we need over HTTP (~0.9 GB of ~2.9 GB for CT).
# We don't store the elevation, only the finished 30 m slope raster. Delete
# that file from data/ to rebuild it (e.g. after changing the method).
DEM_URL = ("https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/"
           "current/{tile}/USGS_13_{tile}.tif")
CACHE_DIR = "data"
DEM_PER_DEGREE = 10800   # 1/3 arc-second = 1/10800 degree
DEM_CRS = "EPSG:4269"    # NAD83 latitude/longitude

# --- Grids -------------------------------------------------------------------
ALBERS = "EPSG:5070"     # equal-area, meters; the projection NLCD uses
NLCD_PIXEL = 30          # meters
FINE_PIXEL = 10          # meters; slope is computed at this size
RATIO = NLCD_PIXEL // FINE_PIXEL   # 3 x 3 fine pixels fill one NLCD pixel
BLOCK = 512              # NLCD pixels per side handled at once (saves memory)
SLOPE_NODATA = -9999.0
# Blocks built at the same time. Almost all the time is spent waiting on the
# download, and USGS sends each connection only ~2 MB/s, so 8 help a lot.
WORKERS = 8
GDAL_SETTINGS = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                     GDAL_HTTP_MAX_RETRY=5, GDAL_HTTP_RETRY_DELAY=2,
                     GDAL_CACHEMAX=1024, CPL_VSIL_CURL_CACHE_SIZE=256 * 1024**2)

SLOPE_LIMITS = [5, 10, 15]   # percent
# buildable_gentle_fraction uses the utility profile's limit (10%). It is named
# explicitly so that switching PROJECT_SIZE doesn't silently change this table.
GENTLE_LIMIT = PROJECT_PROFILES["utility"]["max_slope_percent"]

WATER_CLASSES = CLASS_GROUPS["water"]
# NLCD 31, 52, 71, 81, 82: same definition as land_cover.buildable_fraction.
BUILDABLE_CLASSES = [c for g in BUILDABLE_GROUPS for c in CLASS_GROUPS[g]]


def percent_slope(elevation, pixel_size):
    """Percent slope of every interior pixel, from its 3 x 3 neighborhood
    (Horn's method, the same formula as GDAL and ArcGIS).

    elevation and pixel_size must both be in meters. The result is 2 rows and
    2 columns smaller, because edge pixels don't have all 8 neighbors. If any
    neighbor is missing (NaN), the slope is NaN.
    """
    z = elevation
    nw, n, ne = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    w, e = z[1:-1, :-2], z[1:-1, 2:]
    sw, s, se = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
    # Rise / run in each direction. The nearest neighbors count double, so the
    # weights sum to 4, over a run of 2 pixels: 4 * 2 = 8.
    east_west = ((ne + 2 * e + se) - (nw + 2 * w + sw)) / (8 * pixel_size)
    north_south = ((nw + 2 * n + ne) - (sw + 2 * s + se)) / (8 * pixel_size)
    return np.hypot(east_west, north_south) * 100


def average_blocks(values, ratio):
    """Average each ratio x ratio group of pixels into one bigger pixel.
    A group with any missing value stays missing."""
    rows, cols = values.shape
    groups = values.reshape(rows // ratio, ratio, cols // ratio, ratio)
    return groups.mean(axis=(1, 3))


def open_dem_tiles(west, south, east, north):
    """Open every DEM tile touching the lon/lat box. Returns
    (dataset, first_row, first_col) for each, on one shared pixel grid."""
    tiles = []
    for lat in range(int(np.floor(south)) + 1, int(np.ceil(north)) + 1):
        for long in range(int(np.floor(west)), int(np.ceil(east))):
            url = DEM_URL.format(tile=f"n{lat:02d}w{-long:03d}")
            status = httpx.head(url, timeout=60).status_code
            if status == 404:
                # USGS publishes no tile where there is only open ocean. Those
                # pixels stay missing. Any other error must stop the run.
                continue
            if status != 200:
                raise RuntimeError(f"{url} returned HTTP {status}")
            src = rasterio.open(f"/vsicurl/{url}")
            # All tiles sit on one 1/10800-degree grid, counted here from
            # 90 N, 180 W, so they can be joined without any resampling.
            row = (90 - src.transform.f) * DEM_PER_DEGREE
            col = (src.transform.c + 180) * DEM_PER_DEGREE
            if max(abs(row - round(row)), abs(col - round(col))) > 0.01:
                raise RuntimeError(f"{url} is not on the expected pixel grid")
            tiles.append((src, round(row), round(col)))
    return tiles


def read_dem(tiles, west, south, east, north):
    """Elevation for a lon/lat box, joined from the tiles, on the DEM's own
    grid. Missing pixels are NaN. Returns (array, transform)."""
    row0 = int(np.floor((90 - north) * DEM_PER_DEGREE))
    row1 = int(np.ceil((90 - south) * DEM_PER_DEGREE))
    col0 = int(np.floor((west + 180) * DEM_PER_DEGREE))
    col1 = int(np.ceil((east + 180) * DEM_PER_DEGREE))
    dem = np.full((row1 - row0, col1 - col0), np.nan, dtype="float32")
    for src, tile_row, tile_col in tiles:
        r0, r1 = max(row0, tile_row), min(row1, tile_row + src.height)
        c0, c1 = max(col0, tile_col), min(col1, tile_col + src.width)
        if r0 >= r1 or c0 >= c1:
            continue   # this tile doesn't touch the box
        window = Window(c0 - tile_col, r0 - tile_row, c1 - c0, r1 - r0)
        data = src.read(1, window=window, masked=True).filled(np.nan)
        target = dem[r0 - row0:r1 - row0, c0 - col0:c1 - col0]
        # Neighboring tiles overlap by a few pixels; only fill the gaps.
        np.copyto(target, data, where=np.isnan(target))
    transform = Affine(1 / DEM_PER_DEGREE, 0, col0 / DEM_PER_DEGREE - 180,
                       0, -1 / DEM_PER_DEGREE, 90 - row0 / DEM_PER_DEGREE)
    return dem, transform


def fine_elevation(tiles, left, top, rows, cols):
    """Elevation on a 10 m Albers grid whose top-left corner is (left, top)."""
    transform = Affine(FINE_PIXEL, 0, left, 0, -FINE_PIXEL, top)
    # 100 m margin, so the resampling has real neighbors at the block's edge.
    bounds = transform_bounds(ALBERS, DEM_CRS,
                              left - 100, top - rows * FINE_PIXEL - 100,
                              left + cols * FINE_PIXEL + 100, top + 100)
    dem, dem_transform = read_dem(tiles, *bounds)
    fine = np.full((rows, cols), np.nan, dtype="float32")
    # Cubic, not nearest: elevation is a smooth surface. Nearest would copy
    # values into stair steps, and slope would then measure the fake steps.
    reproject(dem, fine, src_transform=dem_transform, src_crs=DEM_CRS,
              src_nodata=np.nan, dst_transform=transform, dst_crs=ALBERS,
              dst_nodata=np.nan, resampling=Resampling.cubic)
    return fine


def get_slope_raster(nlcd_path):
    """Return the path of a 30 m percent-slope GeoTIFF whose pixels line up
    exactly with the NLCD clip, building it the first time.

    Order matters: slope is computed at 10 m, THEN the nine slopes inside each
    NLCD pixel are averaged. Averaging elevation first would smooth away small
    steep features (banks, ledges) and make land look gentler than it is.
    """
    out_path = os.path.join(
        CACHE_DIR, os.path.basename(nlcd_path).replace("nlcd_2024", "slope_30m"))
    with rasterio.open(nlcd_path) as nlcd:
        height, width, transform = nlcd.height, nlcd.width, nlcd.transform
    if os.path.exists(out_path):
        with rasterio.open(out_path) as cached:
            if cached.shape == (height, width) and cached.transform == transform:
                return out_path

    print("Building slope raster (one-time, streams ~1 GB of elevation)...")
    profile = dict(driver="GTiff", dtype="float32", count=1, height=height,
                   width=width, crs=ALBERS, transform=transform,
                   nodata=SLOPE_NODATA, compress="deflate", predictor=3,
                   tiled=True, blockxsize=BLOCK, blockysize=BLOCK)
    left, top = transform.c, transform.f
    lonlat = transform_bounds(ALBERS, DEM_CRS, left - 200,
                              top - height * NLCD_PIXEL - 200,
                              left + width * NLCD_PIXEL + 200, top + 200)
    blocks = [(row, col, min(BLOCK, height - row), min(BLOCK, width - col))
              for row in range(0, height, BLOCK)
              for col in range(0, width, BLOCK)]
    # An open raster can't be shared between threads, so each thread opens
    # its own copies of the tiles, once.
    local = threading.local()

    def slope_block(block):
        row, col, rows, cols = block
        with rasterio.Env(**GDAL_SETTINGS):
            if not hasattr(local, "tiles"):
                local.tiles = open_dem_tiles(*lonlat)
            # One extra 10 m pixel on every side: percent_slope() needs
            # neighbors, so blocks join up without seams.
            elevation = fine_elevation(
                local.tiles,
                left + col * NLCD_PIXEL - FINE_PIXEL,
                top - row * NLCD_PIXEL + FINE_PIXEL,
                rows * RATIO + 2, cols * RATIO + 2)
        slope = average_blocks(percent_slope(elevation, FINE_PIXEL), RATIO)
        return np.where(np.isnan(slope), SLOPE_NODATA, slope).astype("float32")

    # Write to a temporary name, so an interrupted run can't leave a
    # half-finished file that later looks like a valid cache.
    partial = out_path + ".partial"
    with (rasterio.open(partial, "w", **profile) as dst,
          ThreadPoolExecutor(WORKERS) as pool):
        # map() hands results back in order, and only this thread writes.
        for i, (block, slope) in enumerate(zip(blocks, pool.map(slope_block, blocks)), 1):
            row, col, rows, cols = block
            dst.write(slope, 1, window=Window(col, row, cols, rows))
            if i % 13 == 0 or i == len(blocks):
                print(f"  {i}/{len(blocks)} blocks done")
    os.replace(partial, out_path)
    return out_path


COLUMNS = ["latitude", "longitude", "coverage", "mean_slope", "median_slope",
           *[f"slope_le_{limit}_fraction" for limit in SLOPE_LIMITS],
           "buildable_gentle_fraction"]


def terrain_stats(grid):
    """One row per grid cell, in the order of COLUMNS."""
    nlcd_path = get_nlcd_clip(grid)
    with rasterio.open(nlcd_path) as src:
        landcover = src.read(1)
        crs, transform = src.crs, src.transform
    with rasterio.open(get_slope_raster(nlcd_path)) as src:
        slope = src.read(1, masked=True).filled(np.nan)

    # Same zones as land_cover.py: each pixel holds the number of its cell.
    shapes = [
        (transform_geom("EPSG:4326", crs, cell_polygon(lat, long)), i + 1)
        for i, (lat, long) in enumerate(grid)
    ]
    zones = rasterize(shapes, out_shape=landcover.shape, transform=transform,
                      fill=0, dtype="int32")

    water = np.isin(landcover, WATER_CLASSES)
    # Land = valid NLCD class, not water, slope known. Water is left out
    # because its surface is flat and would pass as perfect building land.
    land = np.isin(landcover, VALID_CLASSES) & ~water & ~np.isnan(slope)
    known = land | water
    gentle = land & np.isin(landcover, BUILDABLE_CLASSES) & (slope <= GENTLE_LIMIT)

    n = len(grid) + 1
    total = np.bincount(zones.ravel(), minlength=n)
    known_count = np.bincount(zones[known], minlength=n)
    gentle_count = np.bincount(zones[gentle], minlength=n)

    # Sort land pixels by cell, then cut the list into one piece per cell.
    land_zones, land_slopes = zones[land], slope[land]
    order = np.argsort(land_zones, kind="stable")
    ends = np.cumsum(np.bincount(land_zones, minlength=n))
    slopes_by_cell = np.split(land_slopes[order], ends[:-1])

    rows = []
    for i, (lat, long) in enumerate(grid, start=1):
        if known_count[i] == 0:
            # Nothing known about this cell: NULL, never 0.
            rows.append((lat, long) + (None,) * (len(COLUMNS) - 2))
            continue
        s = slopes_by_cell[i]
        if len(s) == 0:   # all water: there is no land to describe
            land_stats = (None,) * (2 + len(SLOPE_LIMITS))
        else:
            # Denominator: LAND pixels with a known slope (no water).
            land_stats = (float(s.mean(dtype="float64")), float(np.median(s)),
                          *[float((s <= limit).mean()) for limit in SLOPE_LIMITS])
        rows.append((
            lat, long,
            # Denominator: ALL pixels in the cell. Numerator: known pixels
            # (water, or land with a known slope).
            float(known_count[i] / total[i]),
            *land_stats,
            # Denominator: all KNOWN pixels, INCLUDING water, so it is a share
            # of the whole cell, like land_cover.buildable_fraction.
            float(gentle_count[i] / known_count[i]),
        ))
    return rows


def send_terrain_raster_to_db(grid, db_path="main.db"):
    terrain_df = pd.DataFrame(terrain_stats(grid), columns=COLUMNS)

    # Wait up to 60 s if another program is writing to the database.
    conn = sqlite3.connect(db_path, timeout=60)
    terrain_df.to_sql(name="terrain_raster", con=conn, if_exists="replace", index=False)
    print(pd.read_sql(
        "SELECT COUNT(*) AS points, SUM(mean_slope IS NULL) AS null_slope, "
        "ROUND(AVG(mean_slope), 2) AS avg_slope, "
        "SUM(buildable_gentle_fraction >= 0.05) AS cells_5pct_gentle "
        "FROM terrain_raster", conn))
    conn.close()


if __name__ == "__main__":
    # A tilted plane rising 6 m east and 8 m north per 100 m has a slope of
    # exactly 10%, because sqrt(6^2 + 8^2) = 10.
    y, x = np.mgrid[0:30, 0:30] * 10.0
    plane = 0.06 * x - 0.08 * y
    assert np.allclose(percent_slope(plane, 10), 10)
    assert np.allclose(average_blocks(percent_slope(plane, 10)[:27, :27], 3), 10)
    print("Slope check passed: 10% plane -> 10%")

    test_grid = [
        (41.683333, -72.921444),   # Bristol area: inland, mixed
        (40.983333, -73.521444),   # southwest corner: Long Island Sound
        (41.883333, -73.321444),   # northwest hills, near Cornwall: forest
    ]
    # Write to a separate file so a test run never replaces real data in main.db
    send_terrain_raster_to_db(test_grid, db_path="test.db")
    conn = sqlite3.connect("test.db")
    print(pd.read_sql("SELECT * FROM terrain_raster", conn).round(3).to_string())
    conn.close()
