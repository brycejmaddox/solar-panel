import os
import sqlite3
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import from_bounds

# --- Data source -------------------------------------------------------------
# Annual NLCD, Collection 1.1, land cover for 2024 (newest year as of Dec 2026),
# from MRLC/USGS. 30 m pixels, CONUS, Albers Equal Area projection.
# The official download is one 1.4 GB zip for all of CONUS. GDAL's /vsizip/ and
# /vsicurl/ prefixes let rasterio read the .tif *inside* the zip over HTTP, so
# we pull only what we need instead of saving 1.4 GB. It's slow (~1-2 min,
# because the zip is compressed and must be streamed from the start), so we
# do it once and cache the clip in data/.
# Scaling to New England or the US: download and unzip the CONUS .tif once,
# then point NLCD_SOURCE at the local file. Everything else stays the same.
NLCD_SOURCE = (
    "/vsizip/vsicurl/https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/"
    "data-bundles/Annual_NLCD_LndCov_2024_CU_C1V1.zip/"
    "Annual_NLCD_LndCov_2024_CU_C1V1.tif"
)
CACHE_DIR = "data"
NLCD_NODATA = 250

# Assumption: each grid point from build_grid() is the CENTER of a
# 0.1 x 0.1 degree cell, so the cell spans +/- 0.05 degrees around it.
# (build_grid() steps 0.1 degrees, so these cells tile with no gaps/overlap.)
HALF_CELL = 0.05

# --- Class groups ------------------------------------------------------------
# NLCD codes -> groups that matter for siting ground-mount solar.
CLASS_GROUPS = {
    # 11 Open Water: can't build. Also catches ocean/lake points that the
    # elevation rules missed (0 m or slightly negative readings).
    "water": [11],
    # 21-24 Developed (open space, low/medium/high intensity): buildings,
    # roads, lawns. Mostly unavailable. 21 includes golf courses and parks,
    # which a few projects do use, but treat as not buildable for screening.
    "developed": [21, 22, 23, 24],
    # 31 Barren: rock, sand, quarries, gravel pits. Often cheap, already
    # disturbed land: good candidates (brownfield-style sites).
    "barren": [31],
    # 41-43 Forest (deciduous, evergreen, mixed): buildable only after
    # clearing, which costs money and permits (CT restricts clearing core
    # forest for solar). Kept separate from buildable.
    "forest": [41, 42, 43],
    # 52 Shrub/Scrub, 71 Grassland: open, low vegetation, easy to build on.
    "shrub_grass": [52, 71],
    # 81 Pasture/Hay, 82 Cultivated Crops: flat, cleared, the classic solar
    # site. Note: prime farmland can face extra permitting in CT.
    "agriculture": [81, 82],
    # 90 Woody Wetlands, 95 Emergent Herbaceous Wetlands: protected,
    # an exclusion in the scoring pipeline.
    "wetland": [90, 95],
}
# 12 (Perennial Ice/Snow) is valid NLCD but not grouped; it doesn't occur in
# New England. If it ever appears, the group fractions sum to slightly < 1.
VALID_CLASSES = sorted([c for codes in CLASS_GROUPS.values() for c in codes] + [12])

# Open land that suits ground-mount solar without clearing trees or
# draining wetlands.
BUILDABLE_GROUPS = ["shrub_grass", "agriculture", "barren"]


def cell_polygon(lat, long, points_per_edge=10):
    """The cell around a grid point as a GeoJSON polygon in lon/lat.
    Extra points along each edge, because a straight lat/lon line becomes
    a slight curve once projected to Albers."""
    s, n = lat - HALF_CELL, lat + HALF_CELL
    w, e = long - HALF_CELL, long + HALF_CELL
    steps = np.linspace(0, 1, points_per_edge, endpoint=False)
    ring = (
        [(w + (e - w) * t, s) for t in steps]      # south edge, west -> east
        + [(e, s + (n - s) * t) for t in steps]    # east edge, south -> north
        + [(e - (e - w) * t, n) for t in steps]    # north edge, east -> west
        + [(w, n - (n - s) * t) for t in steps]    # west edge, north -> south
    )
    ring.append(ring[0])
    return {"type": "Polygon", "coordinates": [ring]}


def get_nlcd_clip(grid):
    """Return the path of a local GeoTIFF covering every cell in the grid,
    cutting it out of NLCD_SOURCE the first time."""
    lats = [lat for lat, _ in grid]
    longs = [long for _, long in grid]
    # Grid extent plus half a cell, plus a small buffer so no cell is cut off.
    pad = HALF_CELL + 0.01
    west, south = min(longs) - pad, min(lats) - pad
    east, north = max(longs) + pad, max(lats) + pad

    # Reuse any cached clip that already covers this area (e.g. the full CT
    # clip also covers a 3-point test grid).
    os.makedirs(CACHE_DIR, exist_ok=True)
    for file in os.listdir(CACHE_DIR):
        if file.startswith("nlcd_2024_") and file.endswith(".tif"):
            path = os.path.join(CACHE_DIR, file)
            with rasterio.open(path) as cached:
                w, s, e, n = transform_bounds(cached.crs, "EPSG:4326", *cached.bounds)
            if w <= west and s <= south and e >= east and n >= north:
                return path

    name = f"nlcd_2024_{south:.2f}_{west:.2f}_{north:.2f}_{east:.2f}.tif"
    out_path = os.path.join(CACHE_DIR, name)
    print(f"Clipping NLCD to {name} (one-time, can take a few minutes)...")
    with rasterio.open(NLCD_SOURCE) as src:
        # Our bounds are lon/lat (EPSG:4326); the raster is in Albers meters.
        bounds = transform_bounds("EPSG:4326", src.crs, west, south, east, north)
        window = from_bounds(*bounds, transform=src.transform)
        window = window.round_offsets().round_lengths()
        data = src.read(1, window=window)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            height=data.shape[0],
            width=data.shape[1],
            transform=src.window_transform(window),
            compress="deflate",
            tiled=True,
            blockxsize=512,
            blockysize=512,
        )
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data, 1)
    return out_path


def land_cover_fractions(grid):
    """For each grid cell, the fraction of its area in each class group.
    Returns rows of (lat, long, coverage, *group fractions, buildable)."""
    clip_path = get_nlcd_clip(grid)
    with rasterio.open(clip_path) as src:
        landcover = src.read(1)
        crs, transform = src.crs, src.transform

    # Zonal statistics: "burn" each cell's polygon into a raster the same
    # shape as the land cover raster. zones[row, col] = which cell that pixel
    # belongs to (1..N), 0 = no cell. A pixel joins a cell if its center
    # falls inside the polygon, so neighboring cells never share a pixel.
    shapes = [
        (transform_geom("EPSG:4326", crs, cell_polygon(lat, long)), i + 1)
        for i, (lat, long) in enumerate(grid)
    ]
    zones = rasterize(shapes, out_shape=landcover.shape, transform=transform,
                      fill=0, dtype="int32")

    # Count pixels per (cell, class) in one pass: encode each pair as one
    # number (cell * 256 + class), then count how often each number occurs.
    combined = zones.astype(np.int64) * 256 + landcover
    counts = np.bincount(combined.ravel(), minlength=(len(grid) + 1) * 256)
    counts = counts.reshape(len(grid) + 1, 256)   # counts[cell, class]

    rows = []
    for i, (lat, long) in enumerate(grid):
        cell = counts[i + 1]
        total = cell.sum()
        valid = cell[VALID_CLASSES].sum()   # excludes no-data (250)
        if valid == 0:
            # No usable pixels: missing data is NULL, never 0.
            rows.append((lat, long, None) + (None,) * (len(CLASS_GROUPS) + 1))
            continue
        # Albers is an equal-area projection: every pixel covers the same
        # ground area (30 m x 30 m), so a share of pixels = a share of area.
        groups = {g: cell[codes].sum() / valid for g, codes in CLASS_GROUPS.items()}
        buildable = sum(groups[g] for g in BUILDABLE_GROUPS)
        rows.append((lat, long, valid / total,
                     *[float(groups[g]) for g in CLASS_GROUPS], float(buildable)))
    return rows


def send_land_cover_to_db(grid, db_path="main.db"):
    rows = land_cover_fractions(grid)
    # coverage = share of the cell with valid NLCD data (rest is no-data).
    columns = ["latitude", "longitude", "coverage",
               *CLASS_GROUPS.keys(), "buildable_fraction"]
    land_cover_df = pd.DataFrame(rows, columns=columns)

    conn = sqlite3.connect(db_path)
    land_cover_df.to_sql(name="land_cover", con=conn, if_exists="replace", index=False)
    print(pd.read_sql(
        "SELECT COUNT(*) AS points, SUM(water IS NULL) AS null_cells, "
        "ROUND(AVG(buildable_fraction), 3) AS avg_buildable FROM land_cover", conn))
    conn.close()


if __name__ == "__main__":
    test_grid = [
        (41.683333, -72.921444),   # Bristol area: inland, mixed
        (40.983333, -73.521444),   # southwest corner: Long Island Sound
        (41.883333, -73.321444),   # northwest hills, near Cornwall: forest
    ]
    # Write to a separate file so a test run never replaces real data in main.db
    send_land_cover_to_db(test_grid, db_path="test.db")
    conn = sqlite3.connect("test.db")
    print(pd.read_sql("SELECT * FROM land_cover", conn).round(3).to_string())
    conn.close()
