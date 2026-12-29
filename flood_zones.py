import os
import sqlite3
import time
import zipfile
import httpx
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.warp import transform, transform_bounds, transform_geom
from land_cover import (BUILDABLE_GROUPS, CACHE_DIR, CLASS_GROUPS, VALID_CLASSES,
                        cell_polygon, get_nlcd_clip)

# --- Data source -------------------------------------------------------------
# FEMA National Flood Hazard Layer (NFHL): the current official flood maps.
# One zipped geodatabase per state (CT 178 MB, MA 283 MB, RI 53 MB, NY 1.2 GB).
# NY, MA and RI are needed because our cells cross the state lines.
# The date in each name is when FEMA built that extract. Newer ones are listed
# at https://msc.fema.gov/portal/advanceSearch (search a county, "NFHL Data-
# State"). To update: change the names here and the raster is rebuilt.
NFHL_URL = "https://hazards.fema.gov/nfhlv2/output/State/"
NFHL_FILES = [
    "NFHL_09_20261112",   # Connecticut
    "NFHL_25_20261023",   # Massachusetts
    "NFHL_36_20261112",   # New York
    "NFHL_44_20260622",   # Rhode Island
]
NFHL_LAYER = "S_FLD_HAZ_AR"   # the flood hazard zone polygons

# --- Flood groups ------------------------------------------------------------
# Pixel codes in the cached flood raster. When polygons overlap (e.g. along a
# county line) the pixel keeps the HIGHEST code, i.e. the worst hazard, so each
# pixel is counted exactly once.
UNMAPPED = 0      # no FEMA polygon, or zone D ("undetermined"): risk UNKNOWN
OPEN_WATER = 1    # FEMA's own "open water" label: mapped, but no hazard rating
MINIMAL = 2       # zone X unshaded: outside the 0.2% flood area
MODERATE = 3      # zone X shaded: 0.2% annual chance, plus small 1% areas (under
                  # 1 ft deep or under 1 sq mile drainage) and land behind levees
ONE_PCT = 4       # zones A, AE, AH, AO...: 1% annual chance, not floodway
COASTAL_V = 5     # zones V, VE: 1% annual chance plus damaging waves
FLOODWAY = 6      # river channel + land that must stay clear to pass the flood

# Table column -> pixel code.
FLOOD_GROUPS = {
    "floodway_fraction": FLOODWAY,
    "coastal_v_fraction": COASTAL_V,
    "other_1pct_fraction": ONE_PCT,
    "moderate_02pct_fraction": MODERATE,
    "minimal_fraction": MINIMAL,
    "open_water_fraction": OPEN_WATER,
}
OUTSIDE_1PCT = [MINIMAL, MODERATE]
BUILDABLE_CLASSES = [c for g in BUILDABLE_GROUPS for c in CLASS_GROUPS[g]]


def classify(zone, subtype):
    """FEMA zone + subtype -> pixel code. Raises on anything unrecognized, so
    a new label can't silently be counted as safe."""
    zone, subtype = (zone or "").strip().upper(), (subtype or "").strip().upper()
    if zone in ("D", "AREA NOT INCLUDED"):
        return UNMAPPED
    if zone == "OPEN WATER":
        return OPEN_WATER
    if "FLOODWAY" in subtype:
        return FLOODWAY
    if zone.startswith("V"):
        return COASTAL_V
    if zone.startswith("A"):
        return ONE_PCT
    if zone == "X" and subtype == "AREA OF MINIMAL FLOOD HAZARD":
        return MINIMAL
    if zone == "X" and subtype.startswith(("0.2 PCT", "1 PCT", "AREA WITH REDUCED")):
        return MODERATE
    raise ValueError(f"Unrecognized flood zone: {zone!r} / {subtype!r}")


def download_nfhl(name, attempts=100):
    """Download one state's zip into the cache and return its path. FEMA's
    server often drops connections, so each retry resumes where the last one
    stopped (HTTP Range header) instead of starting over."""
    path = os.path.join(CACHE_DIR, name + ".zip")
    if os.path.exists(path):
        return path
    os.makedirs(CACHE_DIR, exist_ok=True)
    part = path + ".part"
    print(f"Downloading {name}.zip (one-time)...")
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        for _ in range(attempts):
            have = os.path.getsize(part) if os.path.exists(part) else 0
            try:
                with client.stream("GET", f"{NFHL_URL}{name}.zip",
                                   headers={"Range": f"bytes={have}-"}) as response:
                    # 416 = nothing left to send: we already have every byte.
                    if response.status_code != 416:
                        response.raise_for_status()
                        # 206 = the server resumed. 200 = it sent the whole file.
                        mode = "ab" if response.status_code == 206 else "wb"
                        with open(part, mode) as file:
                            for chunk in response.iter_bytes():
                                file.write(chunk)
                break
            except httpx.HTTPStatusError as error:
                if error.response.status_code < 500:
                    raise   # e.g. 404: FEMA replaced this extract, update the name
                time.sleep(2)
            except httpx.TransportError:
                time.sleep(2)
        else:
            raise RuntimeError(f"Could not finish downloading {name}")
    if not zipfile.is_zipfile(part):
        raise RuntimeError(f"{part} is not a complete zip; delete it and retry")
    os.replace(part, path)
    return path


def read_flood_polygons(zip_path, crs, bounds):
    """Flood polygons touching `bounds` (given in `crs`), converted to `crs`.
    Returns a list of (geometry, pixel code)."""
    source = f"/vsizip/{zip_path}/{os.path.basename(zip_path)[:-4]}.gdb"
    nfhl_crs = pyogrio.read_info(source, layer=NFHL_LAYER)["crs"]   # NAD83 lon/lat
    meta, _, wkb, fields = pyogrio.raw.read(
        source, layer=NFHL_LAYER, columns=["FLD_ZONE", "ZONE_SUBTY"], force_2d=True,
        bbox=transform_bounds(crs, nfhl_crs, *bounds))
    values = dict(zip(meta["fields"], fields))
    codes = [classify(z, s) for z, s in zip(values["FLD_ZONE"], values["ZONE_SUBTY"])]

    def project(points):
        x, y = transform(nfhl_crs, crs, points[:, 0], points[:, 1])
        return np.column_stack([x, y])

    shapes = shapely.transform(shapely.from_wkb(wkb), project)
    return list(zip(shapes, codes))


def get_flood_raster(grid):
    """Path of the cached flood raster: pixel codes above, on exactly the same
    30 m EPSG:5070-style Albers grid as the NLCD clip, so pixel [r, c] is the
    same ground in both. Kept for the later contiguity step."""
    clip_path = get_nlcd_clip(grid)
    version = max(name[-8:] for name in NFHL_FILES)
    out_path = os.path.join(
        CACHE_DIR, os.path.basename(clip_path).replace("nlcd_2024", f"nfhl_{version}"))
    if os.path.exists(out_path):
        return out_path

    with rasterio.open(clip_path) as src:
        profile, crs, bounds = src.profile.copy(), src.crs, src.bounds
    shapes = []
    for name in NFHL_FILES:
        polygons = read_flood_polygons(download_nfhl(name), crs, bounds)
        print(f"{name}: {len(polygons)} flood polygons in the area")
        shapes += polygons
    # Later shapes overwrite earlier ones, so sort lowest hazard first.
    shapes.sort(key=lambda item: item[1])
    flood = rasterize(shapes, out_shape=(profile["height"], profile["width"]),
                      transform=profile["transform"], fill=UNMAPPED, dtype="uint8")
    profile.update(dtype="uint8", nodata=UNMAPPED)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(flood, 1)
    return out_path


def flood_zone_fractions(grid):
    """One row per grid cell; see send_flood_zones_to_db for the columns."""
    with rasterio.open(get_nlcd_clip(grid)) as src:
        landcover, crs, affine = src.read(1), src.crs, src.transform
    with rasterio.open(get_flood_raster(grid)) as src:
        flood = src.read(1)
        if flood.shape != landcover.shape or src.transform != affine:
            raise ValueError("Flood raster doesn't line up with the NLCD clip")

    # Same zonal method as land_cover.py: label each pixel with its cell number.
    cells = [(transform_geom("EPSG:4326", crs, cell_polygon(lat, long)), i + 1)
             for i, (lat, long) in enumerate(grid)]
    zones = rasterize(cells, out_shape=flood.shape, transform=affine,
                      fill=0, dtype="int32")

    def count_by_code(mask):
        """counts[cell, flood code] over the pixels where mask is True."""
        pairs = zones[mask].astype(np.int64) * 8 + flood[mask]
        return np.bincount(pairs, minlength=(len(grid) + 1) * 8).reshape(-1, 8)

    all_pixels = count_by_code(np.ones(flood.shape, dtype=bool))
    valid_land_cover = count_by_code(np.isin(landcover, VALID_CLASSES)).sum(axis=1)
    buildable = count_by_code(np.isin(landcover, BUILDABLE_CLASSES))

    rows = []
    for i, (lat, long) in enumerate(grid):
        cell, open_land, valid = all_pixels[i + 1], buildable[i + 1], valid_land_cover[i + 1]
        total = cell.sum()
        mapped = total - cell[UNMAPPED]
        # Nothing mapped: the flood risk is unknown, so NULL, never 0.
        groups = [float(cell[code] / mapped) if mapped else None
                  for code in FLOOD_GROUPS.values()]
        outside = (float(open_land[OUTSIDE_1PCT].sum() / valid)
                   if mapped and valid else None)
        unknown = float(open_land[UNMAPPED] / valid) if valid else None
        rows.append((lat, long, float(mapped / total), *groups, outside, unknown))
    return rows


def send_flood_zones_to_db(grid, db_path="main.db"):
    # Column denominators:
    #   mapped_coverage: mapped pixels / ALL pixels in the cell. 0 = no FEMA map.
    #   *_fraction flood groups: / MAPPED pixels only. They sum to 1, and are
    #     NULL when nothing is mapped. With low coverage they describe only the
    #     mapped part, so always read them together with mapped_coverage.
    #   buildable_*: / valid NLCD pixels in the cell, the same denominator as
    #     land_cover.buildable_fraction, so the two can be compared directly.
    # Buildable land with no flood map is NOT counted as outside the flood area.
    # It goes in buildable_unmapped_fraction ("unknown") instead. So
    # buildable_outside_flood_fraction is a confirmed minimum, and adding
    # buildable_unmapped_fraction gives the maximum.
    columns = ["latitude", "longitude", "mapped_coverage", *FLOOD_GROUPS,
               "buildable_outside_flood_fraction", "buildable_unmapped_fraction"]
    flood_df = pd.DataFrame(flood_zone_fractions(grid), columns=columns)

    # Wait up to 60 s if another program is writing to the database.
    conn = sqlite3.connect(db_path, timeout=60)
    flood_df.to_sql(name="flood_zones", con=conn, if_exists="replace", index=False)
    print(pd.read_sql(
        "SELECT COUNT(*) AS cells, SUM(mapped_coverage = 0) AS unmapped_cells, "
        "ROUND(AVG(mapped_coverage), 3) AS avg_mapped, "
        "SUM(buildable_outside_flood_fraction >= 0.05) AS cells_5pct_buildable "
        "FROM flood_zones", conn))
    conn.close()


if __name__ == "__main__":
    test_grid = [
        (41.683333, -72.621444),   # Connecticut River, south of Hartford
        (41.283333, -72.921444),   # New Haven harbor: coastal
        (41.783333, -73.321444),   # Litchfield County: may lack digital maps
    ]
    # Write to a separate file so a test run never replaces real data in main.db
    send_flood_zones_to_db(test_grid, db_path="test.db")
    conn = sqlite3.connect("test.db")
    print(pd.read_sql("SELECT * FROM flood_zones", conn).round(3).T.to_string())
    conn.close()
