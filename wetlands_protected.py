import os
import sqlite3
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_bounds, transform_geom
from land_cover import (BUILDABLE_GROUPS, CACHE_DIR, CLASS_GROUPS, VALID_CLASSES,
                        cell_polygon, get_nlcd_clip)

# --- Wetlands source ---------------------------------------------------------
# USFWS National Wetlands Inventory (NWI), October 2026 state downloads.
# Newest release (NWI updates every May and October). Cells on the CT border
# reach into NY, MA and RI, so all four states are needed. State files overlap
# a little along borders; that's harmless, because burning the same wetland
# twice still marks each pixel only once.
# Scaling to New England: add state codes here (and delete the cached clip).
NWI_STATES = ["CT", "NY", "MA", "RI"]
NWI_URL = ("https://documentst.ecosphere.fws.gov/wetlands/data/State-Downloads/"
           "{state}_geodatabase_wetlands.zip")

# NWI's WETLAND_TYPE values, split in two. Open water is reported separately so
# nwi_wetland_fraction doesn't double-count what land_cover.water covers.
# Both groups are still EXCLUDED from buildable land: you can't build on a
# stream or pond either, and NLCD's 30 m pixels miss many of the small ones.
NWI_WETLAND_TYPES = [
    "Freshwater Emergent Wetland",         # marsh, wet meadow
    "Freshwater Forested/Shrub Wetland",   # swamp
    "Estuarine and Marine Wetland",        # salt marsh, tidal flat, beach
    "Other",                               # here: only farmed wetland (code Pf)
]
NWI_WATER_TYPES = ["Estuarine and Marine Deepwater", "Lake",
                   "Freshwater Pond", "Riverine"]

# Codes in the cached NWI raster.
NWI_NONE, NWI_WETLAND, NWI_WATER, NWI_UNMAPPED = 0, 1, 2, 255

# --- Protected land source ---------------------------------------------------
# USGS PAD-US 4.1 (published March 2025, newest as of Dec 2026), read from
# USGS's own map service, because the PAD-US state zips can't be downloaded by
# a script (the link opens a web page). This layer is already "flattened":
# where areas overlap, only the most protected (lowest GAP) status is kept. It
# also leaves out offshore planning areas, which aren't land protection.
PADUS_URL = ("https://services.arcgis.com/v01gqwM5QqNysAAi/arcgis/rest/services/"
             "PADUS_Protection_Status_by_GAP_Status_Code/FeatureServer/0/query")
PADUS_PAGE = 500   # features per request (the server's limit is 2000)

# GAP status: 1-2 = managed for biodiversity, 3 = protected but multiple uses
# allowed (logging, recreation), 4 = no known biodiversity mandate.
# Of these, only 1-2 are a hard exclusion. GAP 3 is a separate flag for scoring.
# To exclude GAP 3 as well, use (1, 2, 3).
EXCLUDED_GAP = (1, 2)

# Farmland easements are excluded too, whatever their GAP status (mostly 4).
# The owner has usually given up the right to develop the land for good. GAP
# misses this because it rates protection of nature, not limits on building.
# Limitation: many easements are labeled only "Unknown Easement" in PAD-US.
# Some of those are farms too, and they are NOT caught here.
FARM_EASEMENT = "Agricultural Easement"   # value in PAD-US's DesTp_Desc

BUILDABLE_CLASSES = [c for g in BUILDABLE_GROUPS for c in CLASS_GROUPS[g]]

COLUMNS = ["latitude", "longitude", "nwi_coverage",
           "nwi_wetland_fraction", "nwi_open_water_fraction",
           "protected_gap12_fraction", "protected_gap3_fraction",
           "protected_any_fraction", "farm_easement_fraction",
           "buildable_after_exclusions_fraction"]


def cache_path(prefix, clip_path, extension):
    """Cache file covering the same area as the NLCD clip:
    nlcd_2024_<area>.tif -> <prefix>_<area><extension>"""
    area = os.path.basename(clip_path).removeprefix("nlcd_2024_").removesuffix(".tif")
    return os.path.join(CACHE_DIR, f"{prefix}_{area}{extension}")


def burn(shapes, raster):
    """True for every pixel whose center falls inside any of the shapes."""
    geometries = [g for g in shapes.geometry if g is not None and not g.is_empty]
    if not geometries:   # rasterize() refuses an empty list
        return np.zeros(raster.shape, dtype=bool)
    return rasterize(geometries, out_shape=raster.shape, transform=raster.transform,
                     fill=0, default_value=1, dtype="uint8").astype(bool)


def burn_nwi_state(state, raster):
    """Download one state's NWI and burn it onto the raster's pixels. Returns
    yes/no grids (wetland, water, mapped). The big download goes to a temp
    folder that is deleted after."""
    # ignore_cleanup_errors: Windows can briefly lock files that were just read.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        zip_path = os.path.join(folder, f"{state}.zip")
        with httpx.stream("GET", NWI_URL.format(state=state), timeout=120) as r:
            r.raise_for_status()
            print(f"  NWI {state}: file dated {r.headers.get('last-modified')}")
            with open(zip_path, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(folder)
        gdb = os.path.join(folder, f"{state}_geodatabase_wetlands.gdb")

        # Layer names vary in case (CT_Wetlands, NY_wetlands).
        layers = {name.lower(): name for name, _ in pyogrio.list_layers(gdb)}
        wetlands = layers[f"{state}_wetlands".lower()]
        # Outlines of every mapping project = where NWI has actually looked.
        mapped = layers[f"{state}_wetlands_project_metadata".lower()]
        # bbox must be in the file's own CRS.
        bbox = transform_bounds(raster.crs, pyogrio.read_info(gdb, layer=wetlands)["crs"],
                                *raster.bounds)
        shapes = gpd.read_file(gdb, layer=wetlands, bbox=bbox, force_2d=True,
                               columns=["WETLAND_TYPE"]).to_crs(raster.crs)
        outlines = gpd.read_file(gdb, layer=mapped, bbox=bbox, force_2d=True,
                                 columns=["IMAGE_YR"]).to_crs(raster.crs)
    is_wetland = shapes["WETLAND_TYPE"].isin(NWI_WETLAND_TYPES)
    # Water = everything else, so an unexpected new type is still excluded.
    return (burn(shapes[is_wetland], raster), burn(shapes[~is_wetland], raster),
            burn(outlines, raster))


def get_nwi_codes(clip_path, raster):
    """A raster lined up with the NLCD clip, holding one NWI code per pixel.
    Caching this instead of the wetland shapes means 2 MB instead of 580 MB."""
    path = cache_path("nwi", clip_path, ".tif")
    if not os.path.exists(path):
        print("Downloading NWI (one-time, ~900 MB, a few minutes)...")
        with ThreadPoolExecutor() as pool:   # all states at the same time
            states = list(pool.map(lambda s: burn_nwi_state(s, raster), NWI_STATES))
        wetland, water, mapped = (np.logical_or.reduce(masks) for masks in zip(*states))
        codes = np.full(raster.shape, NWI_UNMAPPED, dtype="uint8")
        codes[mapped] = NWI_NONE
        codes[water] = NWI_WATER
        codes[wetland] = NWI_WETLAND   # last, so wetland wins where both apply
        profile = raster.profile.copy()
        profile.update(dtype="uint8", nodata=NWI_UNMAPPED)
        # Write under a temporary name, then rename, so an interrupted run
        # can't leave a half-written file that looks like a good cache.
        partial = path.replace(".tif", ".partial.tif")
        with rasterio.open(partial, "w", **profile) as dst:
            dst.write(codes, 1)
        os.replace(partial, path)
    with rasterio.open(path) as src:
        return src.read(1)


def query_padus(client, **params):
    r = client.post(PADUS_URL, data=params)
    r.raise_for_status()
    result = r.json()
    if "error" in result:   # this server reports errors with status 200
        raise RuntimeError(f"PAD-US query failed: {result['error']}")
    return result


def get_padus(clip_path, crs, bounds):
    """PAD-US protected areas, in the raster's CRS."""
    path = cache_path("padus", clip_path, ".gpkg")
    if not os.path.exists(path):
        print("Downloading PAD-US (one-time, under a minute)...")
        west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds)
        with httpx.Client(timeout=120) as client:
            # Ask for the IDs first, then fetch in batches, so we can prove
            # nothing was dropped: a missing park would look like open land.
            ids = query_padus(
                client, f="json", where="1=1", returnIdsOnly="true",
                geometry=f"{west},{south},{east},{north}",
                geometryType="esriGeometryEnvelope", inSR=4326,
                spatialRel="esriSpatialRelIntersects")["objectIds"]
            features = []
            for i in range(0, len(ids), PADUS_PAGE):
                batch = ",".join(map(str, ids[i:i + PADUS_PAGE]))
                features += query_padus(
                    client, f="geojson", objectIds=batch, outSR=4326,
                    outFields="GAP_Sts,Category,Unit_Nm,DesTp_Desc")["features"]
        if len(features) != len(ids):
            raise RuntimeError(f"PAD-US: got {len(features)} of {len(ids)} areas")
        partial = path.replace(".gpkg", ".partial.gpkg")
        if os.path.exists(partial):
            os.remove(partial)
        gpd.GeoDataFrame.from_features(features, crs="EPSG:4326").to_crs(crs).to_file(partial)
        os.replace(partial, path)
    return gpd.read_file(path)


def wetlands_protected_fractions(grid):
    """Rows matching COLUMNS, one per grid cell."""
    clip_path = get_nlcd_clip(grid)
    with rasterio.open(clip_path) as src:
        landcover = src.read(1)
        nwi = get_nwi_codes(clip_path, src)
        padus = get_padus(clip_path, src.crs, src.bounds)

        # Overlay: turn every layer into a yes/no grid with the same pixels as
        # the land cover raster. Then "is this pixel pasture AND not wetland
        # AND not protected?" is plain True/False logic, pixel by pixel.
        mapped = nwi != NWI_UNMAPPED
        wetland = nwi == NWI_WETLAND
        water = nwi == NWI_WATER
        status = padus["GAP_Sts"].astype(int)
        gap = {code: burn(padus[status == code], src) for code in (1, 2, 3, 4)}
        farm_easement = burn(padus[padus["DesTp_Desc"] == FARM_EASEMENT], src)

        # Which cell each pixel belongs to (1..N, 0 = none), as in land_cover.py
        cells = [(transform_geom("EPSG:4326", src.crs, cell_polygon(lat, long)), i + 1)
                 for i, (lat, long) in enumerate(grid)]
        zones = rasterize(cells, out_shape=src.shape, transform=src.transform,
                          fill=0, dtype="int32")

    gap12 = gap[1] | gap[2]
    gap3 = gap[3] & ~gap12
    protected_any = gap12 | gap3 | gap[4]
    excluded = wetland | water | farm_easement
    for code in EXCLUDED_GAP:
        excluded = excluded | gap[code]
    valid = np.isin(landcover, VALID_CLASSES)
    buildable = np.isin(landcover, BUILDABLE_CLASSES) & ~excluded

    def count(mask):
        """Number of True pixels in each cell."""
        return np.bincount(zones[mask], minlength=len(grid) + 1)[1:]

    def share(part, whole):
        """part / whole per cell; None where there is no data to divide by."""
        return [float(p / w) if w > 0 else None for p, w in zip(part, whole)]

    # Pixels are all 30 m x 30 m (equal-area projection), so a share of pixels
    # is a share of area. NWI shares are of the area NWI has mapped, protected
    # shares are of the whole cell (PAD-US is nationwide), and buildable is of
    # valid NLCD pixels, the same as land_cover.buildable_fraction.
    whole_cell = count(zones > 0)
    in_nwi = count(mapped)
    return list(zip(
        [lat for lat, _ in grid], [long for _, long in grid],
        share(in_nwi, whole_cell),
        share(count(wetland), in_nwi),
        share(count(water), in_nwi),
        share(count(gap12), whole_cell),
        share(count(gap3), whole_cell),
        share(count(protected_any), whole_cell),
        share(count(farm_easement), whole_cell),
        # Unknown wetlands or unknown land cover -> unknown buildable land.
        share(count(buildable), np.where(in_nwi > 0, count(valid), 0)),
    ))


def send_wetlands_protected_to_db(grid, db_path="main.db"):
    df = pd.DataFrame(wetlands_protected_fractions(grid), columns=COLUMNS)

    conn = sqlite3.connect(db_path, timeout=60)
    df.to_sql(name="wetlands_protected", con=conn, if_exists="replace", index=False)
    print(pd.read_sql(
        "SELECT COUNT(*) AS points, "
        "SUM(buildable_after_exclusions_fraction IS NULL) AS null_cells, "
        "ROUND(AVG(nwi_wetland_fraction), 3) AS avg_wetland, "
        "ROUND(AVG(protected_gap12_fraction), 3) AS avg_gap12, "
        "ROUND(AVG(buildable_after_exclusions_fraction), 3) AS avg_buildable "
        "FROM wetlands_protected", conn))
    conn.close()


if __name__ == "__main__":
    test_grid = [
        (41.683333, -72.921444),   # Bristol area: inland, mixed
        (40.983333, -73.521444),   # southwest corner: Long Island Sound
        (41.883333, -73.321444),   # northwest hills, near Cornwall: forest
    ]
    # Write to a separate file so a test run never replaces real data in main.db
    send_wetlands_protected_to_db(test_grid, db_path="test.db")
    conn = sqlite3.connect("test.db")
    print(pd.read_sql("SELECT * FROM wetlands_protected", conn).round(3).to_string())
    conn.close()
