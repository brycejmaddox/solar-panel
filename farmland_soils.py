import os
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_bounds, transform_geom
from config import PROJECT_SIZE
from land_cover import CACHE_DIR, cell_polygon, get_nlcd_clip
from scoring import replace_profile_rows
from terrain_raster import NLCD_PIXEL
from wetlands_protected import cache_path

# What this step does: look up how good the soil is for farming, for each grid
# cell and each site. It does NOT exclude or score anything.
#
# Why it matters in Connecticut: a solar project of 2 MW or more on PRIME
# farmland can only use the Siting Council's faster route (a declaratory ruling)
# if the Department of Agriculture says in writing that the land's prime status
# won't be materially affected (CGS 16-50k(a)). The law covers prime soil only.
# State guidance also asks developers to avoid statewide and locally important
# soil, but that is advice. Not legal advice; checked December 2026.

# --- Data source -------------------------------------------------------------
# USDA NRCS soil survey (SSURGO), refreshed every fall. Soil scientists drew
# areas of similar soil, called map units, at roughly 1:12,000 to 1:24,000.
# Each map unit has a farmland rating (farmlndcl). It rates the SOIL, not how the
# land is used today: a forest or a lawn can sit on prime farmland soil.
#  - Soil Data Access (SDA): USDA's query service. Gives the list of survey areas,
#    their version dates and the rating of every map unit.
#  - Web Soil Survey: one zip of shapes per survey area. The link contains the
#    version date, so it always matches what SDA reports.
SDA_URL = "https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest"
ZIP_URL = ("https://websoilsurvey.sc.egov.usda.gov/DSD/Download/Cache/SSA/"
           "wss_SSA_{area}_%5B{date}%5D.zip")

# --- Classes -----------------------------------------------------------------
# Codes in the cached raster. 0 = no soil survey there: unknown, not "not prime".
UNMAPPED = 0
CLASS_CODES = {
    "prime": 1,
    # Prime only if someone drains it, irrigates it or protects it from floods.
    # The map can't tell whether that was done, so it's neither prime nor not.
    "prime_conditional": 2,
    "statewide": 3,       # nearly prime, chosen by each state
    "local_unique": 4,    # important to a town, or for one special crop
    "not_prime": 5,       # includes lakes and rivers that the survey drew
    "unrated": 6,         # surveyed, but USDA gave no rating
}
COLUMNS = [f"{name}_fraction" for name in CLASS_CODES]


def farmland_class(rating):
    """USDA's farmlndcl text -> one of our classes."""
    if rating is None or rating == "":
        return "unrated"
    # Several wordings: "if drained", "if irrigated", "if protected from flooding"
    if rating.startswith("Prime farmland if "):
        return "prime_conditional"
    known = {"All areas are prime farmland": "prime",
             "Farmland of statewide importance": "statewide",
             "Farmland of local importance": "local_unique",
             "Farmland of unique importance": "local_unique",
             "Not prime farmland": "not_prime"}
    if rating not in known:
        # Western states also have "statewide importance, if irrigated". Decide
        # what to do with those when we get there, rather than guess now.
        raise ValueError(f"Unrecognized farmland class: {rating!r}")
    return known[rating]


def query_sda(sql):
    """Run a query on USDA's service. Returns a list of dicts."""
    response = httpx.post(SDA_URL, json={"query": sql, "format": "JSON+COLUMNNAME"},
                          timeout=120)
    response.raise_for_status()
    table = response.json().get("Table", [])   # no matches = no "Table" at all
    return [dict(zip(table[0], row)) for row in table[1:]]


def find_surveys(bounds):
    """Survey areas whose bounding box touches ours: {area symbol: version date}.
    Found by location, so border states are included without listing them."""
    west, south, east, north = bounds
    rows = query_sda(
        "SELECT areasymbol, CONVERT(varchar(10), saverest, 23) AS version_date "
        "FROM sacatalog WHERE areasymbol <> 'US' "   # US = a coarse national map
        f"AND mbrminx < {east} AND mbrmaxx > {west} "
        f"AND mbrminy < {north} AND mbrmaxy > {south}")
    if not rows:
        raise RuntimeError("USDA lists no soil surveys for this area")
    return {row["areasymbol"]: row["version_date"] for row in rows}


def get_ratings(areas):
    """{map unit key: class code} for every map unit in these survey areas."""
    listed = ", ".join(f"'{area}'" for area in areas)
    rows = query_sda("SELECT mu.mukey, mu.farmlndcl FROM legend AS l "
                     "INNER JOIN mapunit AS mu ON mu.lkey = l.lkey "
                     f"WHERE l.areasymbol IN ({listed})")
    return {str(row["mukey"]): CLASS_CODES[farmland_class(row["farmlndcl"])] for row in rows}


def get_survey_shapes(area, date, raster):
    """One survey area's soil polygons near the raster, in the raster's CRS. The
    zip goes to a temp folder that is deleted after."""
    # ignore_cleanup_errors: Windows can briefly lock files that were just read.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        zip_path = os.path.join(folder, f"{area}.zip")
        with httpx.stream("GET", ZIP_URL.format(area=area, date=date), timeout=300) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        # GDAL reads the shapefile straight out of the zip.
        source = f"/vsizip/{zip_path}/{area}/spatial/soilmu_a_{area.lower()}.shp"
        bbox = transform_bounds(raster.crs, "EPSG:4326", *raster.bounds)
        shapes = gpd.read_file(source, bbox=bbox, columns=["MUKEY"]).to_crs(raster.crs)
    print(f"  {area}: version {date}, {len(shapes):,} polygons")
    return shapes


def get_soil_raster(grid):
    """Path of a raster lined up with the NLCD clip, one farmland class code per
    pixel. The survey dates are saved inside the file, under "soil_surveys"."""
    clip_path = get_nlcd_clip(grid)
    path = cache_path("ssurgo_farmland", clip_path, ".tif")
    if os.path.exists(path):
        return path
    with rasterio.open(clip_path) as src:
        surveys = find_surveys(transform_bounds(src.crs, "EPSG:4326", *src.bounds))
        ratings = get_ratings(surveys)
        print(f"Downloading {len(surveys)} soil surveys (one-time, several hundred MB, ~2 minutes)...")
        with ThreadPoolExecutor(max_workers=4) as pool:
            parts = list(pool.map(lambda item: get_survey_shapes(*item, src), surveys.items()))
        shapes = pd.concat(parts, ignore_index=True)

        codes = shapes["MUKEY"].astype(str).map(ratings)
        if codes.isna().any():
            missing = shapes.loc[codes.isna(), "MUKEY"].unique()[:5]
            raise RuntimeError(f"Soil polygons without a matching map unit: {missing}")
        # Soil polygons don't overlap, so the burn order doesn't matter. A pixel
        # takes the class of the polygon that its center falls in.
        burned = rasterize(zip(shapes.geometry, codes.astype(int)), out_shape=src.shape,
                           transform=src.transform, fill=UNMAPPED, dtype="uint8")
        profile = src.profile.copy()
    profile.update(dtype="uint8", nodata=UNMAPPED)
    # Write under a temporary name, then rename, so an interrupted run can't
    # leave a half-written file that looks like a good cache.
    partial = path.replace(".tif", ".partial.tif")
    with rasterio.open(partial, "w", **profile) as dst:
        dst.write(burned, 1)
        dst.update_tags(soil_surveys=", ".join(f"{a} {d}" for a, d in sorted(surveys.items())))
    os.replace(partial, path)
    return path


def class_counts(shapes, raster, codes):
    """counts[i, code] = pixels of each class inside shape i."""
    zones = rasterize([(shape, i + 1) for i, shape in enumerate(shapes)],
                      out_shape=raster.shape, transform=raster.transform,
                      fill=0, dtype="int32")
    # Same trick as land_cover.py: one number per (shape, class) pair.
    size = max(CLASS_CODES.values()) + 1
    pairs = zones.astype(np.int64) * size + codes
    return np.bincount(pairs.ravel(), minlength=(len(shapes) + 1) * size).reshape(-1, size)[1:]


def fractions(counts):
    """Coverage plus one fraction per class.
    soil_coverage  = surveyed pixels / all pixels in the shape.
    class fraction = pixels in the class / SURVEYED pixels, so the classes add
    up to 1. Water that the survey drew counts as surveyed (and "not prime").
    Not surveyed at all -> NULL, never 0."""
    surveyed = counts[:, list(CLASS_CODES.values())].sum(axis=1)
    df = pd.DataFrame({"soil_coverage": surveyed / counts.sum(axis=1)})
    for column, code in zip(COLUMNS, CLASS_CODES.values()):
        df[column] = counts[:, code] / np.where(surveyed > 0, surveyed, np.nan)
    return df


def cell_soils(grid, raster, codes):
    """One row per grid cell."""
    cells = [transform_geom("EPSG:4326", raster.crs, cell_polygon(lat, long))
             for lat, long in grid]
    df = fractions(class_counts(cells, raster, codes))
    df.insert(0, "latitude", [lat for lat, _ in grid])
    df.insert(1, "longitude", [long for _, long in grid])
    return df


def site_soils(sites, outlines, profile_name, raster, codes):
    """One row per site, in fractions and acres."""
    if set(sites["site_id"]) != set(outlines["site_id"]):
        raise RuntimeError("The sites table and the outlines file list different sites. "
                           "Run contiguity.py's step again.")
    outlines = outlines.set_index("site_id").loc[sites["site_id"]].to_crs(raster.crs)
    counts = class_counts(outlines.geometry, raster, codes)
    pixel_acres = NLCD_PIXEL ** 2 / 4046.8564224
    if not np.allclose(counts.sum(axis=1) * pixel_acres, sites["acres"]):
        raise RuntimeError("Site outlines don't match the acres in the sites table")

    df = fractions(counts)
    df.insert(0, "site_id", sites["site_id"].to_numpy())
    df.insert(1, "profile", profile_name)
    # Acres of surveyed land in each class. These add up to the site's acres
    # when soil_coverage is 1. NULL when nothing was surveyed.
    surveyed = df["soil_coverage"] > 0
    for name, code in CLASS_CODES.items():
        df[f"{name}_acres"] = np.where(surveyed, counts[:, code] * pixel_acres, np.nan)
    return df


def send_farmland_soils_to_db(grid, db_path="main.db", profile_name=PROJECT_SIZE,
                              gpkg_path=None, sites_db_path=None):
    """Write farmland_soils (per cell) and site_soils (per site). sites_db_path
    lets a test read real sites but write somewhere else."""
    gpkg_path = gpkg_path or os.path.join(CACHE_DIR, f"sites_{profile_name}.gpkg")
    conn = sqlite3.connect(sites_db_path or db_path, timeout=60)
    sites = pd.read_sql("SELECT site_id, acres FROM sites WHERE profile = ?", conn,
                        params=(profile_name,))
    conn.close()
    if sites.empty:
        raise ValueError(f"No {profile_name} sites found. Run contiguity.py's step first.")

    with rasterio.open(get_soil_raster(grid)) as raster:
        codes = raster.read(1)
        print(f"Soil surveys: {raster.tags()['soil_surveys']}")
        cells = cell_soils(grid, raster, codes)
        site_rows = site_soils(sites, gpd.read_file(gpkg_path), profile_name, raster, codes)

    conn = sqlite3.connect(db_path, timeout=60)
    cells.to_sql(name="farmland_soils", con=conn, if_exists="replace", index=False)
    replace_profile_rows(site_rows, "site_soils", conn, profile_name)
    conn.commit()
    print(pd.read_sql(
        "SELECT COUNT(*) AS cells, SUM(prime_fraction IS NULL) AS null_cells, "
        "ROUND(AVG(prime_fraction), 3) AS avg_prime, "
        "ROUND(AVG(statewide_fraction), 3) AS avg_statewide FROM farmland_soils",
        conn).to_string(index=False))
    print(pd.read_sql(
        "SELECT profile, COUNT(*) AS sites, ROUND(SUM(prime_acres)) AS prime_acres, "
        "ROUND(SUM(statewide_acres)) AS statewide_acres, "
        "SUM(prime_fraction > 0.5) AS mostly_prime, "
        "SUM(prime_fraction + statewide_fraction > 0.5) AS mostly_prime_or_statewide "
        "FROM site_soils GROUP BY profile", conn).to_string(index=False))
    conn.close()


def check_classes():
    """Ratings with known answers."""
    assert farmland_class("All areas are prime farmland") == "prime"
    assert farmland_class("Prime farmland if drained") == "prime_conditional"
    assert farmland_class("Not prime farmland") == "not_prime"
    assert farmland_class(None) == "unrated"
    for unknown in ["Farmland of statewide importance, if irrigated", "something new"]:
        try:
            farmland_class(unknown)
        except ValueError:
            continue
        raise AssertionError(f"{unknown!r} should have been refused")
    # Columns: 0 = unmapped, then the six classes.
    result = fractions(np.array([[5, 3, 0, 1, 0, 1, 0], [9, 0, 0, 0, 0, 0, 0]]))
    assert result.loc[0, "soil_coverage"] == 0.5 and result.loc[0, "prime_fraction"] == 0.6
    assert result.loc[1, "soil_coverage"] == 0 and result.loc[1, COLUMNS].isna().all()
    print("Farmland class checks passed: ratings, denominators, missing data")


if __name__ == "__main__":
    check_classes()
    test_grid = [
        (41.683333, -72.921444),   # Bristol area: inland, mixed
        (40.983333, -73.521444),   # southwest corner: Long Island Sound
        (41.883333, -73.321444),   # northwest hills, near Cornwall: forest
    ]
    # Reads the real sites, but writes to a separate file, so a test run never
    # replaces real data in main.db
    send_farmland_soils_to_db(test_grid, db_path="test.db", sites_db_path="main.db")
    conn = sqlite3.connect("test.db")
    print(pd.read_sql("SELECT * FROM farmland_soils", conn).round(3).to_string())
    conn.close()
