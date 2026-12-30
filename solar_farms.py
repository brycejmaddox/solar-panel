import os
import sqlite3
import tempfile
import zipfile
import geopandas as gpd
import httpx
import pandas as pd
import shapely
from config import PROJECT_SIZE
from land_cover import CACHE_DIR
from scoring import replace_profile_rows

# What this step does: find how much of each site is already a solar farm. The
# land cover map calls the ground under panels open land, and the building map
# leaves panels out, so nothing else catches this. scoring.py turns it into a
# warning. The site stays in the ranking, and its acres and score don't change.

# --- Data source -------------------------------------------------------------
# US Large-Scale Solar Photovoltaic Database (USGS and Berkeley Lab): outlines of
# US ground-mounted solar farms of 1 MW or more. It can miss small or very new
# ones, and it outlines the panels, not the fence, so the share is a low estimate.
# The link always gives the newest version. To update, delete the cached file.
SOLAR_FARMS_URL = "https://energy.usgs.gov/uspvdb/assets/data/uspvdbGeoJSON.zip"
# Version 4.0 (April 2026) has 6,611. Far fewer means a broken download, which
# would silently drop warnings.
MIN_EXPECTED_FARMS = 6000


def get_solar_farms(crs):
    """Every mapped US solar farm, cached in data/."""
    path = os.path.join(CACHE_DIR, "solar_farms_us.gpkg")
    if not os.path.exists(path):
        print("Downloading existing solar farms (one-time, ~10 MB)...")
        response = httpx.get(SOLAR_FARMS_URL, timeout=120, follow_redirects=True)
        response.raise_for_status()
        # The zip goes to a temp folder that is deleted after.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            zip_path = os.path.join(folder, "farms.zip")
            with open(zip_path, "wb") as f:
                f.write(response.content)
            with zipfile.ZipFile(zip_path) as z:
                name = next(n for n in z.namelist() if n.endswith(".geojson"))
            farms = gpd.read_file(f"zip://{zip_path}!{name}")
        if len(farms) < MIN_EXPECTED_FARMS:
            raise RuntimeError(f"Only {len(farms)} solar farms downloaded")
        print(f"Saved {len(farms)} solar farms from {name}")
        farms[["p_name", "p_year", "p_cap_ac", "geometry"]].to_file(path)
    farms = gpd.read_file(path).to_crs(crs)
    farms["geometry"] = farms.make_valid()   # some outlines cross themselves
    return farms


def find_solar_farms(outlines, farms):
    """One row per site: the share of it inside a solar farm, and which ones."""
    rows = []
    for site in outlines.itertuples():
        found = farms[farms.intersects(site.geometry)]
        # Joined first, so land inside two overlapping outlines counts once.
        covered = shapely.intersection(site.geometry, found.union_all()).area
        # ";" separates warnings in the saved text, so it can't be in a name.
        names = [f"{farm.p_name.replace(';', ',')}, built {farm.p_year:.0f}"
                 for farm in found.sort_values("p_name").itertuples()]
        rows.append((site.site_id, covered / site.geometry.area, " and ".join(names)))
    return pd.DataFrame(rows, columns=["site_id", "solar_farm_fraction", "solar_farms"])


def send_solar_farms_to_db(db_path="main.db", profile_name=PROJECT_SIZE, gpkg_path=None,
                           sites_db_path=None):
    """Write the site_solar_farms table. sites_db_path lets a test read real
    sites but write somewhere else."""
    gpkg_path = gpkg_path or os.path.join(CACHE_DIR, f"sites_{profile_name}.gpkg")
    conn = sqlite3.connect(sites_db_path or db_path, timeout=60)
    sites = pd.read_sql("SELECT site_id FROM sites WHERE profile = ?", conn,
                        params=(profile_name,))
    conn.close()
    if sites.empty:
        raise ValueError(f"No {profile_name} sites found. Run contiguity.py's step first.")
    outlines = gpd.read_file(gpkg_path)
    if set(sites["site_id"]) != set(outlines["site_id"]):
        raise RuntimeError("The sites table and the outlines file list different sites. "
                           "Run contiguity.py's step again.")
    # EPSG:5070 is an equal-area map, so shares of land are measured correctly.
    outlines = outlines.to_crs("EPSG:5070")
    df = find_solar_farms(outlines, get_solar_farms(outlines.crs))
    df.insert(1, "profile", profile_name)

    conn = sqlite3.connect(db_path, timeout=60)
    replace_profile_rows(df, "site_solar_farms", conn, profile_name)
    conn.commit()
    conn.close()
    print(f"{profile_name}: {(df['solar_farm_fraction'] > 0).sum()} of {len(df)} sites "
          "overlap an existing solar farm")
    return df


def check_solar_farms():
    """Made-up shapes with known answers."""
    sites = gpd.GeoDataFrame({"site_id": ["half", "none"]}, crs="EPSG:5070",
                             geometry=[shapely.box(0, 0, 10, 10), shapely.box(50, 50, 60, 60)])
    farms = gpd.GeoDataFrame({"p_name": ["B; Inc", "A"], "p_year": [2020, 2021]}, crs="EPSG:5070",
                             geometry=[shapely.box(5, 0, 20, 10), shapely.box(5, 0, 10, 10)])
    half, none = find_solar_farms(sites, farms).itertuples(index=False)
    assert half.solar_farm_fraction == 0.5   # the overlap of the two counts once
    assert half.solar_farms == "A, built 2021 and B, Inc, built 2020"
    assert none.solar_farm_fraction == 0 and none.solar_farms == ""
    print("Solar farm checks passed: overlap, no farm, names")


if __name__ == "__main__":
    check_solar_farms()
    # Reads the real sites, but writes to a separate file, so a test run never
    # replaces real data in main.db
    result = send_solar_farms_to_db(db_path="test.db", sites_db_path="main.db")
    print(result[result["solar_farm_fraction"] > 0].round(3).to_string(index=False))
