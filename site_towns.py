import os
import sqlite3
import tempfile
import geopandas as gpd
import httpx
import pandas as pd
from config import PROJECT_SIZE
from contiguity import STATE_FIPS
from land_cover import CACHE_DIR
from scoring import replace_profile_rows

# What this step does: find each site's town, and how much of the site is in a
# town where new solar approvals are paused. scoring.py turns that into a warning.

# --- Data source -------------------------------------------------------------
# US Census TIGER/Line 2026 county subdivisions. In New England these are towns.
TOWNS_URL = ("https://www2.census.gov/geo/tiger/TIGER2026/COUSUB/"
             f"tl_2026_{STATE_FIPS}_cousub.zip")

# --- Towns with a pause --------------------------------------------------------
# Connecticut Public Act 26-127, section 16: the Siting Council can't approve
# solar in a town where approved solar already covers over 5.5% of the land, or
# over 2% in a town bordering that one to the north. The law names no towns.
# DEEP's draft report (November 2026) lists these three; Windsor Locks passes the
# limit because solar at Bradley Airport counts the airport's whole parcel.
# The end date is PAUSE_ENDS in scoring.py. Land zoned commercial or industrial
# on January 1, 2024 is exempt, and we have no zoning data. Not legal advice.
PAUSED_TOWNS = ["East Windsor", "Enfield", "Windsor Locks"]


def get_towns():
    """Town outlines, cached in data/."""
    path = os.path.join(CACHE_DIR, f"towns_{STATE_FIPS}_tl_2026.gpkg")
    if not os.path.exists(path):
        print("Downloading town boundaries (one-time, a few MB)...")
        response = httpx.get(TOWNS_URL, timeout=120)
        response.raise_for_status()
        # The zip goes to a temp folder that is deleted after.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            zip_path = os.path.join(folder, "towns.zip")
            with open(zip_path, "wb") as f:
                f.write(response.content)
            gpd.read_file(zip_path)[["NAME", "geometry"]].to_file(path)
    towns = gpd.read_file(path)
    missing = set(PAUSED_TOWNS) - set(towns["NAME"])
    if missing:   # a misspelled town would silently drop the warning
        raise RuntimeError(f"Paused towns not in the town map: {missing}")
    return towns


def find_towns(outlines, towns):
    """One row per site. A site can cross a town line, so "town" is the one
    holding most of it, and paused_fraction = site area inside paused towns /
    whole site area."""
    pieces = gpd.overlay(outlines[["site_id", "geometry"]], towns.to_crs(outlines.crs),
                         how="intersection")
    pieces["area"] = pieces.area
    areas = pieces.pivot_table(index="site_id", columns="NAME", values="area",
                               aggfunc="sum", fill_value=0)
    whole = outlines.set_index("site_id").area
    if set(areas.index) != set(whole.index):
        raise RuntimeError("Some sites are not inside any town")
    paused = areas.reindex(columns=PAUSED_TOWNS, fill_value=0).sum(axis=1)
    return pd.DataFrame({"town": areas.idxmax(axis=1),
                         "paused_fraction": paused / whole[areas.index]}).reset_index()


def send_site_towns_to_db(db_path="main.db", profile_name=PROJECT_SIZE, gpkg_path=None,
                          sites_db_path=None):
    """Write the site_towns table. sites_db_path lets a test read real sites but
    write somewhere else."""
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
    df = find_towns(outlines, get_towns())
    df.insert(1, "profile", profile_name)

    conn = sqlite3.connect(db_path, timeout=60)
    replace_profile_rows(df, "site_towns", conn, profile_name)
    conn.commit()
    conn.close()
    print(f"{profile_name}: {len(df)} sites in {df['town'].nunique()} towns, "
          f"{(df['paused_fraction'] > 0).sum()} at least partly in a paused town")
    return df


if __name__ == "__main__":
    # Reads the real sites, but writes to a separate file, so a test run never
    # replaces real data in main.db
    result = send_site_towns_to_db(db_path="test.db", sites_db_path="main.db")
    print(result[result["paused_fraction"] > 0].round(4).to_string(index=False))
