import os
import sqlite3
import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import shapely
from config import PROJECT_SIZE, STATE_FIPS
from contiguity import get_state_boundary
from land_cover import CACHE_DIR
from scoring import replace_profile_rows

# What this step does: measure how much of each site lies in mapped rare species
# habitat, and how far the nearest mapped habitat is. These are facts to review.
# They don't change the score or remove any land.
#
# How to read the results:
#  - Overlap means "a review is likely". It does NOT mean "a rare species is
#    here" or "can't build". DEEP says small changes to a plan often solve the problem.
#  - No overlap does NOT prove there are no rare species. Much of Connecticut has
#    never been surveyed. The state strongly recommends surveys for any project
#    over 10 acres, inside or outside these areas, so for every utility site.
#  - The state blurs these areas on purpose and hides the species names, to protect
#    them. Never use this to guess a species or an exact spot. For the same reason,
#    2% overlap isn't safer than 40%: any overlap at all means a review. A site just
#    outside an area deserves a look too, since access roads could cross into it.
#  - The state maps mostly stop at the Connecticut border, so a site near it could
#    be closer to habitat in the next state than the distance says.

# --- Data sources ------------------------------------------------------------
# Checked December 2026. Each source keeps its own columns, because being inside
# one means something different from being inside another.
#
# nddb: CT DEEP Natural Diversity Data Base areas, December 2026 version. Known
#   places of state or federally listed species, old records included. DEEP moves
#   each land record by a random amount, then draws 0.25 miles around it.
#   Terms: CC0 (free to use). DEEP asks for credit ("Compiled by CT DEEP") and
#   limits it to early screening, no more detailed than 1:24,000.
#   Inside: the developer must ask DEEP for a review, and its letter must go in with
#   the construction stormwater permit. DEEP says about 10 weeks, longer if a
#   survey has to wait for a season. The letter lasts two years. Solar has no
#   exemption (DEEP solar factsheet, November 2024; stormwater permit, Appendix A,
#   January 2026).
#   New versions come out every June and December, and DEEP wants a check no more
#   than 6 months old. To update, delete the cached file.
# state_habitat: CT DEEP Critical Habitats, mapped 2007-2009, posted July 2024.
#   Rare types of habitat, such as sand barrens and cedar swamps. Terms: CC0.
#   Inside: no automatic review, but DEEP recommends surveys here even for small
#   projects. Only some habitats are mapped, mostly from air photos.
# federal_habitat: US Fish and Wildlife Service critical habitat, final rules,
#   December 2026. Terms: no restrictions, but not the legal boundary.
#   Inside: only matters if the project needs a federal permit or money. Then that
#   federal agency must consult the Service.
# federal_proposed: the same, but proposed and not yet in force.
#
# Left out: ocean and river habitat from NOAA (such as sturgeon in the Connecticut
# River), because no site is in the water.
CT_SERVICES = "https://services1.arcgis.com/FjPcSmEFuDYlIdKC/arcgis/rest/services/"
FEDERAL_SERVICE = ("https://services.arcgis.com/QVENGdaPbd4LUkLV/arcgis/rest/services/"
                   "USFWS_Critical_Habitat/FeatureServer/")
# Sources for one state only. Another state needs its own entries here. Until then
# its columns are NULL (not checked), never 0.
STATE_SOURCES = {
    "09": {"nddb": CT_SERVICES + "Natural_Diversity_Database/FeatureServer/0",
           "state_habitat": CT_SERVICES + "Critical_Habitats/FeatureServer/0"},
}
NATIONAL_SOURCES = {"federal_habitat": FEDERAL_SERVICE + "0",
                    "federal_proposed": FEDERAL_SERVICE + "2"}
STATE_COLUMNS = ["nddb", "state_habitat"]
MAP_DATE = "MAPDATE"   # NDDB's own version label, such as "December 2026"

# Look this far for the nearest area. The national map is huge, so only the part
# around the state is downloaded.
SEARCH_KM = 100
PAGE = 200   # areas per request (the servers' limit is 1000)
SQ_M_PER_ACRE = 4046.8564224


def download_areas(url, box=None):
    """Every area on an official map server, or only those touching a box
    (west, south, east, north in degrees)."""
    where = {"where": "1=1"}
    if box is not None:
        where.update(geometry=",".join(map(str, box)), inSR=4326,
                     geometryType="esriGeometryEnvelope",
                     spatialRel="esriSpatialRelIntersects")
    with httpx.Client(timeout=120) as client:
        def query(**params):
            response = client.post(f"{url}/query", data=params)
            response.raise_for_status()
            result = response.json()
            if "error" in result:   # these servers report errors with status 200
                raise RuntimeError(f"Habitat query failed: {result['error']}")
            return result

        expected = query(**where, returnCountOnly="true", f="json")["count"]
        ids = query(**where, returnIdsOnly="true", f="json")["objectIds"] or []
        features = []
        for i in range(0, len(ids), PAGE):
            features += query(objectIds=",".join(map(str, ids[i:i + PAGE])),
                              outFields="*", outSR=4326, f="geojson")["features"]
    # A missing area would look like land with no review, so make sure we got all.
    got = sum(feature["geometry"] is not None for feature in features)
    if got != expected:
        raise RuntimeError(f"Habitat: got {got} of {expected} areas from {url}")
    # Species and habitat names are dropped here. Only the outline is needed.
    return gpd.GeoDataFrame(
        {"map_date": [f["properties"].get(MAP_DATE) for f in features]},
        geometry=[shapely.geometry.shape(f["geometry"]) for f in features], crs="EPSG:4326")


def get_areas(name, url, crs, national=False):
    """One source's areas, cached in data/."""
    path = os.path.join(CACHE_DIR, f"habitat_{name}_{STATE_FIPS}.gpkg")
    if not os.path.exists(path):
        print(f"Downloading {name} areas (one-time)...")
        box = None
        if national:
            state = get_state_boundary("EPSG:5070").buffer(SEARCH_KM * 1000)
            box = state.to_crs("EPSG:4326").total_bounds
        areas = download_areas(url, box)
        # Write under a temporary name, then rename, so an interrupted run can't
        # leave a half-written file that looks like a good cache.
        partial = path.replace(".gpkg", ".partial.gpkg")
        if os.path.exists(partial):
            os.remove(partial)
        areas.to_file(partial)
        os.replace(partial, path)
        print(f"Saved all {len(areas)} {name} areas")
    areas = gpd.read_file(path).to_crs(crs)
    areas["geometry"] = areas.make_valid()   # some outlines cross themselves
    return areas


def measure_overlap(outlines, areas, name):
    """One row per site, in the same order: share and acres inside the areas, and
    km to the nearest one (0 = touches or overlaps).

    Share 0 with no distance = checked, and nothing within SEARCH_KM.
    All NULL = this source wasn't checked (areas is None)."""
    columns = [f"{name}_fraction", f"{name}_acres", f"{name}_distance_km"]
    rows = []
    for site in outlines.geometry:
        if areas is None:
            rows.append((np.nan, np.nan, np.nan))
            continue
        found = areas[areas.intersects(site)]
        # Merged first, so land inside two overlapping areas counts once.
        covered = shapely.intersection(site, found.union_all()).area
        km = areas.distance(site).min() / 1000   # NaN if there are no areas
        rows.append((min(covered / site.area, 1.0),   # rounding can give 1.0000001
                     covered / SQ_M_PER_ACRE,
                     km if km <= SEARCH_KM else np.nan))
    return pd.DataFrame(rows, columns=columns, dtype=float)


def send_habitat_to_db(db_path="main.db", profile_name=PROJECT_SIZE, gpkg_path=None,
                       sites_db_path=None):
    """Write the site_habitat table. sites_db_path lets a test read real sites
    but write somewhere else."""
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
    # Distances on it are about 1% off here, which is fine for screening.
    outlines = outlines.to_crs("EPSG:5070")

    state_sources = STATE_SOURCES.get(STATE_FIPS, {})
    df = pd.DataFrame({"site_id": outlines["site_id"], "profile": profile_name,
                       "nddb_map_date": None})
    for name in [*STATE_COLUMNS, *NATIONAL_SOURCES]:
        url = state_sources.get(name) or NATIONAL_SOURCES.get(name)
        areas = get_areas(name, url, outlines.crs, name in NATIONAL_SOURCES) if url else None
        df = df.join(measure_overlap(outlines, areas, name))
        if name == "nddb" and areas is not None:
            # Kept with the results, because a review needs a recent map.
            df["nddb_map_date"] = " and ".join(sorted(areas["map_date"].dropna().unique()))

    conn = sqlite3.connect(db_path, timeout=60)
    replace_profile_rows(df, "site_habitat", conn, profile_name)
    conn.commit()
    conn.close()
    for name in [*STATE_COLUMNS, *NATIONAL_SOURCES]:
        share = df[f"{name}_fraction"]
        print(f"{profile_name}: {name} not checked" if share.isna().all() else
              f"{profile_name}: {(share > 0).sum()} of {len(df)} sites overlap {name} areas")
    return df


def check_habitat():
    """Made-up shapes with known answers."""
    def shapes(*boxes):
        return gpd.GeoDataFrame(geometry=[shapely.box(*b) for b in boxes], crs="EPSG:5070")
    # 1 km squares: one half covered, one 2 km from the nearest area, one far away.
    sites = shapes((0, 0, 1000, 1000), (4000, 0, 5000, 1000), (900_000, 0, 901_000, 1000))
    # Two areas that overlap each other. Counted twice, they would add up to 80%.
    areas = shapes((500, 0, 2000, 1000), (700, 0, 1500, 1000))
    half, near, far = measure_overlap(sites, areas, "x").itertuples(index=False)
    assert half.x_fraction == 0.5 and half.x_distance_km == 0
    assert round(half.x_acres, 1) == 123.6   # half of 1 km2
    assert near.x_fraction == 0 and near.x_acres == 0 and near.x_distance_km == 2
    assert far.x_fraction == 0 and np.isnan(far.x_distance_km)
    # Checked with nothing nearby is 0. Not checked is NULL, never 0.
    assert (measure_overlap(sites, areas.iloc[:0], "x")["x_fraction"] == 0).all()
    assert measure_overlap(sites, None, "x").isna().all().all()
    print("Habitat checks passed: overlap counted once, distance, none nearby, not checked")


if __name__ == "__main__":
    check_habitat()
    # Reads the real sites, but writes to a separate file, so a test run never
    # replaces real data in main.db
    result = send_habitat_to_db(db_path="test.db", sites_db_path="main.db")
    print(result.drop(columns=["profile"]).round(3).to_string(index=False))
