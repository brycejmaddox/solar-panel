import hashlib
import os
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import rasterio
import shapely
from config import PROJECT_SIZE, STATE_FIPS
from grid_calculation import build_grid
from land_cover import CACHE_DIR, get_nlcd_clip
from scoring import replace_profile_rows
from wetlands_protected import burn

# What this does: find roads and buildings, which the 30 m land cover often misses.
#  1. contiguity.py uses setback_pixels() to cut a setback (an empty strip) around
#     them out of the sites.
#  2. Its own step then measures what is still in and around each finished site.
#     Small overlaps remain, because a pixel is cut only if its center is in a strip.

# --- Buildings ---------------------------------------------------------------
# Connecticut's "2D Building Footprints" (CC0, free to reuse): every building over
# 100 sq ft, traced from laser scans (LiDAR) flown in spring 2023. Newer buildings
# are missing, and barns and sheds count the same as houses. Most plastic growing
# tunnels and RVs are NOT in it, so the Granby nursery still looks nearly empty.
# Connecticut only: another state needs its own source, such as FEMA's USA Structures.
BUILDINGS_URL = ("https://services3.arcgis.com/3FL1kr7L4LvwA2Kb/arcgis/rest/services/"
                 "2D_Building_Footprints/FeatureServer/0/query")
BUILDINGS_PAGE = 2000   # the server's limit per request
WORKERS = 4             # requests at once

# --- Roads -------------------------------------------------------------------
# US Census TIGER/Line 2026: public domain, whole US. Lines follow the middle of the
# road and can be several meters off.
ROADS_URL = "https://www2.census.gov/geo/tiger/TIGER2026/ROADS/tl_2026_{county}_roads.zip"
COUNTIES = {"09": [f"09{number}" for number in range(110, 200, 10)]}   # CT planning regions
# Census road types (MTFCC). Census files many farm lanes under S1400, "local road",
# next to real streets. In aerial photos of five sites, some "roads" were lanes a
# project could move or cross, so a road here is something to check, not a barrier.
LOCAL_ROADS = ["S1100", "S1200", "S1400", "S1630", "S1640"]   # highway to local, ramps
MINOR_ROADS = ["S1500", "S1730", "S1740", "S1780"]   # tracks, alleys, private, parking

# --- Lanes checked by eye ----------------------------------------------------
# "Roads" that look like farm lanes or dirt tracks on aerial photos, so a project could
# probably cross them. They don't count as splitting a site, which is all this list
# changes: their setback stays cut out, so acres and scores stay the same.
# A photo can't show whether a lane is legally a public road, so the reports still
# say to ask the town. Keyed by state, then by the Census road ID (LINEARID).
LANES_CHECKED_ON = "December 30, 2026"   # against the spring 2023 and 2025 photos
CHECKED_LANES = {
    "09": {
        "1104469410386": "Plainfield: unnamed gravel lane from a farm to a gravel pit",
        "110431753183": "Suffield: Blackhill Rd, a dirt lane past a farm building, ends in the fields",
        "110431743270": "East Windsor: Craftsman Rd, one lane wide and partly gravel. The least certain",
        "1102150573209": "Suffield: unnamed dirt track",
        "1102150573178": "Suffield: unnamed dirt track",
        "1102212766942": "Suffield: unnamed dirt track",
        "11040285678041": "Suffield: unnamed dirt track, from a small parking area",
    },
}

# --- Setbacks ----------------------------------------------------------------
# Estimates, not rules: each town and permit sets its own.
ROAD_SETBACK_M = 20       # from the road's middle: about 5 m of road, 15 m of strip
MAX_LANE_GAP_M = 90       # 40 m of strip, plus the stepped edges of 30 m pixels
BUILDING_SETBACK_M = 30   # about 100 ft from a building's wall

ACRE_M2 = 4046.8564224
SQFT_PER_M2 = 10.7639


def get_roads(crs):
    """Every road in the state, cached in data/."""
    path = os.path.join(CACHE_DIR, f"roads_{STATE_FIPS}_tl_2026.gpkg")
    if not os.path.exists(path):
        print("Downloading roads (one-time, ~20 MB)...")
        parts = []
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for county in COUNTIES[STATE_FIPS]:
                response = httpx.get(ROADS_URL.format(county=county), timeout=120)
                response.raise_for_status()
                zip_path = os.path.join(folder, f"{county}.zip")
                with open(zip_path, "wb") as f:
                    f.write(response.content)
                parts.append(gpd.read_file(zip_path)[["LINEARID", "FULLNAME", "MTFCC", "geometry"]])
        pd.concat(parts, ignore_index=True).to_file(path)
    return gpd.read_file(path).to_crs(crs)


def query_buildings(client, box, **params):
    """One request for the buildings touching a box (EPSG:4326)."""
    response = client.post(BUILDINGS_URL, data={
        "where": "1=1", "geometry": ",".join(map(str, box)), "inSR": 4326,
        "geometryType": "esriGeometryEnvelope", "spatialRel": "esriSpatialRelIntersects",
        **params})
    response.raise_for_status()
    result = response.json()
    if "error" in result:   # this server reports errors with status 200
        raise RuntimeError(f"Buildings query failed: {result['error']}")
    return result


def buildings_in_box(client, box):
    """All buildings touching a box, checked against the server's own count."""
    expected = query_buildings(client, box, returnCountOnly="true", f="json")["count"]
    features = []
    while len(features) < expected:
        page = query_buildings(client, box, outFields="OBJECTID", outSR=4326, f="geojson",
                               orderByFields="OBJECTID", resultOffset=len(features),
                               resultRecordCount=BUILDINGS_PAGE)["features"]
        if not page:   # missing buildings would look like open land
            raise RuntimeError(f"Buildings: got {len(features)} of {expected}")
        features += page
    return features


def get_buildings(outlines):
    """Buildings in and around the sites, cached in data/. The file name holds a
    fingerprint of the sites, so new sites trigger a new download."""
    around = outlines.geometry.buffer(BUILDING_SETBACK_M + 70).to_crs("EPSG:4326").bounds.round(5)
    boxes = sorted(map(tuple, around.to_numpy().tolist()))
    key = hashlib.sha256(repr(boxes).encode()).hexdigest()[:10]
    path = os.path.join(CACHE_DIR, f"buildings_{STATE_FIPS}_2023_{key}.gpkg")
    if not os.path.exists(path):
        print(f"Downloading buildings around {len(boxes)} sites (one-time)...")
        with (httpx.Client(timeout=60, transport=httpx.HTTPTransport(retries=3)) as client,
              ThreadPoolExecutor(WORKERS) as pool):
            found = list(pool.map(lambda box: buildings_in_box(client, box), boxes))
        # Neighboring boxes overlap, so the same building can arrive twice.
        unique = {f["properties"]["OBJECTID"]: f for part in found for f in part}
        buildings = gpd.GeoDataFrame.from_features(list(unique.values()), crs="EPSG:4326")
        buildings["geometry"] = buildings.make_valid()
        buildings.to_file(path)
    return gpd.read_file(path).to_crs(outlines.crs)


def near(features, area, distance=0):
    """The features within a distance of a shape."""
    return features.iloc[features.sindex.query(area, predicate="dwithin", distance=distance)]


def setback_pixels(outlines, shape, transform):
    """Which pixels are too close to a road, and which to a building, near the
    outlines. Farther away nothing is looked up, so everything there is False."""
    raster = SimpleNamespace(shape=shape, transform=transform)
    around = shapely.union_all(outlines.to_numpy())
    roads = get_roads(outlines.crs)
    strips = near(roads[roads["MTFCC"].isin(LOCAL_ROADS)], around, ROAD_SETBACK_M)
    yards = near(get_buildings(outlines), around, BUILDING_SETBACK_M)
    return (burn(gpd.GeoDataFrame(geometry=strips.buffer(ROAD_SETBACK_M)), raster),
            burn(gpd.GeoDataFrame(geometry=yards.buffer(BUILDING_SETBACK_M)), raster))


def blocked_land(roads, buildings, area):
    """Setbacks around the roads and buildings near a shape: two shapes."""
    streets = near(roads[roads["MTFCC"].isin(LOCAL_ROADS)], area, ROAD_SETBACK_M)
    houses = near(buildings, area, BUILDING_SETBACK_M)
    return (shapely.union_all(streets.buffer(ROAD_SETBACK_M).to_numpy()),
            shapely.union_all(houses.buffer(BUILDING_SETBACK_M).to_numpy()))


def largest_piece_acres(usable, raster, bridge=shapely.Polygon()):
    """Biggest connected part, by the same rule that built the sites: 30 m pixels,
    and no joining through strips one pixel wide. bridge = land that may join two
    parts but isn't counted, such as the strip along a lane that can be crossed."""
    from contiguity import PIXEL_ACRES, label_sites   # here, since contiguity imports this file
    if usable.is_empty:
        return 0.0
    window = rasterio.windows.from_bounds(*usable.bounds, raster.transform).round_offsets(
        op="floor").round_lengths(op="ceil")
    # One extra pixel on each side, so nothing is cut off by rounding.
    window = rasterio.windows.Window(window.col_off - 1, window.row_off - 1,
                                     window.width + 2, window.height + 2)
    clip = SimpleNamespace(shape=(int(window.height), int(window.width)),
                           transform=raster.window_transform(window))
    counted = burn(gpd.GeoSeries([usable]), clip)
    pieces = label_sites(counted if bridge.is_empty else counted | burn(gpd.GeoSeries([bridge]), clip))
    pieces = np.where(counted, pieces, 0)
    return float(np.bincount(pieces.ravel())[1:].max(initial=0) * PIXEL_ACRES)


def lane_bridge(lanes, area, blocked):
    """The strips along checked lanes that lie between two parts of the site. Closing
    (grow the site, then shrink it back) fills only narrow gaps, so a lane can't join
    parts that are far from each other."""
    strips = shapely.union_all(lanes.buffer(ROAD_SETBACK_M).to_numpy())
    between = area.buffer(MAX_LANE_GAP_M / 2).buffer(-MAX_LANE_GAP_M / 2)
    return shapely.intersection(strips, between).difference(blocked)


def measure_sites(outlines, roads, buildings, raster, checked_lanes=()):
    """One row per site. checked_lanes = road IDs that don't split a site."""
    rows = []
    for site in outlines.itertuples():
        area = site.geometry
        houses = near(buildings, area, BUILDING_SETBACK_M)
        overlap = houses.intersection(area).area
        inside = overlap > 0.5 * houses.area
        crossing = near(roads, area)
        meters = crossing.intersection(area).length
        local = crossing["MTFCC"].isin(LOCAL_ROADS)
        named = meters[local].groupby(crossing["FULLNAME"][local]).sum()
        road_strip, building_strip = blocked_land(roads, buildings, area)
        usable = area.difference(shapely.union_all([road_strip, building_strip]))
        lanes = near(roads[roads["LINEARID"].isin(checked_lanes)], area, ROAD_SETBACK_M)
        real_strip, _ = blocked_land(roads[~roads["LINEARID"].isin(checked_lanes)], buildings, area)
        bridge = lane_bridge(lanes, area, shapely.union_all([real_strip, building_strip]))
        names = lanes["FULLNAME"].dropna().unique()
        rows.append({
            "site_id": site.site_id,
            # More than half inside the outline.
            "building_count": int(inside.sum()),
            "building_sqft": overlap[inside].sum() * SQFT_PER_M2,
            # In the site or close enough that its setback cuts into it. Counts
            # houses in the gaps and along the edge.
            "building_near_count": len(houses),
            "road_km": meters[local].sum() / 1000,
            "minor_road_km": meters[crossing["MTFCC"].isin(MINOR_ROADS)].sum() / 1000,
            "longest_road": named.idxmax() if len(named) else None,   # None = no named road
            "road_setback_acres": area.intersection(road_strip).area / ACRE_M2,
            "building_setback_acres": area.intersection(building_strip).area / ACRE_M2,
            # What is left in total, and the biggest part if every road splits the site.
            "usable_acres": usable.area / ACRE_M2,
            "largest_piece_acres": largest_piece_acres(usable, raster),
            # The same, but checked farm lanes can be crossed. The split warning uses this.
            "largest_piece_lanes_ok_acres": largest_piece_acres(usable, raster, bridge),
            "checked_lanes": " and ".join(names) if len(names) else
                             "unnamed" if len(lanes) else ""})
    return pd.DataFrame(rows)


def send_roads_buildings_to_db(db_path="main.db", profile_name=PROJECT_SIZE, gpkg_path=None,
                               sites_db_path=None):
    """Write the site_roads_buildings table. sites_db_path lets a test read real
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
    with rasterio.open(get_nlcd_clip(build_grid())) as raster:
        roads, lanes = get_roads(outlines.crs), CHECKED_LANES.get(STATE_FIPS, {})
        gone = set(lanes) - set(roads["LINEARID"])
        if gone:   # a newer road map can renumber roads, and the lane would split again
            raise RuntimeError(f"Checked lanes not in the road map: {gone}")
        df = measure_sites(outlines, roads, get_buildings(outlines), raster, lanes)
    df.insert(1, "profile", profile_name)

    conn = sqlite3.connect(db_path, timeout=60)
    replace_profile_rows(df, "site_roads_buildings", conn, profile_name)
    conn.commit()
    conn.close()
    print(f"{profile_name}: {len(df)} sites, {(df['building_count'] > 0).sum()} with a building "
          f"inside, {(df['road_km'] > 0).sum()} with a road inside")
    return df


def check_measuring():
    """A made-up 600 x 600 m site with known answers."""
    from contiguity import PIXEL_ACRES
    class Raster:
        transform = rasterio.transform.from_origin(0, 600, 30, 30)
        def window_transform(self, window):
            return rasterio.windows.transform(window, self.transform)
    outlines = gpd.GeoDataFrame({"site_id": ["a"]}, geometry=[shapely.box(0, 0, 600, 600)],
                                crs="EPSG:5070")
    # A road up the middle, a farm track, and one 10 x 10 m house in the left half.
    roads = gpd.GeoDataFrame({"LINEARID": ["1", "2"], "FULLNAME": ["Main St", None],
                              "MTFCC": ["S1400", "S1500"]},
                             geometry=[shapely.LineString([(315, -50), (315, 650)]),
                                       shapely.LineString([(0, 90), (100, 90)])], crs="EPSG:5070")
    house = gpd.GeoDataFrame(geometry=[shapely.box(100, 300, 110, 310)], crs="EPSG:5070")
    row = measure_sites(outlines, roads, house, Raster()).iloc[0]
    assert row["building_count"] == 1 and row["longest_road"] == "Main St"
    assert np.isclose(row["road_km"], 0.6) and np.isclose(row["minor_road_km"], 0.1)
    assert np.isclose(row["road_setback_acres"], 40 * 600 / ACRE_M2)   # 20 m each side
    # The road splits it. The left part is 10 pixels by 20 minus the yard, and the
    # right part is 9 by 20.
    assert 180 * PIXEL_ACRES < row["largest_piece_acres"] < 200 * PIXEL_ACRES
    assert row["largest_piece_lanes_ok_acres"] == row["largest_piece_acres"] and row["checked_lanes"] == ""
    # As a checked lane it no longer splits the site, but its own strip isn't counted.
    lane = measure_sites(outlines, roads, house, Raster(), ["1"]).iloc[0]
    assert lane["checked_lanes"] == "Main St" and lane["largest_piece_acres"] == row["largest_piece_acres"]
    assert 360 * PIXEL_ACRES < lane["largest_piece_lanes_ok_acres"] <= 380 * PIXEL_ACRES
    empty = measure_sites(outlines, roads.iloc[:0], house.iloc[:0], Raster()).iloc[0]
    assert empty["building_count"] == 0 and empty["longest_road"] is None
    assert np.isclose(empty["largest_piece_acres"], 400 * PIXEL_ACRES)
    print("Roads and buildings checks passed: counts, lengths, setbacks, splitting, checked lanes")


if __name__ == "__main__":
    check_measuring()
    # Reads the real sites, but writes to a separate file, so a test run never
    # replaces real data in main.db
    result = send_roads_buildings_to_db(db_path="test.db", sites_db_path="main.db")
    print(result.drop(columns="profile").round(2).to_string(index=False))
