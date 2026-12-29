import os
import re
import sqlite3
import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.warp import transform_bounds
from scipy import ndimage
from config import PROJECT_PROFILES, PROJECT_SIZE, STATE_FIPS
from flood_zones import COASTAL_V, FLOODWAY, ONE_PCT, UNMAPPED, get_flood_raster
from land_cover import BUILDABLE_GROUPS, CACHE_DIR, CLASS_GROUPS, get_nlcd_clip
from roads_buildings import setback_pixels
from terrain_raster import NLCD_PIXEL, get_slope_raster
from transmission import (TRANSMISSION_MIN_KV, get_osm_power, nearest, parse_osm,
                          to_albers)
from wetlands_protected import (BUILDABLE_CLASSES, EXCLUDED_GAP, FARM_EASEMENT,
                                NWI_NONE, burn, get_nwi_codes, get_padus)

# What this step does: stack every layer's 30 m pixels, keep the pixels that
# pass all the rules, join neighboring ones into sites, and drop sites that are
# too small or too far from the grid. It does NOT score or rank them.
#
# Limits to remember when reading the results:
#  - A road can cross a site. Its strip is cut out of the acres, but the land on
#    both sides still counts as one site, because a project can span a road. Wide
#    roads that NLCD marks as developed still split sites.
#  - The building data misses most growing tunnels and RVs (see roads_buildings.py).
#  - A site is connected LAND, not one property. It may have many owners.

# --- State boundary ----------------------------------------------------------
# US Census TIGER/Line 2026: the legal state boundary, which runs out into Long
# Island Sound. That's fine, because the land cover rule removes the water.
STATE_SOURCE = ("/vsizip/vsicurl/https://www2.census.gov/geo/tiger/TIGER2026/"
                "STATE/tl_2026_us_state.zip/tl_2026_us_state.shp")

# --- State-preserved farms ---------------------------------------------------
# CT Department of Agriculture, "Farmland Preservation 2025", hosted by CT DEEP.
# The state bought these farms' development rights, so the deed permanently
# limits them to farming, and state guidance (a draft) rules out commercial
# solar. PAD-US has many of them too, but often as just "Unknown Easement".
# Limits: covers state programs only, not farms protected only by a town or land
# trust, and farms preserved after the map was made are missing.
# Connecticut only: another state needs its own source here.
FARMS_URL = ("https://services1.arcgis.com/FjPcSmEFuDYlIdKC/arcgis/rest/services/"
             "Farmland_Preservation_DoAG_2025/FeatureServer/1/query")

# --- Connection rules --------------------------------------------------------
# 4 = pixels connect only across a shared edge. 8 = corners count too. Two
# fields that meet only at a corner aren't usefully connected, so 4 is the base.
CONNECTIVITY = 4
# Land must be at least this many pixels wide to hold a site together. 2 pixels
# = 60 m, so a one-pixel (30 m) strip no longer turns two fields into one site.
MIN_WIDTH_PIXELS = 2

PIXEL_ACRES = NLCD_PIXEL ** 2 / 4046.8564224   # 900 m2 = 0.222 acres
ACRES_PER_MW = (5, 7)   # rule of thumb for ground-mount solar


def load_layers(grid):
    """Every layer as arrays with the same pixels, plus the raster's position."""
    clip_path = get_nlcd_clip(grid)
    layers = {}
    with rasterio.open(clip_path) as src:
        layers["landcover"] = src.read(1)
        layers["transform"], layers["crs"] = src.transform, src.crs
        layers["nwi"] = get_nwi_codes(clip_path, src)
        padus = get_padus(clip_path, src.crs, src.bounds)
        gap = padus["GAP_Sts"].astype(int)
        layers["protected"] = burn(padus[gap.isin(EXCLUDED_GAP)
                                         | (padus["DesTp_Desc"] == FARM_EASEMENT)], src)
        layers["preserved_farm"] = burn(get_preserved_farms(src.crs), src)
        # GAP 3-4 land is allowed, but reported for each site as a warning.
        layers["any_protected"] = burn(padus, src)
        state = get_state_boundary(src.crs)
        layers["in_state"] = burn(state, src)

        # Part of the state the raster doesn't reach is land we never looked at.
        layers["state_gap"] = state.geometry.iloc[0].difference(shapely.box(*src.bounds))
        for name, path in [("slope", get_slope_raster(clip_path)),
                           ("flood", get_flood_raster(grid))]:
            with rasterio.open(path) as other:
                check_same_pixels(src, other, name)
                layers[name] = other.read(1)
                if name == "slope":   # its "no data" value (-9999) must not pass
                    layers[name][layers[name] == other.nodata] = np.nan
    if layers["nwi"].shape != layers["landcover"].shape:
        raise ValueError("Wetland raster doesn't line up with the NLCD clip")
    return layers


def check_same_pixels(a, b, name):
    """Raise unless pixel [r, c] is the same ground in both rasters."""
    # The files describe the same projection in different words, so compare
    # where the box lands on the map instead of comparing the CRS text.
    same_place = np.allclose(transform_bounds(a.crs, "EPSG:4326", *a.bounds),
                             transform_bounds(b.crs, "EPSG:4326", *b.bounds),
                             rtol=0, atol=1e-5)   # 1e-5 degrees = about 1 m
    if a.shape != b.shape or a.transform != b.transform or not same_place:
        raise ValueError(f"{name} raster doesn't line up with the NLCD clip")


def get_state_boundary(crs):
    """The state's outline (one row), cached in data/."""
    path = os.path.join(CACHE_DIR, f"state_{STATE_FIPS}_tl_2026.gpkg")
    if not os.path.exists(path):
        print("Downloading the state boundary (one-time, ~10 MB)...")
        states = gpd.read_file(STATE_SOURCE)
        state = states[states["STATEFP"] == STATE_FIPS]
        if len(state) != 1:
            raise RuntimeError(f"Expected 1 state for FIPS {STATE_FIPS}, got {len(state)}")
        state[["STATEFP", "NAME", "geometry"]].to_file(path)
    return gpd.read_file(path).to_crs(crs)


def get_preserved_farms(crs):
    """Land the state has restricted to farming, cached in data/."""
    path = os.path.join(CACHE_DIR, f"preserved_farms_{STATE_FIPS}_2025.gpkg")
    if not os.path.exists(path):
        print("Downloading state-preserved farms (one-time, ~5 MB)...")

        def query(**params):
            response = httpx.get(FARMS_URL, params={"where": "1=1", **params}, timeout=120)
            response.raise_for_status()
            result = response.json()
            if "error" in result:   # this server reports errors with status 200
                raise RuntimeError(f"Preserved farms query failed: {result['error']}")
            return result

        expected = query(returnCountOnly="true", f="json")["count"]
        features = query(outFields="PopupInfo", outSR=4326, f="geojson")["features"]
        # A missing farm would look like open land, so make sure we got them all.
        if len(features) != expected:
            raise RuntimeError(f"Preserved farms: got {len(features)} of {expected}")
        farms = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
        # The useful fields are buried in a small HTML table. "No" marks parts
        # left out of the restriction, such as house lots.
        found = [re.search(r"<td>Restricted</td>\s*<td>(.*?)</td>", html)
                 for html in farms["PopupInfo"]]
        farms["restricted"] = [match and match[1] for match in found]
        unexpected = set(farms["restricted"]) - {"Yes", "No", "<Null>"}
        if unexpected:
            raise RuntimeError(f"Unrecognized Restricted values: {unexpected}")
        farms.loc[farms["restricted"] == "Yes", ["restricted", "geometry"]].to_file(path)
    return gpd.read_file(path).to_crs(crs)


def passing_pixels(layers, max_slope, allow_a_zones=False):
    """True for every pixel that passes all the land rules. Not clipped to the
    state. Land with no flood map passes here; its sites are flagged later."""
    bad_flood = [FLOODWAY, COASTAL_V] + ([] if allow_a_zones else [ONE_PCT])
    return (np.isin(layers["landcover"], BUILDABLE_CLASSES)
            & (layers["slope"] <= max_slope)     # unknown (NaN) compares False
            & (layers["nwi"] == NWI_NONE)        # unmapped by NWI doesn't pass
            & ~layers["protected"]
            & ~layers["preserved_farm"]
            & ~np.isin(layers["flood"], bad_flood))


def label_sites(passing, connectivity=CONNECTIVITY, min_width=MIN_WIDTH_PIXELS):
    """Number the connected areas: 0 = not a site, 1..N = site number.

    With min_width=1 this is plain labeling: start at a passing pixel, spread to
    its passing neighbors until there are none left, give them all one number.

    With min_width=2, picture a 2 x 2 pixel square sliding over the passing
    land. Two places are one site only if the square can slide from one to the
    other. It can't fit through a one-pixel strip, so the strip splits them.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    neighbors = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    height, width = passing.shape
    w = min_width
    offsets = [(r, c) for r in range(w) for c in range(w)]

    # fits[r, c] = the square with its top-left corner at (r, c) is all passing.
    fits = np.ones((height - w + 1, width - w + 1), dtype=bool)
    for r, c in offsets:
        fits &= passing[r:height - w + 1 + r, c:width - w + 1 + c]
    squares, count = ndimage.label(fits, structure=neighbors)

    # Renumber by size, biggest = highest number, so that where two sites touch
    # the same pixel, "take the maximum" gives it to the bigger one.
    sizes = np.bincount(squares.ravel(), minlength=count + 1)
    sizes[0] = 0
    rank = np.empty(count + 1, dtype="int32")
    rank[np.argsort(sizes, kind="stable")] = np.arange(count + 1)
    rank[0] = 0
    squares = rank[squares]

    # Turn squares back into the pixels they cover.
    sites = np.zeros(passing.shape, dtype="int32")
    for r, c in offsets:
        part = sites[r:height - w + 1 + r, c:width - w + 1 + c]
        np.maximum(part, squares, out=part)

    # A site's ragged one-pixel edge is still usable land, so hand back passing
    # pixels that share an edge with a site. This never adds non-passing land,
    # and never merges two sites.
    for _ in range(w - 1):
        padded = np.pad(sites, 1)
        beside = np.maximum.reduce([padded[:-2, 1:-1], padded[2:, 1:-1],
                                    padded[1:-1, :-2], padded[1:-1, 2:]])
        sites = np.where(passing & (sites == 0), beside, sites)
    return sites


def keep_big_enough(sites, min_acres):
    """Drop sites under min_acres and renumber the rest 1..N."""
    acres = np.bincount(sites.ravel()) * PIXEL_ACRES
    keep = acres >= min_acres
    keep[0] = False
    new_number = np.where(keep, np.cumsum(keep), 0)
    return new_number[sites]


def remove_setbacks(passing, candidates, layers, min_acres):
    """Take the land near roads and buildings out of the sites.

    Removing land can only shrink or split a site, never create one, so roads and
    buildings are only looked up around the sites found without this rule."""
    if candidates.max() == 0:
        return candidates
    outlines = gpd.GeoSeries(site_polygons(candidates, layers["transform"]), crs=layers["crs"])
    roads, yards = setback_pixels(outlines, passing.shape, layers["transform"])
    return cut_out(passing, roads, yards, min_acres)


def cut_out(passing, roads, yards, min_acres):
    """Yards can split a site. Roads can't: they are cut out after the sites are
    numbered, so the land on both sides keeps one number."""
    sites = label_sites(passing & ~yards)
    return keep_big_enough(np.where(roads, 0, sites), min_acres)


def site_polygons(sites, transform, connectivity=CONNECTIVITY):
    """The outline of each site 1..N, in map meters."""
    parts = {}
    for geometry, number in shapes(sites.astype("int32"), mask=sites > 0,
                                   connectivity=connectivity, transform=transform):
        parts.setdefault(int(number), []).append(shapely.geometry.shape(geometry))
    return [shapely.union_all(parts[n]) for n in sorted(parts)]


def describe_sites(sites, layers, connectivity=CONNECTIVITY):
    """One row per site, with its outline. Pixel numbers become site facts."""
    count = int(sites.max())
    if count == 0:
        return gpd.GeoDataFrame({"acres": []}, geometry=[], crs=layers["crs"])
    rows, cols = np.nonzero(sites)
    number = sites[rows, cols] - 1
    pixels = np.bincount(number, minlength=count)

    def average(values):
        return np.bincount(number, weights=values[rows, cols], minlength=count) / pixels

    # Center = the site's own pixel closest to its average position. The plain
    # average can fall outside a curved site; this one can't.
    x = layers["transform"].c + (cols + 0.5) * NLCD_PIXEL
    y = layers["transform"].f - (rows + 0.5) * NLCD_PIXEL
    mean_x = np.bincount(number, weights=x) / pixels
    mean_y = np.bincount(number, weights=y) / pixels
    off_center = np.hypot(x - mean_x[number], y - mean_y[number])
    order = np.lexsort((x, y, off_center, number))   # ties always break the same way
    center = order[np.searchsorted(number[order], np.arange(count))]
    long, lat = Transformer.from_crs(layers["crs"], "EPSG:4326", always_xy=True).transform(
        x[center], y[center])

    acres = pixels * PIXEL_ACRES
    outlines = np.array(site_polygons(sites, layers["transform"], connectivity))
    circle = np.pi * shapely.minimum_bounding_radius(outlines) ** 2
    unmapped = average(layers["flood"] == UNMAPPED)
    return gpd.GeoDataFrame({
        "latitude": np.round(lat, 6),
        "longitude": np.round(long, 6),
        "acres": acres,
        "mw_low": acres / max(ACRES_PER_MW),
        "mw_high": acres / min(ACRES_PER_MW),
        "mean_slope": average(layers["slope"]),
        # Land cover mix: these add up to 1.
        **{f"{group}_fraction": average(np.isin(layers["landcover"], CLASS_GROUPS[group]))
           for group in BUILDABLE_GROUPS},
        "flood_unmapped_fraction": unmapped,
        # 1 = FEMA has no map for some of this site. Unknown, not safe.
        "flood_risk_unknown": (unmapped > 0).astype(int),
        # Land PAD-US lists but we don't exclude (GAP 3-4, unlabeled easements).
        "other_protected_fraction": average(layers["any_protected"]),
        # Share of the smallest circle around the site that the site fills.
        # Circle = 1, square = 0.64, long thin or scattered shapes = near 0.
        "compactness": shapely.area(outlines) / circle,
    }, geometry=outlines, crs=layers["crs"])


def add_grid_distance(df, grid, profile):
    """Distance from each site's EDGE to the grid, in km (0 = a line crosses it)."""
    data, (south, west, north, east) = get_osm_power(grid)
    lines, subs = parse_osm(data)
    outlines = df.geometry.to_numpy()
    # Past the download box's edge, a closer line could exist that we never
    # downloaded, so longer distances are unknown (see transmission.py).
    box_edge = to_albers(shapely.box(west, south, east, north).exterior)
    trust_m = shapely.distance(outlines, box_edge)

    def measure(features):
        meters, i = nearest(outlines, features)
        known = (i >= 0) & (meters <= trust_m)
        kv = features["kv"].to_numpy(dtype=float)[i] if len(features) else np.nan
        return np.where(known, meters / 1000, np.nan), np.where(known, kv, np.nan)

    if profile["grid_connection"] == "transmission":
        tx = lines[lines["kv"] >= TRANSMISSION_MIN_KV].reset_index(drop=True)
        df["dist_tx_km"], df["tx_voltage_kv"] = measure(tx)
    else:
        # This profile connects to distribution lines, which we have no data
        # for. Showing transmission distance here would look like an answer.
        df["dist_tx_km"], df["tx_voltage_kv"] = np.nan, np.nan
    # Same two definitions as the transmission table.
    df["dist_substation_km"], df["substation_voltage_kv"] = measure(
        subs[subs["kv"] >= TRANSMISSION_MIN_KV].reset_index(drop=True))
    df["dist_substation_any_km"], _ = measure(subs)
    return df


def add_energy_yield(df, db_path):
    """Yield at the nearest grid point, from the energy_yield table."""
    columns = ["tracking_kwh_per_kwdc", "fixed_kwh_per_kwdc"]
    conn = sqlite3.connect(db_path, timeout=60)
    exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'energy_yield'").fetchone()
    points = pd.read_sql("SELECT * FROM energy_yield", conn) if exists else None
    conn.close()
    if points is None or points.empty:
        print(f"No energy_yield table in {db_path}, so site yields are unknown (NULL)")
        df[columns] = np.nan
        return df
    points["geometry"] = [to_albers(shapely.Point(long, lat)) for lat, long
                          in zip(points["latitude"], points["longitude"])]
    centers = [to_albers(shapely.Point(long, lat)) for lat, long
               in zip(df["latitude"], df["longitude"])]
    _, i = nearest(np.array(centers), points)
    for column in columns:
        df[column] = points[column].to_numpy(dtype=float)[i]
    return df


def find_sites(layers, grid, profile_name, db_path):
    """All sites that meet a profile's rules, biggest first."""
    profile = PROJECT_PROFILES[profile_name]
    min_acres = profile["min_contiguous_acres"]
    passing = passing_pixels(layers, profile["max_slope_percent"]) & layers["in_state"]
    before = keep_big_enough(label_sites(passing, min_width=1), min_acres)
    candidates = keep_big_enough(label_sites(passing), min_acres)
    sites = remove_setbacks(passing, candidates, layers, min_acres)
    print(f"{profile_name}: {passing.sum() * PIXEL_ACRES:,.0f} acres pass every land rule")
    print(f"  areas of {min_acres}+ acres: {before.max()} before splitting thin strips, "
          f"{candidates.max()} after, {sites.max()} after road and building setbacks")

    df = describe_sites(sites, layers)
    if df.empty:
        return df
    df = add_energy_yield(add_grid_distance(df, grid, profile), db_path)
    if profile["grid_connection"] == "transmission":
        # The download box reaches past the limit on every side, so an unknown
        # distance here also means "too far", and fails.
        df = df[df["dist_tx_km"] <= profile["max_grid_distance_km"]]
        print(f"  {len(df)} of those are within {profile['max_grid_distance_km']} km "
              "of transmission")
    else:
        print("  distance to distribution lines is unknown, so no distance limit was applied")

    df.insert(0, "profile", profile_name)
    # The ID comes from the location, not the row order, so adding or losing
    # another site doesn't change it. 4 decimals = ~10 m, less than one pixel.
    df.insert(0, "site_id", [f"{profile_name}_{lat:.4f}_{long:.4f}" for lat, long
                             in zip(df["latitude"], df["longitude"])])
    df.insert(4, "grid_connection", profile["grid_connection"])
    return df.sort_values(["acres", "site_id"], ascending=[False, True], ignore_index=True)


def send_sites_to_db(grid, db_path="main.db", profile_name=PROJECT_SIZE, gpkg_path=None):
    gpkg_path = gpkg_path or os.path.join(CACHE_DIR, f"sites_{profile_name}.gpkg")
    layers = load_layers(grid)
    gap_km2 = layers["state_gap"].area / 1e6
    if gap_km2 > 0:
        print(f"Warning: the rasters miss {gap_km2:.1f} km2 of the state")
    df = find_sites(layers, grid, profile_name, db_path)

    conn = sqlite3.connect(db_path, timeout=60)
    exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'sites'").fetchone()
    if exists:
        # Replace only this profile's rows, so both profiles can sit side by side.
        conn.execute("DELETE FROM sites WHERE profile = ?", (profile_name,))
    if not df.empty:
        # pandas writes NaN as NULL, so missing data stays NULL, never 0.
        pd.DataFrame(df.drop(columns="geometry")).to_sql(
            name="sites", con=conn, if_exists="append", index=False)
    conn.commit()
    if exists or not df.empty:
        print(pd.read_sql(
            "SELECT profile, COUNT(*) AS sites, ROUND(SUM(acres)) AS total_acres, "
            "ROUND(MAX(acres)) AS largest, SUM(flood_risk_unknown) AS flood_unknown "
            "FROM sites GROUP BY profile", conn).to_string(index=False))
    conn.close()

    if os.path.exists(gpkg_path):
        os.remove(gpkg_path)   # never leave an older run's outlines behind
    if not df.empty:
        df.to_file(gpkg_path, layer="sites")
    return df


def check_labeling():
    """Small made-up maps where the right answer is obvious."""
    def grid_of(text):
        return np.array([[ch == "#" for ch in line] for line in text.split()])

    def sizes(passing, **options):
        return sorted(np.bincount(label_sites(passing, **options).ravel())[1:].tolist())

    corner = grid_of("""###...
                        ###...
                        ...###
                        ...###""")
    assert sizes(corner, connectivity=4, min_width=1) == [6, 6]
    assert sizes(corner, connectivity=8, min_width=1) == [12]
    assert sizes(corner) == [6, 6]

    bridge = grid_of("""###...###
                        #########
                        ###...###""")
    assert sizes(bridge, min_width=1) == [21]   # one site through the strip
    # Split in two. Each side gets back the strip pixel it touches; the middle
    # one belongs to neither.
    assert sizes(bridge) == [10, 10]

    wide_bridge = grid_of("""###...###
                             #########
                             #########""")
    assert sizes(wide_bridge) == [24]   # two pixels wide holds together

    # 100 acres = 449.7 pixels, so 449 is just under and 450 just over.
    patch = np.zeros((40, 40), dtype=bool)
    patch[5:20, 5:35] = True   # 15 x 30 = 450
    assert keep_big_enough(label_sites(patch), 100).max() == 1
    patch[5, 5] = False        # 449
    assert keep_big_enough(label_sites(patch), 100).max() == 0

    # A strip down the middle of a 20 x 40 field: a road keeps one site and loses
    # the strip, and a row of yards leaves two sites.
    field, strip = np.ones((20, 40), dtype=bool), np.zeros((20, 40), dtype=bool)
    strip[:, 20] = True
    nothing = np.zeros_like(strip)
    road = cut_out(field, strip, nothing, 50)
    assert road.max() == 1 and (road > 0).sum() == 780
    assert cut_out(field, nothing, strip, 50).max() == 2
    print("Labeling checks passed: corner contact, thin strip, minimum size, setbacks")


if __name__ == "__main__":
    from grid_calculation import build_grid
    check_labeling()
    # The whole state, because sites can cross cell edges. Writes to separate
    # files, so a test run never replaces real data in main.db.
    result = send_sites_to_db(build_grid(), db_path="test.db",
                              gpkg_path=os.path.join(CACHE_DIR, "sites_test.gpkg"))
    print(result.drop(columns="geometry").head(10).round(3).T.to_string())
