import json
import os
import sqlite3
import httpx
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from land_cover import cell_polygon, HALF_CELL

# --- Data source -------------------------------------------------------------
# OpenStreetMap (OSM), through the Overpass API. Chosen over HIFLD because:
#  - HIFLD Open was retired in 2025. A copy of its transmission layer is still
#    served on ArcGIS Online, but it was last edited in Sept 2023, has no
#    69 kV lines in our area, and has no substations at all.
#  - OSM is current (edited daily), covers NY/MA/RI too, and New England's
#    grid is well mapped: ~94% of power ways near CT carry a voltage tag.
# Caveat: OSM is volunteer-mapped. Lines can be missing or mis-tagged, and
# voltage tags are typed by hand. Good for screening, not for engineering.
# License: ODbL. Credit "(c) OpenStreetMap contributors" anywhere we show it.
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
# Overpass rejects requests with no User-Agent (HTTP 406), so send one.
HEADERS = {"User-Agent": "SolarScout/0.1 (solar siting research script)"}
CACHE_DIR = "data"

# Download lines this far past the outermost cell edges, so a cell on the
# state line can find a NY/MA/RI line across it. 0.3 deg is ~25-33 km.
BUFFER_DEG = 0.3

# Distances must be measured in meters, so we project lon/lat into
# EPSG:5070 (CONUS Albers Equal Area, the same CRS NLCD uses). Within CT its
# distance error is well under 1%.
TO_ALBERS = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)

# --- Voltage classes (kV) -----------------------------------------------------
# Below 69 kV is distribution (poles along roads) and doesn't count as
# transmission. Upper bounds are exclusive.
VOLTAGE_CLASSES = [
    ("69-114", 69, 115),
    ("115-229", 115, 230),
    ("230-344", 230, 345),
    ("345+", 345, float("inf")),
]
TRANSMISSION_MIN_KV = 69


def parse_voltage_kv(tag):
    """OSM voltage tag -> highest voltage in kV, or None if unknown.
    Tags are in volts; lines carrying several circuits list them with ';'
    (e.g. "345000;115000"). We keep the highest, since that's what a
    project could connect to."""
    if not tag:
        return None
    volts = []
    for part in tag.split(";"):
        try:
            volts.append(float(part.strip()))
        except ValueError:
            pass   # e.g. "medium" or "high": not a number, ignore
    volts = [v for v in volts if v > 0]   # "0" is a mapping error, not data
    return max(volts) / 1000 if volts else None


def voltage_class(kv):
    if kv is None:
        return "unknown"
    if kv < TRANSMISSION_MIN_KV:
        return "distribution"
    for name, low, high in VOLTAGE_CLASSES:
        if low <= kv < high:
            return name


def get_osm_power(grid):
    """Return OSM power lines and substations covering the grid plus a buffer,
    downloading from Overpass the first time and caching the JSON in data/."""
    lats = [lat for lat, _ in grid]
    longs = [long for _, long in grid]
    pad = HALF_CELL + BUFFER_DEG
    bbox = (round(min(lats) - pad, 2), round(min(longs) - pad, 2),
            round(max(lats) + pad, 2), round(max(longs) + pad, 2))
    south, west, north, east = bbox

    # Reuse any cached download whose box covers this one.
    os.makedirs(CACHE_DIR, exist_ok=True)
    for file in os.listdir(CACHE_DIR):
        if file.startswith("osm_power_") and file.endswith(".json"):
            s, w, n, e = map(float, file[len("osm_power_"):-len(".json")].split("_"))
            if s <= south and w <= west and n >= north and e >= east:
                with open(os.path.join(CACHE_DIR, file), encoding="utf-8") as f:
                    return json.load(f), (s, w, n, e)

    # Overpass QL: every power line/cable way (with its full geometry) and
    # every substation (as a single center point) inside the box.
    query = f"""
    [out:json][timeout:240][bbox:{south},{west},{north},{east}];
    way["power"~"^(line|cable)$"];
    out tags geom;
    nwr["power"="substation"];
    out tags center;
    """
    print("Downloading OSM power data from Overpass (one-time)...")
    response = httpx.post(OVERPASS_URL, data={"data": query},
                          headers=HEADERS, timeout=300)
    response.raise_for_status()
    data = response.json()
    name = f"osm_power_{south}_{west}_{north}_{east}.json"
    with open(os.path.join(CACHE_DIR, name), "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data, bbox


def to_albers(geom):
    """Reproject a shapely geometry from lon/lat to Albers meters."""
    return shapely.transform(geom, TO_ALBERS.transform, interleaved=False)


def parse_osm(data):
    """Split the Overpass response into line and substation tables, with
    geometries already projected to Albers."""
    lines, substations = [], []
    for el in data["elements"]:
        tags = el.get("tags", {})
        if tags.get("power") in ("line", "cable") and "geometry" in el:
            # Skip lines a solar farm can't tap into:
            #  - underwater cables (e.g. the cables across Long Island Sound)
            #  - DC lines (frequency=0): connecting needs a converter station
            if tags.get("location") == "underwater" or tags.get("frequency") == "0":
                continue
            coords = [(p["lon"], p["lat"]) for p in el["geometry"]]
            if len(coords) < 2:
                continue
            kv = parse_voltage_kv(tags.get("voltage"))
            lines.append({"geometry": to_albers(shapely.LineString(coords)),
                          "kv": kv, "class": voltage_class(kv)})
        elif tags.get("power") == "substation":
            # Railway (traction) substations feed trains, not the grid.
            if tags.get("substation") == "traction":
                continue
            center = el.get("center") or {"lon": el.get("lon"), "lat": el.get("lat")}
            if center["lon"] is None:
                continue
            kv = parse_voltage_kv(tags.get("voltage"))
            substations.append({
                "geometry": to_albers(shapely.Point(center["lon"], center["lat"])),
                "kv": kv})
    return pd.DataFrame(lines), pd.DataFrame(substations)


def nearest(points, features):
    """Distance (m) from each point to the nearest feature, and that
    feature's row index. Uses an STRtree spatial index, so each lookup only
    checks the few features in nearby boxes instead of all of them."""
    if len(features) == 0:
        return np.full(len(points), np.nan), np.full(len(points), -1)
    tree = shapely.STRtree(features["geometry"].to_numpy())
    # all_matches=False: one result per point, even if two lines tie.
    (point_idx, feature_idx), dist = tree.query_nearest(
        points, return_distance=True, all_matches=False)
    out_dist = np.full(len(points), np.nan)
    out_idx = np.full(len(points), -1)
    out_dist[point_idx] = dist
    out_idx[point_idx] = feature_idx
    return out_dist, out_idx


def transmission_access(grid):
    """For each grid cell: distances to the grid and transmission length.
    Returns a DataFrame with one row per grid point."""
    data, bbox = get_osm_power(grid)
    lines, subs = parse_osm(data)

    tx = lines[lines["kv"] >= TRANSMISSION_MIN_KV].reset_index(drop=True)
    tx_115 = lines[lines["kv"] >= 115].reset_index(drop=True)
    tx_345 = lines[lines["kv"] >= 345].reset_index(drop=True)
    unknown = lines[lines["kv"].isna()].reset_index(drop=True)
    subs_tx = subs[subs["kv"] >= TRANSMISSION_MIN_KV].reset_index(drop=True)

    points = np.array([to_albers(shapely.Point(long, lat)) for lat, long in grid])
    cells = np.array([to_albers(shapely.geometry.shape(cell_polygon(lat, long)))
                      for lat, long in grid])

    # A nearest line farther away than the edge of the download box might
    # not be the true nearest (a closer one could sit just outside the box).
    # Those distances are unknown -> NULL.
    south, west, north, east = bbox
    box_edge = to_albers(shapely.box(west, south, east, north).exterior)
    trust_m = shapely.distance(points, box_edge)

    def km(dist_m):
        return np.where(dist_m <= trust_m, dist_m / 1000, np.nan)

    d_tx, i_tx = nearest(points, tx)
    d_115, _ = nearest(points, tx_115)
    d_345, _ = nearest(points, tx_345)
    d_unk, _ = nearest(points, unknown)
    d_sub, i_sub = nearest(points, subs_tx)
    d_sub_any, _ = nearest(points, subs)

    # Total >=69 kV line length inside each cell. The spatial index first
    # finds which lines' boxes touch which cells, then we clip exactly.
    tree = shapely.STRtree(tx["geometry"].to_numpy())
    cell_idx, line_idx = tree.query(cells, predicate="intersects")
    pieces = shapely.intersection(cells[cell_idx], tx["geometry"].to_numpy()[line_idx])
    length_m = np.bincount(cell_idx, weights=shapely.length(pieces),
                           minlength=len(grid))

    df = pd.DataFrame({
        "latitude": [lat for lat, _ in grid],
        "longitude": [long for _, long in grid],
        "dist_tx_km": km(d_tx),
        "tx_voltage_kv": np.where(i_tx >= 0, tx["kv"].to_numpy()[i_tx], np.nan),
        "dist_tx_115_km": km(d_115),
        "dist_tx_345_km": km(d_345),
        "dist_substation_km": km(d_sub),   # substations tagged >= 69 kV
        "substation_voltage_kv": np.where(i_sub >= 0, subs_tx["kv"].to_numpy()[i_sub], np.nan),
        "dist_substation_any_km": km(d_sub_any),   # incl. unknown/low voltage
        "dist_unknown_voltage_line_km": km(d_unk),
        # 0 here is a real zero (no lines in the cell), not missing data.
        "tx_length_km": length_m / 1000,
    })
    # Voltage of a nearest line we didn't trust is unknown too.
    df.loc[df["dist_tx_km"].isna(), "tx_voltage_kv"] = np.nan
    df.loc[df["dist_substation_km"].isna(), "substation_voltage_kv"] = np.nan
    df["tx_class"] = [voltage_class(kv) if not np.isnan(kv) else None
                      for kv in df["tx_voltage_kv"]]
    return df, lines


def describe_lines(lines):
    """How complete the voltage tags are, by line length."""
    length = lines["geometry"].apply(shapely.length) / 1000
    summary = length.groupby(lines["class"]).agg(["count", "sum"]).round(1)
    summary.columns = ["ways", "km"]
    summary["share_of_km"] = (summary["km"] / summary["km"].sum()).round(3)
    return summary


def send_transmission_to_db(grid, db_path="main.db"):
    df, lines = transmission_access(grid)
    print("OSM lines in the download box, by voltage class:")
    print(describe_lines(lines))

    conn = sqlite3.connect(db_path)
    # pandas writes NaN as NULL, so missing data stays NULL, never 0.
    df.to_sql(name="transmission", con=conn, if_exists="replace", index=False)
    print(pd.read_sql(
        "SELECT COUNT(*) AS points, SUM(dist_tx_km IS NULL) AS null_tx, "
        "ROUND(AVG(dist_tx_km), 2) AS avg_tx_km, "
        "ROUND(MAX(dist_tx_km), 2) AS max_tx_km, "
        "SUM(dist_tx_km <= 10) AS within_10km FROM transmission", conn))
    conn.close()


if __name__ == "__main__":
    test_grid = [
        (41.683333, -72.921444),   # Bristol area: inland, near Southington 345 kV
        (40.983333, -73.521444),   # southwest corner: Long Island Sound
        (41.883333, -73.321444),   # northwest hills, near Cornwall: sparse grid
    ]
    # Write to a separate file so a test run never replaces real data in main.db
    send_transmission_to_db(test_grid, db_path="test.db")
    conn = sqlite3.connect("test.db")
    print(pd.read_sql("SELECT * FROM transmission", conn).round(2).to_string())
    conn.close()
