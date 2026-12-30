import os
import sqlite3
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from config import PROJECT_PROFILES, PROJECT_SIZE
from land_cover import CACHE_DIR
from scoring import WEIGHTS, rank, replace_profile_rows, total_score, variable_scores
from transmission import (TO_ALBERS, TRANSMISSION_MIN_KV, get_osm_power, nearest, parse_osm,
                          to_albers)

# What this step does: find the nearest power line each site could realistically
# connect to. The sites table has the nearest line of ANY voltage, and for some
# sites that is a 345 kV line, which needs a costly substation. This table puts
# the two distances side by side. It only reports facts: no score uses it yet.

# --- Which lines count as usable ----------------------------------------------
# Both ends are included. These are OUR ESTIMATE for projects of about 15-100 MW,
# not a rule: below 69 kV is mostly local wiring, and above 230 kV the substation
# usually costs too much. The utility's own study decides what is possible.
USABLE_MIN_KV = 69
USABLE_MAX_KV = 230

# --- How the unclear cases are treated ------------------------------------------
#  - Several voltages ("345000;115000" = two circuits on the same towers): usable
#    if ANY of them is in range, and we report the highest one in range. The
#    transmission layer keeps only the highest, so it calls that line 345 kV.
#    Substations work the same way, because they often join two voltages.
#  - Unknown voltage: never treated as usable. We count the ones closer than the
#    nearest usable line, because any of them could be a better answer.
#  - Underwater cables and DC lines: left out by parse_osm, as in transmission.py.
#  - Underground cables: included, but tapping one costs more than an overhead line.
#  - Lines across the state border: included. The download reaches 0.3 degrees
#    (~25-33 km) past the grid. A nearest line farther away than the edge of the
#    download is unknown (NULL), since a closer one could sit just outside it.
#  - Ties: if several lines cross a site, all are 0 km away and one is picked, so
#    "115 kV at 0 km" doesn't mean there is no 345 kV line there too.
# Not covered: whether a line has room for more power, or who owns the land between.


def usable_kv(tag):
    """Highest voltage in a tag that is in the usable range, or None."""
    volts = pd.to_numeric(pd.Series((tag or "").split(";")), errors="coerce") / 1000
    volts = volts[volts.between(USABLE_MIN_KV, USABLE_MAX_KV)]
    return None if volts.empty else volts.max()


def keep_usable(data):
    """The same OSM data with only usable lines and substations, each tagged with
    its usable voltage. parse_osm can then read it like the original."""
    kept = []
    for element in data["elements"]:
        tags = element.get("tags", {})
        kv = usable_kv(tags.get("voltage"))
        if kv is not None:
            kept.append({**element, "tags": {**tags, "voltage": str(kv * 1000)}})
    return {"elements": kept}


def find_usable_lines(outlines, data, bbox):
    """One row per site. Distances run from the site's EDGE (0 = it crosses it)."""
    shapes = outlines.geometry.to_numpy()
    south, west, north, east = bbox
    trust_m = shapely.distance(shapes, to_albers(shapely.box(west, south, east, north).exterior))

    def measure(features):
        meters, i = nearest(shapes, features)
        known = (i >= 0) & (meters <= trust_m)
        kv = features["kv"].to_numpy(dtype=float)[i] if len(features) else np.nan
        return np.where(known, meters / 1000, np.nan), np.where(known, kv, np.nan)

    lines, _ = parse_osm(data)
    usable_lines, usable_subs = parse_osm(keep_usable(data))
    df = pd.DataFrame({"site_id": outlines["site_id"].to_numpy()})
    df["dist_usable_line_km"], df["usable_line_kv"] = measure(usable_lines)
    df["dist_usable_substation_km"], df["usable_substation_kv"] = measure(usable_subs)
    # Same definition as dist_tx_km in the sites table.
    df["dist_any_line_km"], df["any_line_kv"] = measure(
        lines[lines["kv"] >= TRANSMISSION_MIN_KV].reset_index(drop=True))

    unknown = lines.loc[lines["kv"].isna(), "geometry"].to_numpy()
    # No usable line found: count everything inside the area we can trust.
    limit_m = (df["dist_usable_line_km"] * 1000).fillna(pd.Series(trust_m))
    df["unknown_lines_closer"] = [int((shapely.distance(unknown, shape) < limit).sum())
                                  for shape, limit in zip(shapes, limit_m)]
    return df


def count_mismatches(df, sites):
    """How many sites have a different any-voltage line here than in the sites table."""
    both = df.merge(sites, on="site_id")
    same = (np.isclose(both["dist_any_line_km"], both["dist_tx_km"].astype(float),
                       rtol=0, atol=0.001, equal_nan=True)   # 0.001 km = 1 m
            & np.isclose(both["any_line_kv"], both["tx_voltage_kv"].astype(float), equal_nan=True))
    return int((~same).sum())


def send_usable_lines_to_db(grid, db_path="main.db", profile_name=PROJECT_SIZE, gpkg_path=None,
                            sites_db_path=None):
    """Write the site_usable_lines table. sites_db_path lets a test read real
    sites but write somewhere else."""
    if PROJECT_PROFILES[profile_name]["grid_connection"] != "transmission":
        print(f"{profile_name} sites connect to local lines, which we have no data for. Skipped.")
        return None
    gpkg_path = gpkg_path or os.path.join(CACHE_DIR, f"sites_{profile_name}.gpkg")
    conn = sqlite3.connect(sites_db_path or db_path, timeout=60)
    sites = pd.read_sql("SELECT site_id, dist_tx_km, tx_voltage_kv FROM sites WHERE profile = ?",
                        conn, params=(profile_name,))
    conn.close()
    if sites.empty:
        raise ValueError(f"No {profile_name} sites found. Run contiguity.py's step first.")
    outlines = gpd.read_file(gpkg_path)
    if set(sites["site_id"]) != set(outlines["site_id"]):
        raise RuntimeError("The sites table and the outlines file list different sites. "
                           "Run contiguity.py's step again.")
    # The same map projection to_albers uses for the lines.
    df = find_usable_lines(outlines.to_crs("EPSG:5070"), *get_osm_power(grid))
    df.insert(1, "profile", profile_name)
    different = count_mismatches(df, sites)
    if different:
        print(f"Warning: {different} sites have a different nearest line in the sites table. "
              "The power data is probably newer than the sites. Run contiguity.py's step again.")

    conn = sqlite3.connect(db_path, timeout=60)
    replace_profile_rows(df, "site_usable_lines", conn, profile_name)
    conn.commit()
    conn.close()
    farther = df["dist_usable_line_km"] > df["dist_any_line_km"]
    print(f"{profile_name}: the nearest line is not usable for {farther.sum()} of {len(df)} sites, "
          f"and {df['dist_usable_line_km'].isna().sum()} have no known usable line")
    return df


def compare_rankings(df, sites, profile_name=PROJECT_SIZE):
    """What the ranking would be if the grid score used the usable line instead.
    Only for looking at: nothing is saved."""
    sites = sites.merge(df.drop(columns="profile"), on="site_id")
    profile = PROJECT_PROFILES[profile_name]
    now = total_score(variable_scores(sites, profile), WEIGHTS)
    then = total_score(variable_scores(
        sites.assign(dist_tx_km=sites["dist_usable_line_km"]), profile), WEIGHTS)
    result = sites[["site_id", "any_line_kv", "dist_any_line_km", "usable_line_kv",
                    "dist_usable_line_km", "dist_usable_substation_km", "usable_substation_kv",
                    "unknown_lines_closer"]].copy()
    result["score_now"], result["score_usable"] = now, then
    result["rank_now"], result["rank_usable"] = rank(now), rank(then)
    return result.sort_values("rank_now", ignore_index=True)


def check_usable_lines():
    """Made-up lines with known answers, around a site 1 km wide."""
    assert usable_kv("345000;115000") == 115 and usable_kv("115000;69000") == 115
    assert usable_kv("69000") == 69 and usable_kv("230000") == 230   # both ends count
    assert usable_kv("345000") is None and usable_kv("34500") is None
    assert usable_kv(None) is None and usable_kv("medium") is None and usable_kv("0") is None

    # Lines are built in map meters, then turned into the lon/lat that OSM uses.
    x0, y0 = TO_ALBERS.transform(-72.7, 41.6)

    def lonlat(x, y):
        lon, lat = TO_ALBERS.transform(x0 + x, y0 + y, direction="INVERSE")
        return {"lon": lon, "lat": lat}

    def power_line(meters_east, voltage=None, **tags):
        """A north-south line this far east of the site's edge."""
        if voltage:
            tags["voltage"] = voltage
        x = 1000 + meters_east
        return {"tags": {"power": "line", **tags}, "geometry": [lonlat(x, -5000), lonlat(x, 5000)]}

    def substation(meters_east, voltage):
        return {"tags": {"power": "substation", "voltage": voltage},
                **lonlat(1000 + meters_east, 500)}

    site = gpd.GeoDataFrame({"site_id": ["a"]}, crs="EPSG:5070",
                            geometry=[shapely.box(x0, y0, x0 + 1000, y0 + 1000)])

    def answer(*elements, bbox=(41, -73.5, 42.2, -71.9)):
        return find_usable_lines(site, {"elements": list(elements)}, bbox).iloc[0]

    # Everything nearer than the 115 kV line is ruled out for a different reason.
    found = answer(power_line(500), power_line(1000, "345000"), power_line(1500, "23000"),
                   power_line(1600, "138000", location="underwater"),
                   power_line(1700, "150000", frequency="0"),
                   power_line(3000, "115000"), power_line(4000), power_line(5000, "69000"),
                   substation(2000, "345000"), substation(6000, "345000;115000"))
    assert np.isclose(found.dist_any_line_km, 1, atol=1e-3) and found.any_line_kv == 345
    assert np.isclose(found.dist_usable_line_km, 3, atol=1e-3) and found.usable_line_kv == 115
    assert np.isclose(found.dist_usable_substation_km, 6, atol=1e-3)
    assert found.usable_substation_kv == 115
    assert found.unknown_lines_closer == 1   # the one at 4 km doesn't matter

    shared = answer(power_line(1000, "345000;115000"))   # two circuits, same towers
    assert shared.any_line_kv == 345 and shared.usable_line_kv == 115
    assert shared.dist_any_line_km == shared.dist_usable_line_km
    assert answer(power_line(-500, "69000")).dist_usable_line_km == 0   # crosses the site

    missing = answer(power_line(1000, "345000"))
    assert np.isnan(missing.dist_usable_line_km) and np.isnan(missing.usable_line_kv)
    # A download that ends ~8 km away can't vouch for a line 30 km away.
    small_box = (41.5, -72.8, 41.7, -72.6)
    assert np.isnan(answer(power_line(30000, "115000"), bbox=small_box).dist_usable_line_km)
    print("Usable line checks passed: voltage range, shared towers, unknown voltage, "
          "underwater and DC, download edge")


if __name__ == "__main__":
    from grid_calculation import build_grid
    check_usable_lines()
    # Reads the real sites, but writes to a separate file, so a test run never
    # replaces real data in main.db
    result = send_usable_lines_to_db(build_grid(), db_path="test.db", sites_db_path="main.db")
    conn = sqlite3.connect("main.db")
    real_sites = pd.read_sql("SELECT * FROM sites WHERE profile = ?", conn, params=(PROJECT_SIZE,))
    conn.close()
    print(f"Sites whose any-voltage line differs from the sites table: "
          f"{count_mismatches(result, real_sites)}")
    print(compare_rankings(result, real_sites).round(2).to_string(index=False))
