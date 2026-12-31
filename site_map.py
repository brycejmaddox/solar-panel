import json
import os
import sqlite3
from datetime import date
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from config import PROJECT_PROFILES, PROJECT_SIZE
from contiguity import ACRES_PER_MW
from grid_calculation import build_grid
from land_cover import CACHE_DIR
from scoring import (ENERGY_RANGE, GRID_BEST_KM, HABITAT_NOTES, LABELS, LAND_VALUES, PAUSE_ENDS,
                     SIZE_BEST_MULTIPLE, SLOPE_BEST_PERCENT, WEIGHTS)
from site_towns import PAUSED_TOWNS, get_towns
from transmission import (TO_ALBERS, TRANSMISSION_MIN_KV, VOLTAGE_CLASSES, get_osm_power,
                          parse_osm)
from usable_lines import USABLE_MAX_KV, USABLE_MIN_KV

# What this step does: read the finished scores and outlines, turn them into
# GeoJSON (plain text that describes shapes on a map), and paste that into
# site_map_template.html. The result is one web page you open by double-clicking.
# It only reads. Scores, ranks and warnings are shown exactly as stored.
#
# The template draws the map with Leaflet 1.9.4: the smallest library that does
# everything we need, and one page of our own code is easier to follow than what
# folium would generate. Leaflet and the background pictures load from the
# internet; the sites, list and details are inside the file and work offline.

TEMPLATE = Path(__file__).with_name("site_map_template.html")
DATA_MARKER = "__SOLARSCOUT_DATA__"   # the template has this once; data replaces it

# --- Score colors ------------------------------------------------------------
# (lowest score, color). Fixed steps, so a color means the same on every map.
SCORE_COLORS = [(80, "#f7e34b"), (70, "#fb9f3a"), (60, "#e5647a"), (50, "#b33fa6"), (0, "#6a3fc4")]

# --- Background pictures -----------------------------------------------------
# None of these need an API key. OpenStreetMap's own tiles are left out on
# purpose: their rules require a "Referer", which a page opened from a file
# can't send. Esri's are left out because their terms for use without an account
# are unclear.
#  - USGS: public domain, whole US, but blurry when zoomed in past level 16.
#  - CT ECO (UConn and CT DEEP): Connecticut only, much sharper. They publish the
#    addresses for map software to use, but state no license, so ask them before
#    using this map commercially. Another state needs its own source here.
# "tiles" are ready-made picture squares; "image_server" draws each on request,
# so it is slower. Past max_native_zoom a picture is stretched, not reloaded. The
# 2025 photo stops at 16 because its server sends a checkerboard beyond that.
USGS = "https://basemap.nationalmap.gov/arcgis/rest/services"
CTECO = "https://cteco.uconn.edu/ctraster/rest/services/images"
BACKGROUNDS = [
    {"name": "Aerial photo, spring 2023 (sharpest)", "kind": "tiles",
     "url": f"{CTECO}/Ortho_2023_tiled/ImageServer/tile/{{z}}/{{y}}/{{x}}",
     "max_native_zoom": 20, "credit": "2023 aerial photo: CT ECO (UConn, CT DEEP)"},
    {"name": "Aerial photo, 2025 (newest)", "kind": "image_server",
     "url": f"{CTECO}/NAIP_2025/ImageServer/exportImage",
     "max_native_zoom": 16, "credit": "2025 aerial photo: USDA NAIP, served by CT ECO"},
    {"name": "Aerial photo, USGS", "kind": "usgs", "url": None},
    {"name": "Streets", "kind": "streets", "url": f"{USGS}/USGSTopo/MapServer/tile/{{z}}/{{y}}/{{x}}",
     "max_native_zoom": 16, "credit": "USGS The National Map"},
]
# Drawn when zoomed far out, and under the CT ECO photos where they have a gap.
USGS_PHOTO = {"url": f"{USGS}/USGSImageryOnly/MapServer/tile/{{z}}/{{y}}/{{x}}",
              "max_native_zoom": 16, "credit": "USGS The National Map"}

# --- Optional layers ---------------------------------------------------------
# Lines this far outside the sites' area are cut off. A site can use a line
# across the state border, so this has to be more than the site rules' limit.
POWER_MARGIN_KM = 15
SIMPLIFY_M = 10          # power lines and towns only, never the site outlines


def missing_to_none(value):
    """JSON has no NaN, so missing numbers become null."""
    return None if pd.isna(value) else value


def read_scores(db_path, profile_name):
    """The ranking and its details. mode=ro opens the database read-only."""
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
    try:
        scores = pd.read_sql("SELECT * FROM site_scores WHERE profile = ? ORDER BY rank IS NULL, "
                             "rank, site_id", conn, params=(profile_name,))
        details = pd.read_sql("SELECT * FROM site_score_details WHERE profile = ?", conn,
                              params=(profile_name,))
    finally:
        conn.close()
    if scores.empty:
        raise ValueError(f"No {profile_name} scores found. Run scoring.py's step first.")
    return scores, details


def check_same_sites(scores, details, outlines):
    """Raise unless all three inputs describe the same sites, once each."""
    for name, table in [("site_scores", scores), ("The outlines file", outlines)]:
        if table["site_id"].duplicated().any():
            raise RuntimeError(f"{name} lists a site more than once")
    scored, drawn = set(scores["site_id"]), set(outlines["site_id"])
    if scored != drawn:
        raise RuntimeError(
            "The scores and the outlines file list different sites "
            f"({len(scored - drawn)} only scored, {len(drawn - scored)} only outlined). "
            "Run contiguity.py's step again, then site_towns.py's and scoring.py's.")
    expected = {(site, variable) for site in scored for variable in WEIGHTS}
    found = list(zip(details["site_id"], details["variable"]))
    if len(found) != len(expected) or set(found) != expected:
        raise RuntimeError("site_score_details doesn't have one row per site and variable. "
                           "Run scoring.py's step again.")


def split_warnings(site):
    """scoring.py stores the warnings as one text joined by '; '."""
    found = site.warnings.split("; ") if site.warnings else []
    if len(found) != site.warning_count:
        raise RuntimeError(f"{site.site_id}: {site.warning_count} warnings counted, "
                           f"{len(found)} found in the text")
    return found


def how_scored(profile):
    """One sentence per variable, built from the settings in scoring.py."""
    small = profile["min_contiguous_acres"]
    land = ", ".join(f"{kind.replace('_', ' or ').replace('agriculture', 'farmland')} {value:.0%}"
                     for kind, value in LAND_VALUES.items())
    return {
        "grid": f"Full points within {GRID_BEST_KM} km of a usable power line "
                f"({USABLE_MIN_KV}-{USABLE_MAX_KV} kV), "
                f"none at {profile['max_grid_distance_km']} km.",
        "size": f"No points at {small} acres, full points from {SIZE_BEST_MULTIPLE * small}. "
                f"Assumes {ACRES_PER_MW[0]}-{ACRES_PER_MW[1]} acres per MW.",
        "slope": f"Full points at {SLOPE_BEST_PERCENT}% or flatter, "
                 f"none at {profile['max_slope_percent']}%.",
        "shape": "Full points for a square. Long, thin or scattered sites get fewer.",
        "land": f"Share of the points by land type: {land}.",
        "energy": f"No points at {ENERGY_RANGE[0]:,} kWh, full points at {ENERGY_RANGE[1]:,}, "
                  "roughly the US range.",
    }


def to_geojson(geometry, properties):
    """One GeoJSON feature. 6 decimals of a degree is about 10 cm."""
    rounded = shapely.transform(geometry, lambda xy: np.round(xy, 6))
    return {"type": "Feature", "properties": properties,
            "geometry": shapely.geometry.mapping(rounded)}


def site_features(scores, details, outlines):
    """One feature per site, best rank first, carrying everything the page shows."""
    shapes = outlines.to_crs("EPSG:4326").set_index("site_id").geometry
    rows = {key: row for key, row in
            zip(zip(details["site_id"], details["variable"]), details.itertuples())}
    features = []
    for site in scores.itertuples():
        variables = []
        for name in WEIGHTS:
            row = rows[site.site_id, name]
            variables.append({"name": name, "explanation": row.explanation, "weight": row.weight,
                              **{key: missing_to_none(getattr(row, key)) for key in
                                 ["variable_score", "variable_rank", "points"]}})
        features.append(to_geojson(shapes[site.site_id], {
            "id": site.site_id, "town": missing_to_none(site.town) or "Town unknown",
            "rank": missing_to_none(site.rank), "score": missing_to_none(site.score),
            "acres": site.acres, "latitude": site.latitude, "longitude": site.longitude,
            "warnings": split_warnings(site),
            "soil": missing_to_none(site.soil_note) or "farmland soil unknown",
            "habitat": missing_to_none(site.habitat_note) or HABITAT_NOTES["not checked"],
            "variables": variables}))
    return features


def power_features(outlines):
    """Transmission lines grouped by voltage, and substations, near the sites."""
    data, _ = get_osm_power(build_grid())
    lines, substations = parse_osm(data)
    # parse_osm works in Albers meters, so clipping and simplifying do too.
    area = shapely.box(*outlines.to_crs(TO_ALBERS.target_crs).total_bounds).buffer(
        POWER_MARGIN_KM * 1000)

    def flat(geometry):   # meters back to longitude and latitude
        return shapely.transform(
            geometry, lambda x, y: TO_ALBERS.transform(x, y, direction="INVERSE"),
            interleaved=False)

    def class_number(kv):
        return next(i for i, (_, low, high) in enumerate(VOLTAGE_CLASSES) if low <= kv < high)

    line_features = []
    for kv, group in lines[lines["kv"] >= TRANSMISSION_MIN_KV].groupby("kv"):
        joined = shapely.line_merge(shapely.union_all(group["geometry"].to_numpy()))
        near = shapely.simplify(shapely.intersection(joined, area), SIMPLIFY_M)
        if not near.is_empty:
            line_features.append(to_geojson(flat(near), {"kv": kv, "class": class_number(kv)}))
    known = substations[substations["kv"] >= TRANSMISSION_MIN_KV]
    known = known[shapely.intersects(known["geometry"].to_numpy(), area)]
    return line_features, [to_geojson(flat(row.geometry), {"kv": row.kv, "class": class_number(row.kv)})
                           for row in known.itertuples()]


def paused_town_features():
    """Outlines of the towns with a solar approval pause, while it lasts."""
    if date.today() >= PAUSE_ENDS:
        return []
    towns = get_towns()
    towns = towns[towns["NAME"].isin(PAUSED_TOWNS)].to_crs(TO_ALBERS.target_crs)
    towns["geometry"] = towns.simplify(SIMPLIFY_M)
    return [to_geojson(town.geometry, {"name": town.NAME})
            for town in towns.to_crs("EPSG:4326").itertuples()]


def fill_template(template, data):
    """Paste the data into the page. A "<" in the data could end the script tag
    early and be read as HTML, so it is written as its JSON code instead."""
    if template.count(DATA_MARKER) != 1:
        raise RuntimeError(f"{TEMPLATE.name} must contain {DATA_MARKER} exactly once")
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace(DATA_MARKER, text.replace("<", "\\u003c"))


def make_site_map(db_path="main.db", profile_name=PROJECT_SIZE, gpkg_path=None, html_path=None):
    """Write the interactive map and return its path."""
    gpkg_path = gpkg_path or os.path.join(CACHE_DIR, f"sites_{profile_name}.gpkg")
    html_path = html_path or os.path.join(CACHE_DIR, f"site_map_{profile_name}.html")
    scores, details = read_scores(db_path, profile_name)
    outlines = gpd.read_file(gpkg_path)
    check_same_sites(scores, details, outlines)

    lines, substations = power_features(outlines)
    profile = PROJECT_PROFILES[profile_name]
    page = fill_template(TEMPLATE.read_text(encoding="utf-8"), {
        "profile": profile_name,
        "made": f"{date.today():%B} {date.today().day}, {date.today().year}",
        "min_acres": profile["min_contiguous_acres"],
        "labels": LABELS, "how_scored": how_scored(profile),
        "colors": SCORE_COLORS, "backgrounds": BACKGROUNDS, "usgs_photo": USGS_PHOTO,
        "voltage_classes": [name for name, _, _ in VOLTAGE_CLASSES],
        "pause_ends": f"{PAUSE_ENDS:%B} {PAUSE_ENDS.day}, {PAUSE_ENDS.year}",
        "sites": site_features(scores, details, outlines),
        "lines": lines, "substations": substations, "paused_towns": paused_town_features(),
    })
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"{profile_name}: mapped {len(scores)} sites, {(scores['warning_count'] == 0).sum()} "
          f"with no warnings -> {html_path} ({os.path.getsize(html_path) / 1e6:.1f} MB)")
    return html_path


def check_site_map():
    """Made-up inputs with known answers."""
    page = fill_template(f"<script>{DATA_MARKER}</script>", {"town": "</script><b>"})
    assert page.count("</script>") == 1 and "<b>" not in page
    assert json.loads(page[len("<script>"):-len("</script>")])["town"] == "</script><b>"

    scores = pd.DataFrame({"site_id": ["a", "b"]})
    details = pd.DataFrame([(site, name) for site in "ab" for name in WEIGHTS],
                           columns=["site_id", "variable"])
    check_same_sites(scores, details, scores)
    for bad in [(scores, details, scores[:1]), (scores[:1], details, scores),
                (scores, details[1:], scores), (scores, details, pd.concat([scores, scores]))]:
        try:
            check_same_sites(*bad)
        except RuntimeError:
            continue
        raise AssertionError("Mismatched sites were not caught")
    print("Site map checks passed: escaping, mismatched sites")


if __name__ == "__main__":
    check_site_map()
    make_site_map()   # only reads main.db, so no separate test database is needed
