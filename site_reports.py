import glob
import html
import os
import re
import sqlite3
from datetime import date
from pathlib import Path
from string import Template
from types import SimpleNamespace
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from config import PROJECT_PROFILES, PROJECT_SIZE, STATE_FIPS
from contiguity import ACRES_PER_MW
from farmland_soils import CLASS_CODES
from flood_zones import NFHL_FILES
from grid_calculation import build_grid
from land_cover import CACHE_DIR
from roads_buildings import (ACRE_M2, BUILDING_SETBACK_M, LANES_CHECKED_ON, LOCAL_ROADS,
                             ROAD_SETBACK_M, get_roads, near)
from scoring import (HABITAT_NOTES, LABELS, PAUSE_ENDS, SOLAR_FARM_WARNING, WEIGHTS, habitat_group,
                     power_line_warning, read_site_facts, road_split_warning, solar_farm_warning, warnings)
from site_map import check_same_sites, how_scored, read_scores, split_warnings
from solar_farms import get_solar_farms
from transmission import TO_ALBERS, TRANSMISSION_MIN_KV, get_osm_power, parse_osm
from usable_lines import USABLE_MAX_KV, USABLE_MIN_KV, keep_usable

# What this step does: write one web page per ranked site, plus an index page, so
# someone can decide whether a site deserves a closer look. Each page is one file
# that works offline and prints.
# It only reads. Scores, ranks and warnings are shown exactly as stored. If a fact
# is missing, the page says "unknown", never 0.

TEMPLATE = Path(__file__).with_name("site_report_template.html")

# --- Wording rules -----------------------------------------------------------
# These only decide what the summary mentions. They never touch a score.
STRONG_SCORE = 80      # a variable this high (out of 100) is called a strength
SPLIT_SHARE = 2 / 3    # mention roads if the biggest piece is less than this share

# --- Next steps --------------------------------------------------------------
# (words found in a stored warning, what to do about it). scoring.py writes the
# warnings; check_steps() fails if a new or reworded one has no step here.
WARNING_STEPS = [
    ("already a solar farm", "Find out how much land is left. Compare the outline with a recent aerial "
     "photo and contact the existing solar farm's owner. The mapped share leaves out the land "
     "between the panels and the fence, so the real one may be higher."),
    ("solar farms weren't checked", "Look at a recent aerial photo for existing solar panels."),
    ("approvals are paused", "Ask the state siting agency or a permitting lawyer whether the pause "
     "applies here, and check how the land is zoned."),
    ("solar pauses weren't checked", "Find out which town the site is in and whether it limits new solar."),
    ("roads split the site", "Check on an aerial photo whether the roads really split the site or are "
     "farm lanes that a project could cross. If they do split it, ask the electric utility and the town "
     "about running cables under or over them."),
    ("road splits weren't checked", "Look at an aerial photo for roads that cut the site into pieces."),
    ("flood risk unknown", "Ask the town's floodplain official what is known about flooding on the "
     "land that the national flood map doesn't rate."),
    ("protected-land list", "Look up the deed and any easement in the town's land records, and ask "
     "whoever holds the easement whether solar is allowed."),
    ("mapped as barren", "Look at a recent aerial photo first. Land mapped as barren can be a quarry, "
     "a gravel pit or a plant nursery."),
    ("costly to connect to", "Ask the electric utility whether the usable line or a substation on it "
     "could take the project."),
    ("km limit", "Ask the electric utility for a rough connection cost before anything else. A line "
     "this long may cost more than the site is worth."),
    ("usable power line is unknown", "Ask the electric utility which lines nearby could take the project."),
]
# The same for the rare species groups in scoring.py. "Farther away" needs no step of
# its own, because the general list below already mentions surveys.
HABITAT_STEPS = {
    "inside or touching": "Ask the state environmental agency for a rare species review of this exact "
                          "site. The public map is blurred on purpose, so only a review gives a precise answer.",
    "close": "Ask the state environmental agency early whether this site needs a rare species review. "
             "Access roads or power lines could cross into the mapped area next to it.",
    "not checked": "Check the state's rare species map for this site.",
}
UNKNOWN_WARNING_STEP = "Look into this warning before going further: "

# --- What SolarScout never looks at ------------------------------------------
NOT_CHECKED = [
    ("Who owns the land", "One site can have many owners. Look up the parcels, then ask whether the "
     "owners would sell or lease."),
    ("Local zoning", "Ask the town's planning office whether solar is allowed and under what rules."),
    ("Easement records", "The protected-land maps miss some easements, including utility ones. "
     "Search the town's land records."),
    ("Room on the grid", "Being near a line doesn't mean it can take more power. Ask the electric "
     "utility about capacity and connection cost."),
    ("The site itself", "Everything here comes from maps. Look at a recent aerial photo, then visit."),
    ("Which species live there", "Maps can't show this. Ask the state environmental agency whether the "
     "site needs a survey, even if it is outside the mapped areas."),
    ("Historic sites and past pollution", "Ask the state's environmental and historic preservation "
     "offices."),
]

# --- State rules worth knowing -----------------------------------------------
# Keyed by state, so a report for another state doesn't quote Connecticut law.
# The source is in farmland_soils.py.
SOIL_RULES = {
    "09": "In Connecticut, a project of 2 MW or more on prime farmland needs a letter from the state "
          "Department of Agriculture to use the faster approval route.",
}

# --- Data sources ------------------------------------------------------------
# (what for, source, date). Typed from the notes in each step's own file, so when
# a step switches to newer data, change the date here too. Flood, soil and power
# line dates are read from the data itself in data_sources().
SOURCES = [
    ("Land type", "Annual National Land Cover Database (MRLC, USGS)", "2024"),
    ("Slope", "USGS 3D Elevation Program, 10 m", "Date not recorded"),
    ("Energy yield", "NLR PVWatts V8, with NSRDB satellite weather", "Typical-year weather, 2020 edition"),
    ("Wetlands", "National Wetlands Inventory (US Fish and Wildlife Service)", "October 2026"),
    ("Protected land", "PAD-US 4.1 (USGS)", "March 2025"),
    ("Existing solar farms", "US Large-Scale Solar Photovoltaic Database 4.0 (USGS, Berkeley Lab), "
     "1 MW or more", "April 2026"),
    ("Federal critical habitat", "US Fish and Wildlife Service", "December 2026"),
    ("Towns and roads", "US Census TIGER/Line", "2026"),
]
STATE_SOURCES = {
    "09": [("State-preserved farms", "Farmland Preservation (CT Department of Agriculture)", "2025"),
           ("Buildings", "2D Building Footprints (State of Connecticut)", "Spring 2023"),
           ("Rare species areas", "Natural Diversity Data Base, compiled by CT DEEP. For early "
            "screening only", "December 2026"),
           ("Rare types of habitat", "Critical Habitats (CT DEEP)", "Mapped 2007-2009")],
}


# --- Building HTML safely ----------------------------------------------------
class Html(str):
    """Text that is already finished HTML."""


def tag(name, *children, **attributes):
    """One HTML element. Children that aren't Html get escaped: "<" is written as
    "&lt;", so a road or company name containing code would be shown, not run.
    class_ stands for class, because class is a reserved word in Python."""
    def finished(child):
        return child if isinstance(child, Html) else html.escape(str(child))
    listed = "".join(f' {key.rstrip("_").replace("_", "-")}="{html.escape(str(value))}"'
                     for key, value in attributes.items())
    return Html(f"<{name}{listed}>{''.join(map(finished, children))}</{name}>")


# --- Wording -----------------------------------------------------------------
def number(value, digits=0, unit=""):
    return "unknown" if pd.isna(value) else f"{value:,.{digits}f}{unit}"


def percent(share):
    """A tiny share must not be rounded down to "0%", which reads as none."""
    if pd.isna(share):
        return "unknown"
    return "under 1%" if 0 < share < 0.01 else f"{share:.0%}"


def ordinal(n):
    n = int(n)
    ending = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{ending}"


def plural(n, word):
    return f"{n:,.0f} {word}{'' if n == 1 else 's'}"


def nice_date(day):
    return f"{day:%B} {day.day}, {day.year}"


def capital(text):
    return text[:1].upper() + text[1:]


def rank_text(site):
    return "Not ranked" if pd.isna(site.rank) else f"Rank {site.rank:.0f}"


def is_built(site):
    """Existing solar farm big enough for a warning. Unknown counts as no here,
    because then the stored warning says it wasn't checked."""
    return not pd.isna(site.solar_farm_fraction) and site.solar_farm_fraction >= SOLAR_FARM_WARNING


# Habitat maps besides the state's rare species areas: (column, what an overlap means).
OTHER_HABITAT = {
    "state_habitat_fraction": "It also overlaps a state-mapped rare type of habitat, where the state "
                              "recommends surveys.",
    "federal_habitat_fraction": "It also overlaps federal critical habitat, which matters if the project "
                                "needs a federal permit or federal money.",
    "federal_proposed_fraction": "It also overlaps proposed federal critical habitat, which isn't in "
                                 "force yet.",
}


# --- Reading and checking the inputs -----------------------------------------
def read_inputs(db_path, profile_name, gpkg_path):
    """(one row per site with every fact, score details, outlines), best first."""
    scores, details = read_scores(db_path, profile_name)
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
    try:
        sites = pd.read_sql("SELECT * FROM sites WHERE profile = ?", conn, params=(profile_name,))
        extra = {
            "site_soils": read_site_facts(
                "site_soils", ["soil_coverage", *(f"{name}_acres" for name in CLASS_CODES)],
                "farmland_soils.py", conn, profile_name),
            "site_towns": read_site_facts("site_towns", ["paused_fraction"], "site_towns.py",
                                          conn, profile_name),
            "site_roads_buildings": read_site_facts(
                "site_roads_buildings", ["building_count", "building_near_count", "road_km",
                                         "largest_piece_lanes_ok_acres", "checked_lanes"],
                "roads_buildings.py", conn, profile_name),
            "site_solar_farms": read_site_facts(
                "site_solar_farms", ["solar_farm_fraction", "solar_farms"], "solar_farms.py",
                conn, profile_name),
            "site_usable_lines": read_site_facts(
                "site_usable_lines", ["dist_usable_line_km", "usable_line_kv",
                                      "dist_usable_substation_km", "usable_substation_kv"],
                "usable_lines.py", conn, profile_name),
            "site_habitat": read_site_facts(
                "site_habitat", ["nddb_fraction", "nddb_distance_km", *OTHER_HABITAT], "habitat.py",
                conn, profile_name)}
    finally:
        conn.close()
    outlines = gpd.read_file(gpkg_path)
    check_same_sites(scores, details, outlines)
    return combine(scores, sites, extra, outlines), details, outlines


def combine(scores, sites, extra, outlines):
    """Join the tables, after checking they all describe the same sites. A step
    that was never run leaves its facts unknown; a step that covered other sites
    means something is out of date, so stop."""
    for name, table in [("sites", sites), *extra.items()]:
        if name != "sites" and table.empty:
            continue
        if table["site_id"].duplicated().any() or set(table["site_id"]) != set(scores["site_id"]):
            raise RuntimeError(f"{name} and site_scores list different sites. Run every step from "
                               "contiguity.py's to scoring.py's again.")
    merged = scores[["site_id", "rank", "score", "town", "warning_count", "warnings", "soil_note",
                     "habitat_group", "acres"]].merge(sites, on="site_id", suffixes=("_scored", ""))
    drawn = merged["site_id"].map(outlines.set_index("site_id").to_crs("EPSG:5070").area / ACRE_M2)
    if not (np.allclose(merged["acres_scored"], merged["acres"])
            and np.allclose(drawn, merged["acres"], rtol=0.01)):
        raise RuntimeError("The scores, sites table and outlines give different acres for the same "
                           "site. Run every step from contiguity.py's to scoring.py's again.")
    for table in extra.values():
        merged = merged.merge(table, on="site_id", how="left")
    # Scores made before these steps ran would hide important warnings.
    for site in merged.itertuples():
        for table, expected in [("site_solar_farms", solar_farm_warning),
                                ("site_roads_buildings", road_split_warning),
                                ("site_usable_lines", power_line_warning)]:
            if table not in extra or not (text := expected(site)):
                continue
            if text not in split_warnings(site):
                raise RuntimeError(f"{site.site_id}: the stored warnings don't match {table}. "
                                   "Run scoring.py's step again.")
        if "site_habitat" in extra and habitat_group(site) != site.habitat_group:
            raise RuntimeError(f"{site.site_id}: the stored rare species group doesn't match "
                               "site_habitat. Run scoring.py's step again.")
    return merged


# --- Drawings ----------------------------------------------------------------
# SVG is a picture described in text, so it can sit inside the page and stays
# sharp when printed. Coordinates count from the top left corner.
WIDTH, HEIGHT = 400, 300
LABEL_ROOM = 60         # space that "345 kV" needs
SURROUNDINGS_M = 1500   # least land shown around the site in the second drawing
BIG_ROADS = ["S1100", "S1200"]   # Census codes for highways and main roads
SCALE_FEET = [100, 250, 500, 1000, 2000, 5280, 2 * 5280, 5 * 5280, 10 * 5280]
METERS_PER_FOOT = 0.3048
STYLES = {
    "site": {"fill": "#9cc3e0", "stroke": "#14507a", "stroke_width": 1.5},
    "farm": {"fill": "url(#hatch)", "stroke": "#9d1c1c", "stroke_width": 2},
    "road": {"fill": "none", "stroke": "#8b959e", "stroke_width": 1.2},
    "line": {"fill": "none", "stroke": "#1b2733", "stroke_width": 2.5, "stroke_dasharray": "9 4"},
}


def hatch():
    """Red stripes that still read as stripes on a black and white print."""
    return tag("defs", tag("pattern", tag("rect", width=7, height=7, fill="#f6d5d0"),
                           tag("rect", width=3, height=7, fill="#9d1c1c"),
                           id="hatch", width=7, height=7, patternUnits="userSpaceOnUse",
                           patternTransform="rotate(45)"))


def load_shapes(outlines, any_farms):
    """Everything the drawings show, in the outlines' map projection."""
    data, _ = get_osm_power(build_grid())
    lines = gpd.GeoDataFrame(parse_osm(data)[0], geometry="geometry", crs=TO_ALBERS.target_crs)
    usable = gpd.GeoDataFrame(parse_osm(keep_usable(data))[0], geometry="geometry", crs=TO_ALBERS.target_crs)
    roads = get_roads(outlines.crs)
    return SimpleNamespace(
        lines=lines[lines["kv"] >= TRANSMISSION_MIN_KV].to_crs(outlines.crs),
        usable_lines=usable.to_crs(outlines.crs),
        roads=roads[roads["MTFCC"].isin(LOCAL_ROADS)],
        farms=get_solar_farms(outlines.crs) if any_farms else None,
        powered=data["osm3s"]["timestamp_osm_base"][:10])


def site_projection(site):
    """A map projection centered on the site. The wide-area one used elsewhere tilts
    Connecticut by about 14 degrees; here up is north and distances are true."""
    return f"+proj=tmerc +lat_0={site.latitude} +lon_0={site.longitude} +datum=WGS84 +units=m"


def window_around(bounds, margin):
    """Widen a box to the drawing's proportions, with a margin on every side."""
    left, bottom, right, top = bounds
    scale = max((right - left) / WIDTH, (top - bottom) / HEIGHT) * (1 + 2 * margin)
    x, y = (left + right) / 2, (bottom + top) / 2
    return shapely.box(x - WIDTH / 2 * scale, y - HEIGHT / 2 * scale,
                       x + WIDTH / 2 * scale, y + HEIGHT / 2 * scale)


def svg_path(geometry, window):
    """Meters -> the drawing commands of an SVG path. M = move, L = line, Z = close."""
    left, _, right, top = window.bounds
    scale = WIDTH / (right - left)
    commands = []
    for part in shapely.get_parts(shapely.intersection(geometry, window)):
        if part.geom_type == "Polygon":
            rings, end = [part.exterior, *part.interiors], "Z"
        elif part.geom_type == "LineString":
            rings, end = [part], ""
        else:   # a single point where a shape only touches the window's edge
            continue
        for ring in rings:
            # Minus, because y grows downward in a drawing and northward on a map.
            xy = (shapely.get_coordinates(ring) - (left, top)) * (scale, -scale)
            commands.append("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in xy) + end)
    return "".join(commands)


def scale_bar(window):
    """The longest round length that fits in a third of the drawing."""
    left, _, right, _ = window.bounds
    per_meter = WIDTH / (right - left)
    fits = [feet for feet in SCALE_FEET if feet * METERS_PER_FOOT * per_meter <= WIDTH / 3]
    feet = max(fits, default=SCALE_FEET[0])
    length = feet * METERS_PER_FOOT * per_meter
    name = f"{feet:,} ft" if feet < 5280 else plural(feet // 5280, "mile")
    meters = feet * METERS_PER_FOOT
    metric = f"{meters:,.0f} m" if meters < 1000 else f"{meters / 1000:.1f} km"
    y = HEIGHT - 14
    return Html(tag("rect", x=5, y=y - 27, width=max(length + 14, 118), height=33, fill="#fff",
                    fill_opacity=0.85)
                + tag("path", d=f"M12 {y - 6}V{y}H{12 + length:.1f}V{y - 6}", fill="none",
                    stroke="#1b2733", stroke_width=2)
                + tag("text", f"{name} ({metric})", x=12, y=y - 11, class_="scale"))


def north_arrow():
    x = WIDTH - 22
    return Html(tag("path", d=f"M{x} 10L{x + 8} 32L{x} 26L{x - 8} 32Z", fill="#1b2733",
                    stroke="#fff", stroke_width=1)
                + tag("text", "N", x=x, y=47, text_anchor="middle"))


def drawing(window, layers, title, extra=Html("")):
    """layers = [(style name, shape in meters)], drawn bottom to top."""
    paths = [tag("path", d=path, fill_rule="evenodd", stroke_linejoin="round", **STYLES[style])
             for style, shape in layers if (path := svg_path(shape, window))]
    return tag("svg", tag("title", title), *paths, extra, north_arrow(), scale_bar(window),
               viewBox=f"0 0 {WIDTH} {HEIGHT}", role="img")


def line_label(point, kv, window, site_x):
    """The voltage, written next to the closest point of the nearest usable line."""
    left, _, right, top = window.bounds
    scale = WIDTH / (right - left)
    x, y = (point.x - left) * scale, (top - point.y) * scale
    # Write on the side away from the site, unless the edge would cut it off.
    rightward = point.x >= site_x
    if (WIDTH - x if rightward else x) < LABEL_ROOM:
        rightward = not rightward
    return tag("text", f"{kv:g} kV", x=f"{x + (8 if rightward else -8):.1f}",
               y=f"{min(max(y - 8, 60), HEIGHT - 45):.1f}", text_anchor="start" if rightward else "end")


def drawings(site, outline, shapes):
    """The site close up, and the site with the nearest usable line."""
    crs, wide_crs = site_projection(site), shapes.lines.crs

    def nearby(features, window):
        """One shape of all the features in the window, in the site's projection."""
        area = gpd.GeoSeries([window], crs=crs).to_crs(wide_crs).iloc[0]
        return near(features, area, 100).geometry.to_crs(crs).union_all()

    shape = gpd.GeoSeries([outline], crs=wide_crs).to_crs(crs).iloc[0]
    close = window_around(shape.bounds, 0.12)
    built = is_built(site)
    layers = [("road", nearby(shapes.roads, close)), ("site", shape)]
    if built:
        layers.append(("farm", nearby(shapes.farms, close)))
    layers.append(("line", nearby(shapes.lines, close)))
    first = drawing(close, layers, f"Outline of the site in {site.town}", hatch() if built else Html(""))

    # Unknown distance: there may be a closer line we have no data on, so the
    # drawing doesn't reach out to one and doesn't call any line the nearest.
    area, label, caption = shape.buffer(SURROUNDINGS_M), None, "distance to the nearest usable line unknown"
    if not pd.isna(site.dist_usable_line_km):
        i = shapes.usable_lines.sindex.nearest(outline, return_all=False)[1][0]
        found = shapes.usable_lines.iloc[[i]].to_crs(crs)
        # The shortest link between the two shapes ends at the line's closest point.
        point = shapely.Point(shapely.shortest_line(shape, found.geometry.iloc[0]).coords[1])
        area, label = shapely.union(area, point), (point, found["kv"].iloc[0])
        caption = ("a usable power line touches or crosses the site" if site.dist_usable_line_km == 0 else
                   f"nearest usable power line {number(site.dist_usable_line_km, 1, ' km')} away")
    wide = window_around(area.bounds, 0.08)
    main_roads = shapes.roads[shapes.roads["MTFCC"].isin(BIG_ROADS)]
    second = drawing(wide, [("road", nearby(main_roads, wide)), ("site", shape),
                            ("line", nearby(shapes.lines, wide))],
                     "The site and nearby transmission lines",
                     line_label(*label, wide, shape.centroid.x) if label else Html(""))

    def sample(style, text):
        shape = {"x": 1, "y": 1, "width": 22, "height": 10} if style in ("site", "farm") else None
        mark = (tag("rect", **shape, **STYLES[style]) if shape else
                tag("path", d="M0 6H24", **STYLES[style]))
        return tag("span", tag("svg", mark, viewBox="0 0 24 12", aria_hidden="true"), text)

    legend = [sample("site", "Site"), sample("road", "Road"),
              sample("line", f"Transmission line ({TRANSMISSION_MIN_KV}+ kV)")]
    if built:
        legend.insert(1, sample("farm", "Existing solar farm"))
    return Html(
        tag("div", *legend, class_="legend")
        + tag("div", tag("figure", first, tag("figcaption", tag("b", "Close up"), " with nearby roads.")),
            tag("figure", second, tag("figcaption", tag("b", "Surroundings: "),
                                      f"{caption}. Main roads only.")),
            class_="drawings")
        + tag("p", "The edges look stepped because the land data comes in 30-meter squares. Gaps inside "
              "the outline are land that didn't pass, such as strips along roads. Power lines © "
              "OpenStreetMap contributors (ODbL).", class_="muted", style="margin-top:6px"))


# --- Sections of a report ----------------------------------------------------
def fact_text(row):
    """The stored fact without its label, which is shown next to it already."""
    return capital(row.explanation.removeprefix(f"{LABELS[row.variable]}: "))


def summary(site, variables, count):
    """A few sentences, each one built from stored facts."""
    parts = []
    if is_built(site):
        parts.append(f"At least {percent(site.solar_farm_fraction)} of this site is already a solar farm, "
                     "so less land is left than the acres and MW suggest.")
    parts.append(f"{number(site.acres)} acres in {site.town} passed our land checks, roughly "
                 f"{site.mw_low:.0f}-{site.mw_high:.0f} MW at {ACRES_PER_MW[0]}-{ACRES_PER_MW[1]} acres "
                 "per MW.")
    if pd.isna(site.score):
        missing = [LABELS[row.variable].lower() for row in variables if pd.isna(row.points)]
        parts.append(f"It has no score, because data is missing for {' and '.join(missing)}.")
    else:
        parts.append(f"It ranks {ordinal(site.rank)} of {count} with {site.score:.1f} out of 100.")
    known = [row for row in variables if not pd.isna(row.points)]
    strong = [LABELS[row.variable].lower() for row in sorted(known, key=lambda row: -row.points)
              if row.variable_score >= STRONG_SCORE]
    if strong:
        listed = strong[0] if len(strong) == 1 else f"{', '.join(strong[:-1])} and {strong[-1]}"
        parts.append(f"It scores well on {listed}.")
    if known:
        weak = max(known, key=lambda row: row.weight - row.points)
        parts.append(f"It loses the most points on {LABELS[weak.variable].lower()} "
                     f"(it gets {weak.points:.1f} of {weak.weight}).")
    if is_split(site):
        parts.append(f"Roads appear to split it, and the biggest single piece is about "
                     f"{number(site.largest_piece_lanes_ok_acres)} acres.")
    found = len(split_warnings(site))
    parts.append(f"There {'is' if found == 1 else 'are'} {plural(found, 'warning')} to look into first."
                 if found else "Our few checks raised no warnings, which is not an approval.")
    return " ".join(parts)


def is_split(site):
    return (not pd.isna(site.largest_piece_lanes_ok_acres)
            and site.largest_piece_lanes_ok_acres < SPLIT_SHARE * site.acres)


def warning_box(site):
    found = split_warnings(site)
    if not found:
        return tag("section", tag("h2", "No warnings found"),
                   tag("p", "Our few checks found nothing. This is not an approval: see what was "
                       "not checked below.", class_="muted"), class_="box")
    return tag("section", tag("h2", f"⚠ {plural(len(found), 'warning')} to check"),
               tag("ul", *(tag("li", text, class_="warning-text") for text in found)),
               tag("p", "Warnings are not part of the score.", class_="muted"), class_="box warn")


def score_table(site, variables, ties, count, rules):
    rows = []
    for row in variables:
        unknown = pd.isna(row.variable_score)
        place = "unknown" if unknown else (
            f"{'tied ' if ties[row.variable, row.variable_rank] > 1 else ''}"
            f"{ordinal(row.variable_rank)} of {count}")
        bar = tag("div", tag("i", style=f"width:{0 if unknown else row.variable_score:.1f}%"),
                  class_="bar", aria_hidden="true")
        rows.append(tag(
            "tr", tag("td", tag("h3", LABELS[row.variable]), fact_text(row), bar,
                      tag("p", rules[row.variable], class_="muted"), class_="wide"),
            tag("td", f"{number(row.points, 1)} of {row.weight}", class_="number", data_label="Points"),
            tag("td", number(row.variable_score), class_="number", data_label="Score"),
            tag("td", place, class_="number", data_label="Rank")))
    head = tag("tr", tag("th", "What is scored"), tag("th", "Points", class_="number"),
               tag("th", "Score / 100", class_="number"), tag("th", "Rank", class_="number"))
    total = "no score" if pd.isna(site.score) else f"{site.score:.1f} of 100"
    return tag("section", tag("h2", f"What makes up the score: {total}"),
               tag("table", tag("thead", head), tag("tbody", *rows), class_="stack"),
               tag("p", "The points and limits are SolarScout's own estimates, not industry figures, "
                   "so close scores are effectively a tie. Points are rounded.",
                   class_="muted", style="margin-top:7px"))


def soil_fact(site):
    names = {"prime": "prime", "prime_conditional": "prime only if drained, irrigated or protected "
             "from floods", "statewide": "statewide importance", "local_unique": "local or unique "
             "importance", "not_prime": "not prime", "unrated": "no rating"}
    if pd.isna(site.soil_coverage) or site.soil_coverage == 0:
        return "Acres by soil rating: unknown."
    acres = [(getattr(site, f"{key}_acres"), name) for key, name in names.items()]
    text = "Acres by soil rating: " + ", ".join(
        f"{number(value) if value >= 0.5 else 'under 1'} {name}" for value, name in acres if value > 0)
    if site.soil_coverage < 1:
        text += f". {percent(1 - site.soil_coverage)} of the site has no soil survey, so that part is unknown"
    rule = SOIL_RULES.get(STATE_FIPS, "")
    return (f"{text}. This rates the soil, not today's use. Good farm soil can make permits harder "
            f"to get. {rule}").strip()


def town_fact(site):
    if pd.isna(site.paused_fraction):
        return "Town limits on new solar are unknown."
    if site.paused_fraction == 0:
        return "Not in a town on our list of state solar approval pauses."
    return (f"{percent(site.paused_fraction)} of the site is in a town with a pause on new state solar "
            f"approvals until {nice_date(PAUSE_ENDS)}. Land zoned commercial or industrial is exempt.")


def road_fact(site):
    if pd.isna(site.largest_piece_lanes_ok_acres):
        return "Unknown."
    text = (f"Strips {ROAD_SETBACK_M} m from the middle of roads and {BUILDING_SETBACK_M} m around buildings "
            "were already taken out. Those distances are our estimates. Biggest piece not split by a "
            f"road: about {number(site.largest_piece_lanes_ok_acres)} of {number(site.acres)} acres. ")
    if site.checked_lanes:
        text += (f"This counts land on both sides of a farm lane ({site.checked_lanes}) as one piece. We "
                 f"judged it from aerial photos on {LANES_CHECKED_ON}, so confirm it with the town. ")
    if is_split(site):
        text += "Some mapped roads are farm lanes that a project could cross, so check them. "
    if site.road_km >= 0.05:
        text += f"Road still inside the outline: {number(site.road_km, 1, ' km')}. "
    if site.building_count > 0:
        text += f"{plural(site.building_count, 'building')} still inside the outline. "
    return text + (f"{plural(site.building_near_count, 'building')} in or within {BUILDING_SETBACK_M} m "
                   "of the site.")


def flood_fact(site):
    mapped = ("Mapped wetlands, and land the national flood map puts in a 1%-a-year flood area, were "
              "already taken out. ")
    if pd.isna(site.flood_unmapped_fraction):
        return mapped + "How much of the site the flood map rates is unknown."
    if site.flood_unmapped_fraction == 0:
        return mapped + "The flood map rates the whole site."
    return mapped + (f"The flood map doesn't rate {percent(site.flood_unmapped_fraction)} of the site. "
                     "That means unknown, not safe.")


def protected_fact(site):
    taken = "Nature reserves and known farm easements were already taken out. "
    if pd.isna(site.other_protected_fraction):
        return taken + "Other protected land is unknown."
    if site.other_protected_fraction == 0:
        return taken + "None of the rest is on the national protected-land list, which can miss easements."
    return taken + (f"{percent(site.other_protected_fraction)} of the rest is on the national "
                    "protected-land list, possibly under an easement.")


def substation_fact(site):
    if pd.isna(site.dist_usable_substation_km):
        return "Unknown."
    return (f"{number(site.dist_usable_substation_km, 1, ' km')} away ({site.usable_substation_kv:g} kV, in "
            f"the {USABLE_MIN_KV}-{USABLE_MAX_KV} kV range we call usable). "
            "The score uses the distance to a line, not to a substation.")


def solar_farm_fact(site):
    if pd.isna(site.solar_farm_fraction):
        return "Unknown."
    if site.solar_farm_fraction == 0:
        return "None mapped on the site. The map covers farms of 1 MW or more and can miss new ones."
    return f"At least {percent(site.solar_farm_fraction)} of the site: {site.solar_farms}."


def habitat_fact(site):
    """The group only. A percentage would be more exact than the blurred map."""
    text = f"{capital(HABITAT_NOTES[site.habitat_group])}."
    if site.habitat_group != "not checked":
        text += " The state blurs this map on purpose, so it can't show exact places or shares."
    for column, meaning in OTHER_HABITAT.items():
        if getattr(site, column) > 0:   # unknown (NaN) compares False
            text += f" {meaning}"
    return text


def facts_table(site):
    rows = [("Existing solar farms", solar_farm_fact(site)),
            ("Farmland soil", f"{capital(site.soil_note)}. {soil_fact(site)}"
             if not pd.isna(site.soil_note) else soil_fact(site)),
            ("Town rules", town_fact(site)), ("Roads and buildings", road_fact(site)),
            ("Flooding and wetlands", flood_fact(site)), ("Protected land", protected_fact(site)),
            ("Rare species areas", habitat_fact(site)),
            ("Nearest usable substation", substation_fact(site))]
    return tag("section", tag("h2", "Facts that are not in the score"),
               tag("table", *(tag("tr", tag("th", name, scope="row"), tag("td", text))
                              for name, text in rows), class_="facts"))


def next_steps(site):
    """What to do first at this site: its warnings, then facts worth a look."""
    steps = [next((step for words, step in WARNING_STEPS if words in text),
                  UNKNOWN_WARNING_STEP + text) for text in split_warnings(site)]
    if is_split(site) and not road_split_warning(site):   # the warning has its own step
        steps.append("Check on an aerial photo whether the roads really split the site or are farm "
                     "lanes that a project could cross.")
    if not pd.isna(site.checked_lanes) and site.checked_lanes:
        steps.append(f"Ask the town whether the farm lane in the site ({site.checked_lanes}) is a public "
                     "road, and who may use it. If the project can't cross it, the site is split.")
    if not pd.isna(site.building_count) and site.building_count > 0:
        steps.append("Check what the buildings inside the outline are.")
    if site.habitat_group in HABITAT_STEPS:
        steps.append(HABITAT_STEPS[site.habitat_group])
    return steps


def not_checked(site):
    steps = next_steps(site)
    first = (tag("ol", *(tag("li", step) for step in steps)) if steps else
             tag("p", "Nothing specific to this site stands out. Start with the list below."))
    return Html(
        tag("section", tag("h2", "Suggested next steps for this site"), first)
        + tag("section", tag("h2", "What was not checked at any site"),
              tag("table", *(tag("tr", tag("th", what, scope="row"), tag("td", how))
                             for what, how in NOT_CHECKED), class_="checks")))


def data_sources(powered):
    """SOURCES plus the dates that are stored in the data itself."""
    found = [("Power lines and substations", "OpenStreetMap", nice_date(date.fromisoformat(powered)))]
    flood = next((name for name in NFHL_FILES if name.startswith(f"NFHL_{STATE_FIPS}_")), None)
    found.append(("Flooding", "National Flood Hazard Layer (FEMA)",
                  nice_date(date.fromisoformat(flood[-8:])) if flood else "Date unknown"))
    rasters = glob.glob(os.path.join(CACHE_DIR, "ssurgo_farmland_*.tif"))
    surveyed = "Date unknown"
    if len(rasters) == 1:   # with several, we can't tell which one was used
        with rasterio.open(rasters[0]) as raster:
            # The tag reads "CT601 2026-09-09, CT602 2026-09-10, ..."
            days = sorted(date.fromisoformat(part.split()[1])
                          for part in raster.tags()["soil_surveys"].split(", "))
        surveyed = f"Versions from {nice_date(days[0])} to {nice_date(days[-1])}"
    found.append(("Farmland soil", "USDA soil survey (SSURGO)", surveyed))
    return SOURCES + STATE_SOURCES.get(STATE_FIPS, []) + found


def sources_section(sources, made):
    rows = [tag("tr", *(tag("td", text) for text in row)) for row in sources]
    return tag("section", tag("h2", "Data sources"),
               tag("table", tag("thead", tag("tr", tag("th", "Used for"), tag("th", "Source"),
                                             tag("th", "Date of the data"))),
                   tag("tbody", *rows), class_="sources"),
               tag("p", tag("b", "This is a screening estimate, not advice. "), "It can suggest where to "
                   f"look next, not where to build. Report made {made}.", style="margin-top:10px"))


def built_banner(site):
    return tag("div", tag("strong", "Already partly a solar farm"),
               tag("p", f"At least {percent(site.solar_farm_fraction)} of this site is covered by "
                   f"{site.solar_farms}. The score, acres and MW below still count that land."),
               class_="built", role="note") if is_built(site) else Html("")


def report_body(site, variables, ties, count, rules, pictures, sources, made):
    """The whole page for one site. variables = its six rows from site_score_details."""
    where = f"{site.latitude:.5f}, {site.longitude:.5f}"
    map_link = f"https://www.google.com/maps/search/?api=1&query={site.latitude:.5f},{site.longitude:.5f}"
    numbers = [("Rank", "none" if pd.isna(site.rank) else f"{site.rank:.0f} of {count}"),
               ("Score out of 100", number(site.score, 1)), ("Acres", number(site.acres)),
               ("Rough size", f"{site.mw_low:.0f}-{site.mw_high:.0f} MW")]
    return Html("\n".join([
        tag("div", tag("span", f"SolarScout site report, {made}. A screening estimate, not advice.",
                       class_="muted"),
            tag("a", "All sites", href="index.html", class_="no-print"), class_="top"),
        built_banner(site),
        tag("header", tag("h1", site.town),
            tag("p", f"Center: {where}. ", tag("a", "Open in Google Maps", href=map_link, class_="no-print"),
                class_="muted"),
            tag("dl", *(tag("div", tag("dt", name), tag("dd", value, class_=f"v-{name.split()[0].lower()}"))
                        for name, value in numbers), class_="numbers"),
            tag("p", summary(site, variables, count), class_="summary")),
        warning_box(site),
        tag("section", tag("h2", "The site"), pictures),
        score_table(site, variables, ties, count, rules),
        facts_table(site), not_checked(site), sources_section(sources, made)]))


def index_body(sites, profile_name, made):
    rows = []
    for site in sites.itertuples():
        found = split_warnings(site)
        name = [tag("a", f"{rank_text(site)}: {site.town}", href=f"{site.site_id}.html")]
        if is_built(site):
            name.append(Html(" " + tag("span", "Already partly a solar farm", class_="tag")))
        rows.append(tag(
            "tr", tag("th", *name, scope="row"),
            tag("td", number(site.score, 1), class_="number", data_label="Score"),
            tag("td", number(site.acres), class_="number", data_label="Acres"),
            tag("td", f"{site.mw_low:.0f}-{site.mw_high:.0f}", class_="number", data_label="MW"),
            tag("td", tag("ul", *(tag("li", text, class_="warning-text") for text in found))
                if found else tag("span", "No warnings found", class_="muted"), class_="wide")))
    clean = sum(not split_warnings(site) for site in sites.itertuples())
    head = tag("tr", tag("th", "Site"), tag("th", "Score", class_="number"),
               tag("th", "Acres", class_="number"), tag("th", "MW", class_="number"), tag("th", "Warnings"))
    return Html("\n".join([
        tag("h1", "SolarScout site reports"),
        tag("p", f"{plural(len(sites), 'possible solar site')} ({profile_name} scale), best score first. "
            f"{clean} with no warnings found.", style="margin-top:6px"),
        tag("p", "Warnings are not part of the score, so read both. The scores are our own estimates, not "
            "industry figures, and close scores are effectively a tie. This is a screening estimate, not "
            f"advice. Made {made}.", class_="muted", style="margin-top:6px"),
        tag("section", tag("table", tag("thead", head), tag("tbody", *rows), class_="stack index"))]))


# --- Writing the pages -------------------------------------------------------
def make_page(title, body):
    """Template.substitute raises if the template has a placeholder we don't fill."""
    return Template(TEMPLATE.read_text(encoding="utf-8")).substitute(title=html.escape(title), body=body)


def make_site_reports(db_path="main.db", profile_name=PROJECT_SIZE, gpkg_path=None, folder=None):
    """Write every report and the index. Returns the index page's path."""
    gpkg_path = gpkg_path or os.path.join(CACHE_DIR, f"sites_{profile_name}.gpkg")
    folder = Path(folder or os.path.join(CACHE_DIR, f"site_reports_{profile_name}"))
    sites, details, outlines = read_inputs(db_path, profile_name, gpkg_path)
    sites["town"] = sites["town"].fillna("Town unknown")
    shapes = load_shapes(outlines, any(is_built(site) for site in sites.itertuples()))
    outline = outlines.set_index("site_id").geometry
    rows = {(row.site_id, row.variable): row for row in details.itertuples()}
    ties = details.groupby(["variable", "variable_rank"]).size()
    rules, sources = how_scored(PROJECT_PROFILES[profile_name]), data_sources(shapes.powered)
    made = nice_date(date.today())

    pages = {"index.html": make_page("SolarScout site reports", index_body(sites, profile_name, made))}
    for site in sites.itertuples():
        variables = [rows[site.site_id, name] for name in WEIGHTS]
        body = report_body(site, variables, ties, len(sites), rules,
                           drawings(site, outline[site.site_id], shapes), sources, made)
        pages[f"{site.site_id}.html"] = make_page(f"{site.town}, {rank_text(site).lower()}: SolarScout", body)

    # Everything worked, so replace the old set. Reports for sites that no longer
    # exist would otherwise stay behind and look current.
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(f"{profile_name}_*.html"):
        old.unlink()
    for name, page in pages.items():
        (folder / name).write_text(page, encoding="utf-8")
    print(f"{profile_name}: wrote {len(sites)} site reports -> {folder / 'index.html'}")
    return folder / "index.html"


# --- Checks ------------------------------------------------------------------
def made_up_site(**changes):
    """One site with every kind of fact, for the checks below."""
    facts = {
        "site_id": "utility_1", "profile": "utility", "rank": 1.0, "score": 70.0, "town": "<b>Town</b>",
        "warning_count": 0, "warnings": "", "soil_note": "50% prime farmland soil (60 acres), 0% statewide importance",
        "latitude": 41.5, "longitude": -72.5, "grid_connection": "transmission", "acres": 120.0,
        "mw_low": 17.1, "mw_high": 24.0, "flood_unmapped_fraction": 0.0, "flood_risk_unknown": 0,
        "other_protected_fraction": 0.0, "barren_fraction": 0.0, "dist_tx_km": 1.0,
        "tx_voltage_kv": 115.0,
        "dist_usable_line_km": 1.0, "usable_line_kv": 115.0, "dist_usable_substation_km": 2.0,
        "usable_substation_kv": 115.0,
        "soil_coverage": 1.0, **{f"{name}_acres": 20.0 for name in CLASS_CODES},
        "paused_fraction": 0.0, "building_count": 0, "building_near_count": 3, "road_km": 0.0,
        "largest_piece_lanes_ok_acres": 120.0, "checked_lanes": "",
        "solar_farm_fraction": 0.0, "solar_farms": "", "habitat_group": "farther away", **dict.fromkeys(OTHER_HABITAT, 0.0)}
    return SimpleNamespace(**{**facts, **changes})


def made_up_page(site, score=50.0, rank=1.0):
    variables = [SimpleNamespace(variable=name, variable_score=score, variable_rank=rank,
                                 weight=weight, points=score * weight / 100,
                                 explanation=f"{LABELS[name]}: a fact") for name, weight in WEIGHTS.items()]
    ties = {(name, 1.0): 1 for name in WEIGHTS}
    return report_body(site, variables, ties, 1, dict.fromkeys(WEIGHTS, "a rule"), Html(""), SOURCES, "today")


def check_steps():
    """Every warning scoring.py can write has its own next step here."""
    unknown = made_up_site(solar_farm_fraction=np.nan, paused_fraction=np.nan,
                           largest_piece_lanes_ok_acres=np.nan, dist_usable_line_km=np.nan)
    everything = made_up_site(solar_farm_fraction=0.5, solar_farms="A, built 2020", paused_fraction=1.0,
                              flood_risk_unknown=1, flood_unmapped_fraction=0.5, barren_fraction=1.0,
                              other_protected_fraction=0.5, tx_voltage_kv=345.0,
                              largest_piece_lanes_ok_acres=60.0, dist_usable_line_km=2.0)
    far = made_up_site(tx_voltage_kv=345.0, dist_usable_line_km=12.0)
    for site in [unknown, everything, far]:
        for text in warnings(site):
            matches = [words for words, _ in WARNING_STEPS if words in text]
            assert len(matches) == 1, f"{len(matches)} next steps for the warning {text!r}"


def check_site_reports():
    """Made-up inputs with known answers."""
    assert tag("p", "<b>", Html("<i></i>"), class_='"') == '<p class="&quot;">&lt;b&gt;<i></i></p>'
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 21, 113)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "21st", "113th"]
    assert [percent(x) for x in (0, 0.002, 0.5, np.nan)] == ["0%", "under 1%", "50%", "unknown"]
    check_steps()

    page = made_up_page(made_up_site())
    assert "<b>Town" not in page and "&lt;b&gt;Town" in page
    assert "No warnings found" in page and "Already partly a solar farm" not in page
    text = "already a solar farm on at least 84% of the site (A & B, built 2020)"
    built = made_up_page(made_up_site(solar_farm_fraction=0.84, solar_farms="A & B, built 2020",
                                      warnings=text, warning_count=1))
    assert "Already partly a solar farm" in built and html.escape(text) in built
    for group, note in HABITAT_NOTES.items():
        assert html.escape(capital(note)) in made_up_page(made_up_site(habitat_group=group))
    lane = made_up_page(made_up_site(checked_lanes="A & B Rd"))
    assert "Ask the town whether the farm lane in the site (A &amp; B Rd)" in lane
    # Missing data reads as unknown, and never leaks out as "nan" or a zero.
    missing = dict.fromkeys(["rank", "score", "soil_note", "soil_coverage", "paused_fraction",
                             "flood_unmapped_fraction", "other_protected_fraction", "dist_usable_line_km",
                             "dist_usable_substation_km", "building_count", "building_near_count", "road_km",
                             "largest_piece_lanes_ok_acres", "checked_lanes", "solar_farm_fraction",
                             "solar_farms", *OTHER_HABITAT], np.nan)
    empty = made_up_page(made_up_site(**missing, habitat_group="not checked"), score=np.nan, rank=np.nan)
    assert not re.search(r"\bnan\b", empty.lower()) and empty.count("nknown") >= 20
    assert "0.0 of" not in empty

    # A 1000 x 500 m site: the drawing keeps its proportions and north is up.
    window = window_around((0, 0, 1000, 500), 0.1)
    left, bottom, right, top = window.bounds
    assert np.isclose((right - left) / (top - bottom), WIDTH / HEIGHT) and np.isclose(right - left, 1200)
    y = [float(p.split()[1]) for p in svg_path(shapely.LineString([(0, 0), (0, 500)]), window)[1:].split("L")]
    assert y[1] < y[0]   # the northern end is higher on the page
    assert "1,000 ft (305 m)" in scale_bar(window)

    scores = pd.DataFrame({"site_id": ["a"], "rank": [1], "score": [50.0], "town": ["T"], "warnings": [""],
                           "warning_count": [0], "soil_note": [""],
                           "habitat_group": ["close"], "acres": [10_000 / ACRE_M2]})
    outlines = gpd.GeoDataFrame({"site_id": ["a"]}, geometry=[shapely.box(0, 0, 100, 100)], crs="EPSG:5070")
    sites = scores[["site_id", "acres"]]
    farms = pd.DataFrame({"site_id": ["a"], "solar_farm_fraction": [0.0], "solar_farms": [""]})
    combine(scores, sites, {"site_solar_farms": farms}, outlines)
    for bad in [(sites.assign(site_id="b"), farms), (sites, farms.assign(site_id="b")),
                (sites.assign(acres=9.0), farms), (sites, farms.assign(solar_farm_fraction=0.5))]:
        try:
            combine(scores, bad[0], {"site_solar_farms": bad[1]}, outlines)
        except RuntimeError:
            continue
        raise AssertionError("Mismatched tables were not caught")
    # A site stored as "close" that now overlaps an area means the scores are stale.
    stale = pd.DataFrame({"site_id": ["a"], "nddb_fraction": [0.1], "nddb_distance_km": [0.0]})
    try:
        combine(scores, sites, {"site_solar_farms": farms, "site_habitat": stale}, outlines)
    except RuntimeError:
        pass
    else:
        raise AssertionError("A stale rare species group was not caught")
    print("Site report checks passed: escaping, missing data, next steps, drawing, mismatched tables")


if __name__ == "__main__":
    check_site_reports()
    make_site_reports()   # only reads main.db, so no separate test database is needed
