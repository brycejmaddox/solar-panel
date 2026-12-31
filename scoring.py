import os
import sqlite3
from datetime import date
import numpy as np
import pandas as pd
from config import PROJECT_PROFILES, PROJECT_SIZE
from land_cover import CACHE_DIR

# What this step does: turn each site's facts into 0-1 scores, weight them, and
# add them up to 0-100. Risks (flood, easements...) are NOT in the score. They
# are listed next to it as warnings, so a high score can't hide a big problem.
#
# The weights and curves are our estimates, not industry figures. The
# sensitivity test below shows how much the ranking depends on the weights.

# --- Weights -----------------------------------------------------------------
# Points out of 100. Must add up to 100.
WEIGHTS = {
    "grid": 30,     # a longer connection costs more
    "size": 25,     # bigger projects spread their fixed costs
    "slope": 20,    # steeper land costs more to grade
    "shape": 10,    # compact sites are easier to lay out and fence
    "land": 10,     # farmland draws more permitting review than shrub or grass
    "energy": 5,    # barely differs across Connecticut
}
LABELS = {"grid": "Grid distance", "size": "Site size", "slope": "Slope",
          "shape": "Shape", "land": "Land type", "energy": "Energy yield"}

# --- Curves ------------------------------------------------------------------
# Each curve is a straight line from "scores 0" to "scores 1", flat beyond both
# ends. For grid, size and slope, 0 means "only just passes the site rules", so
# those ends come from the project-size profile in config.py.
# Fixed ends are used instead of the best and worst site in the table, so a
# site's score doesn't change when another site is added or removed.
GRID_BEST_KM = 1          # closer than this makes little cost difference
SIZE_BEST_MULTIPLE = 3    # full marks at 3x the minimum (utility: 300 acres)
SLOPE_BEST_PERCENT = 3    # needs little or no grading
SHAPE_BEST = 0.64         # compactness of a perfect square
# Roughly the US range for tracking systems, in kWh per kW. A Connecticut-only
# range would blow a ~7% difference up into the full 0-1 scale.
ENERGY_RANGE = (1200, 2200)
# Barren gets the farmland value: here it is often a quarry or a plant nursery
# that the land cover map misread, so it hasn't earned full marks.
LAND_VALUES = {"shrub_grass": 1.0, "agriculture": 0.5, "barren": 0.5}

# --- Warnings ----------------------------------------------------------------
PROTECTED_WARNING = 0.05   # share of the site on the protected-land list
BARREN_WARNING = 0.5
SOLAR_FARM_WARNING = 0.01  # below this it is just two outlines touching
# Connecticut can't approve new solar in some towns until this date (Public Act
# 26-127, section 16). The towns are listed in site_towns.py. After it, the
# warning switches itself off.
PAUSE_ENDS = date(2027, 7, 1)

# --- Rare species groups -------------------------------------------------------
# Shown beside the score as a group, never as a percentage. The state blurs its map
# on purpose, so "10% covered" would claim more than the map knows, and any overlap
# at all triggers the same review. The exact share stays in the site_habitat table.
# The state draws about 0.25 miles around each record, so we call a site this near an
# area "close". That cutoff is our choice, not a state rule.
HABITAT_CLOSE_KM = 0.402   # 0.25 miles
HABITAT_NOTES = {
    "inside or touching": "inside or touching a mapped rare species area, so a state review is likely "
                          "(about 10 weeks, longer if surveys are needed)",
    "close": "just outside a mapped rare species area, so check with the state early",
    "farther away": "no mapped rare species area within about 400 m, which doesn't prove there "
                    "are no rare species",
    "not checked": "rare species areas weren't checked",
}

WEIGHT_CHANGE = 0.20   # the sensitivity test moves each weight up and down 20%
TOP_N = 10


def line(values, zero, one):
    """0-1 score on a straight line. Works in both directions: line(x, 10, 3)
    scores low values best. Missing values stay missing."""
    return ((values - zero) / (one - zero)).clip(0, 1)


def variable_scores(sites, profile):
    """One 0-1 column per variable."""
    min_acres = profile["min_contiguous_acres"]
    # The nearest line a project this size could connect to (usable_lines.py), not
    # the nearest of any voltage: a 345 kV line needs a costly substation.
    # We only have transmission data, so a profile that connects to local
    # distribution lines gets an unknown grid score.
    distance = (sites["dist_usable_line_km"].astype(float)
                if profile["grid_connection"] == "transmission"
                else pd.Series(np.nan, index=sites.index))
    return pd.DataFrame({
        "grid": line(distance, profile["max_grid_distance_km"], GRID_BEST_KM),
        "size": line(sites["acres"], min_acres, SIZE_BEST_MULTIPLE * min_acres),
        "slope": line(sites["mean_slope"], profile["max_slope_percent"], SLOPE_BEST_PERCENT),
        "shape": line(sites["compactness"], 0, SHAPE_BEST),
        "land": sum(sites[f"{kind}_fraction"] * value for kind, value in LAND_VALUES.items()),
        "energy": line(sites["tracking_kwh_per_kwdc"].astype(float), *ENERGY_RANGE),
    })


def total_score(scores, weights):
    """0-100. Weights are rescaled to add up to 1, so changing one weight
    shrinks or grows the others' share. A missing variable makes the total
    missing: a guess would look just as solid as a real score."""
    weights = pd.Series(weights, dtype=float)
    return (scores[weights.index] * (weights / weights.sum())).sum(axis=1, skipna=False) * 100


def rank(values):
    """1 = best. Ties share the better rank. Missing stays missing."""
    return values.round(9).rank(ascending=False, method="min")


def facts(site):
    """The plain-language fact behind each variable's score."""
    distance = ("distance to a usable line unknown" if pd.isna(site.dist_usable_line_km) else
                f"{site.usable_line_kv:.0f} kV line touches or crosses the site"
                if site.dist_usable_line_km == 0 else
                f"{site.dist_usable_line_km:.1f} km to the nearest usable line "
                f"({site.usable_line_kv:.0f} kV)")
    mix = {"farmland": site.agriculture_fraction, "shrub or grass": site.shrub_grass_fraction,
           "barren": site.barren_fraction}
    return {
        "grid": distance,
        "size": f"{site.acres:.0f} connected acres, roughly {site.mw_low:.0f}-{site.mw_high:.0f} MW",
        "slope": f"average slope {site.mean_slope:.1f}%",
        "shape": f"{site.compactness / SHAPE_BEST:.0%} as compact as a square",
        "land": ", ".join(f"{share:.0%} {name}" for name, share in mix.items() if share >= 0.005),
        "energy": ("yield unknown" if pd.isna(site.tracking_kwh_per_kwdc) else
                   f"{site.tracking_kwh_per_kwdc:,.0f} kWh a year per kW of panels"),
    }


def pause_warning(site, today):
    """The local solar pause, or None if it doesn't apply."""
    if today >= PAUSE_ENDS:
        return None
    if pd.isna(site.paused_fraction):
        return "town unknown, so local solar pauses weren't checked"
    if site.paused_fraction == 0:
        return None
    # A site can cross a town line, and then only part of it is affected.
    where = ("the site is" if site.paused_fraction > 0.995 else
             f"{max(site.paused_fraction, 0.01):.0%} of the site is")
    return (f"{where} in a town where new state solar approvals are paused until "
            f"{PAUSE_ENDS:%B} {PAUSE_ENDS.day}, {PAUSE_ENDS.year}, "
            "except on land zoned commercial or industrial")


def solar_farm_warning(site):
    """The site is already partly or fully built on, or None if it isn't."""
    if pd.isna(site.solar_farm_fraction):
        return "existing solar farms weren't checked"
    if site.solar_farm_fraction < SOLAR_FARM_WARNING:
        return None
    return (f"already a solar farm on at least {site.solar_farm_fraction:.0%} of the site "
            f"({site.solar_farms})")


def road_split_warning(site):
    """Mapped roads leave no single piece as big as the project's minimum, or None.
    Lanes checked by eye don't count as roads (CHECKED_LANES in roads_buildings.py).
    A site may span roads (see contiguity.py), and some mapped "roads" are farm lanes
    a project could cross. So this means "check", not "rule out"."""
    piece = site.largest_piece_lanes_ok_acres
    if pd.isna(piece):
        return "road splits weren't checked"
    min_acres = PROJECT_PROFILES[site.profile]["min_contiguous_acres"]
    if piece >= min_acres:
        return None
    # 99.6 would round to "100 acres, under the 100-acre minimum".
    size = (f"just under {min_acres}" if round(piece) >= min_acres else f"about {piece:.0f}")
    return (f"mapped roads split the site, and the biggest single piece is {size} acres "
            f"(the minimum is {min_acres})")


def power_line_warning(site):
    """The usable line is unknown, too far, or farther than an unusable one. Else None."""
    if site.grid_connection != "transmission":
        return None
    if pd.isna(site.dist_usable_line_km):
        return "distance to a usable power line is unknown"
    # The nearest line of any voltage is closer, so its voltage must be out of range.
    unusable_closer = site.dist_tx_km < site.dist_usable_line_km - 0.001   # 1 m, for rounding
    limit = PROJECT_PROFILES[site.profile]["max_grid_distance_km"]
    if site.dist_usable_line_km > limit:
        # contiguity.py keeps sites by their distance to any line, so this can happen.
        extra = (f", and the closer {site.tx_voltage_kv:.0f} kV line needs a costly substation"
                 if unusable_closer else "")
        return (f"nearest usable line ({site.usable_line_kv:.0f} kV) is {site.dist_usable_line_km:.1f} km "
                f"away, past the {limit} km limit{extra}")
    if unusable_closer:
        return (f"nearest line is {site.tx_voltage_kv:.0f} kV, which is costly to connect to, and the "
                f"nearest usable one ({site.usable_line_kv:.0f} kV) is {site.dist_usable_line_km:.1f} km away")
    return None


def warnings(site):
    """Things to check before trusting the score."""
    found = []
    solar_farm = solar_farm_warning(site)
    if solar_farm:   # first, because it can rule a site out by itself
        found.append(solar_farm)
    pause = pause_warning(site, date.today())
    if pause:
        found.append(pause)
    road_split = road_split_warning(site)
    if road_split:
        found.append(road_split)
    if site.flood_risk_unknown:
        found.append(f"flood risk unknown for {max(site.flood_unmapped_fraction, 0.01):.0%} of the site")
    if site.other_protected_fraction >= PROTECTED_WARNING:
        found.append(f"{site.other_protected_fraction:.0%} is on the protected-land list, "
                     "possibly under an easement")
    if site.barren_fraction >= BARREN_WARNING:
        found.append("mapped as barren, so check what is really there")
    power_line = power_line_warning(site)
    if power_line:
        found.append(power_line)
    return found


def add_soils(summary, soils):
    """Farmland soil facts, shown beside the score but never part of it. Nearly
    every Connecticut site is good farm soil, so it says how hard a site is to
    permit, not which site is best. The state rule is in farmland_soils.py."""
    summary = summary.merge(soils, on="site_id", how="left")
    summary["soil_note"] = [
        "farmland soil unknown" if pd.isna(site.prime_fraction) else
        f"{site.prime_fraction:.0%} prime farmland soil ({site.prime_acres:.0f} acres), "
        f"{site.statewide_fraction:.0%} statewide importance"
        for site in summary.itertuples()]
    return summary


def habitat_group(site):
    """Which of the HABITAT_NOTES fits. Distance 0 means it overlaps or touches."""
    if pd.isna(site.nddb_fraction):
        return "not checked"
    if site.nddb_distance_km == 0:
        return "inside or touching"
    # Checked, but no distance = nothing found within the search range.
    return "close" if site.nddb_distance_km <= HABITAT_CLOSE_KM else "farther away"


def add_habitat(summary, habitat):
    """The rare species group and its explanation, never part of the score."""
    summary = summary.merge(habitat, on="site_id", how="left")
    summary["habitat_group"] = [habitat_group(site) for site in summary.itertuples()]
    summary["habitat_note"] = summary["habitat_group"].map(HABITAT_NOTES)
    return summary.drop(columns=["nddb_fraction", "nddb_distance_km"])


def score_sites(sites, profile_name):
    """Returns (summary with one row per site, details with one row per site and
    variable, the 0-1 scores)."""
    assert sum(WEIGHTS.values()) == 100, "WEIGHTS must add up to 100"
    scores = variable_scores(sites, PROJECT_PROFILES[profile_name])
    ranks = scores.apply(rank)

    summary = sites[["site_id", "profile", "town", "latitude", "longitude", "acres"]].copy()
    summary.insert(3, "rank", rank(total_score(scores, WEIGHTS)))
    summary.insert(4, "score", total_score(scores, WEIGHTS))
    found = [warnings(site) for site in sites.itertuples()]
    summary["warning_count"] = [len(w) for w in found]
    summary["warnings"] = ["; ".join(w) for w in found]
    for name in WEIGHTS:
        summary[f"{name}_score"] = scores[name] * 100

    details = []
    for i, site in zip(sites.index, sites.itertuples()):
        for name, fact in facts(site).items():
            details.append((site.site_id, profile_name, name, scores.at[i, name] * 100,
                            ranks.at[i, name], WEIGHTS[name], scores.at[i, name] * WEIGHTS[name],
                            f"{LABELS[name]}: {fact}"))
    details = pd.DataFrame(details, columns=[
        "site_id", "profile", "variable", "variable_score", "variable_rank",
        "weight", "points", "explanation"])
    summary = summary.sort_values(["rank", "site_id"], ignore_index=True)
    return summary, details, scores


def test_weights(scores, change=WEIGHT_CHANGE, top_n=TOP_N):
    """Move each weight up and down, one at a time, and compare the rankings."""
    base = rank(total_score(scores, WEIGHTS))
    base_top = set(base[base <= top_n].index)
    rows = []
    for name in WEIGHTS:
        for factor in (1 - change, 1 + change):
            changed = {**WEIGHTS, name: WEIGHTS[name] * factor}
            new = rank(total_score(scores, changed))
            rows.append((name, round((factor - 1) * 100), changed[name],
                         len(base_top & set(new[new <= top_n].index)),
                         bool((new[base == 1] == 1).all()),
                         (new - base).abs().max(), base.corr(new)))
    return pd.DataFrame(rows, columns=[
        "variable", "change_percent", "points_before_rescaling", f"same_top_{top_n}",
        "same_first_place", "biggest_rank_move", "rank_correlation"])


def replace_profile_rows(df, table, conn, profile_name):
    """Replace only this profile's rows, so both profiles can sit side by side."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (table,)).fetchone():
        conn.execute(f"DELETE FROM {table} WHERE profile = ?", (profile_name,))
        # A table saved by an older version may lack a newer column. The other
        # profile's rows get NULL there until that profile is run again.
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for column in df.columns.difference(existing, sort=False):
            kind = "REAL" if pd.api.types.is_numeric_dtype(df[column]) else "TEXT"
            conn.execute(f'ALTER TABLE {table} ADD COLUMN "{column}" {kind}')
    df.to_sql(name=table, con=conn, if_exists="append", index=False)


def read_site_facts(table, columns, step, conn, profile_name):
    """site_id plus some columns from another per-site table. No table -> no
    rows, so the merge that follows leaves those facts unknown."""
    columns = ["site_id", *columns]
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (table,)).fetchone():
        print(f"No {table} table, so those facts are unknown. Run {step}'s step first.")
        return pd.DataFrame(columns=columns)
    return pd.read_sql(f"SELECT {', '.join(columns)} FROM {table} WHERE profile = ?", conn,
                       params=(profile_name,))


def send_scores_to_db(db_path="main.db", profile_name=PROJECT_SIZE, csv_path=None,
                      sites_db_path=None):
    """Score the sites table and save the ranking, the details and the weight
    test. sites_db_path lets a test read real sites but write somewhere else."""
    csv_path = csv_path or os.path.join(CACHE_DIR, f"ranked_sites_{profile_name}.csv")
    conn = sqlite3.connect(sites_db_path or db_path, timeout=60)
    sites = pd.read_sql("SELECT * FROM sites WHERE profile = ?", conn, params=(profile_name,))
    soils = read_site_facts("site_soils", ["prime_fraction", "prime_acres", "statewide_fraction",
                                           "statewide_acres"], "farmland_soils.py", conn, profile_name)
    towns = read_site_facts("site_towns", ["town", "paused_fraction"], "site_towns.py",
                            conn, profile_name)
    solar_farms = read_site_facts("site_solar_farms", ["solar_farm_fraction", "solar_farms"],
                                  "solar_farms.py", conn, profile_name)
    roads = read_site_facts("site_roads_buildings", ["largest_piece_lanes_ok_acres"],
                            "roads_buildings.py", conn, profile_name)
    lines = read_site_facts("site_usable_lines", ["dist_usable_line_km", "usable_line_kv"],
                            "usable_lines.py", conn, profile_name)
    habitat = read_site_facts("site_habitat", ["nddb_fraction", "nddb_distance_km"], "habitat.py",
                              conn, profile_name)
    conn.close()
    if sites.empty:
        raise ValueError(f"No {profile_name} sites found. Run contiguity.py's step first.")

    sites = sites.merge(towns, on="site_id", how="left")
    sites = sites.merge(solar_farms, on="site_id", how="left")
    sites = sites.merge(roads, on="site_id", how="left")
    sites = sites.merge(lines, on="site_id", how="left")
    summary, details, scores = score_sites(sites, profile_name)
    summary = add_soils(summary, soils)
    summary = add_habitat(summary, habitat)
    sensitivity = test_weights(scores)
    sensitivity.insert(0, "profile", profile_name)

    conn = sqlite3.connect(db_path, timeout=60)
    replace_profile_rows(summary, "site_scores", conn, profile_name)
    replace_profile_rows(details, "site_score_details", conn, profile_name)
    replace_profile_rows(sensitivity, "score_sensitivity", conn, profile_name)
    conn.commit()
    conn.close()

    # One line per site for a spreadsheet, with every variable explained.
    explained = details.pivot(index="site_id", columns="variable", values="explanation")
    explained = explained[list(WEIGHTS)].add_suffix("_explained").reset_index()
    # utf-8-sig: the marker Excel needs to read the file as UTF-8.
    summary.merge(explained, on="site_id", how="left").round(2).to_csv(
        csv_path, index=False, encoding="utf-8-sig")

    print(f"{profile_name}: scored {summary['score'].notna().sum()} of {len(summary)} sites")
    print(summary[["rank", "score", "town", "latitude", "longitude", "acres", "warning_count",
                   "prime_fraction", "statewide_fraction"]]
          .head(TOP_N).round(2).to_string(index=False))
    print(f"\nEach weight moved {WEIGHT_CHANGE:.0%} down and up:")
    print(sensitivity.drop(columns="profile").round(3).to_string(index=False))
    return summary, details, sensitivity


def check_scoring():
    """Made-up numbers with known answers."""
    x = pd.Series([0.5, 1, 5.5, 10, 12, np.nan])
    assert np.allclose(line(x, 10, 1), [1, 1, 0.5, 0, 0, np.nan], equal_nan=True)
    best, worst = pd.DataFrame([dict.fromkeys(WEIGHTS, 1.0)]), pd.DataFrame([dict.fromkeys(WEIGHTS, 0.0)])
    assert np.isclose(total_score(best, WEIGHTS)[0], 100) and total_score(worst, WEIGHTS)[0] == 0
    unknown = best.assign(grid=np.nan)
    assert total_score(unknown, WEIGHTS).isna().all()   # unknown never becomes 0
    only_grid = worst.assign(grid=1.0)
    assert np.isclose(total_score(only_grid, WEIGHTS)[0], WEIGHTS["grid"])
    assert list(rank(pd.Series([10.0, 30.0, 30.0]))) == [3, 1, 1]
    known = pd.DataFrame({"site_id": ["a"], "prime_fraction": [0.5], "prime_acres": [60.0],
                          "statewide_fraction": [0.25], "statewide_acres": [30.0]})
    noted = add_soils(pd.DataFrame({"site_id": ["a", "b"]}), known)["soil_note"]
    assert noted[0].startswith("50% prime") and noted[1] == "farmland soil unknown"
    def split(acres):
        return road_split_warning(pd.Series({"largest_piece_lanes_ok_acres": acres,
                                             "profile": "utility"}))
    assert split(100.0) is None and "weren't checked" in split(np.nan)
    assert "about 83 acres" in split(82.5001) and "just under 100 acres" in split(99.63)
    def power(any_km, usable_km):
        return power_line_warning(pd.Series({
            "grid_connection": "transmission", "profile": "utility", "dist_tx_km": any_km,
            "tx_voltage_kv": 345.0, "dist_usable_line_km": usable_km, "usable_line_kv": 115.0}))
    assert power(1.0, 1.0) is None and "is unknown" in power(1.0, np.nan)
    assert power(0.19, 2.35).endswith("(115 kV) is 2.4 km away")
    assert "past the 10 km limit, and the closer 345" in power(8.6, 12.4)
    assert power(12.4, 12.4).endswith("km limit")
    near = pd.DataFrame({"site_id": list("abcde"), "nddb_fraction": [0.02, 0, 0, 0, 0],
                         "nddb_distance_km": [0, 0, HABITAT_CLOSE_KM, 0.41, np.nan]})
    noted = add_habitat(pd.DataFrame({"site_id": list("abcdef")}), near)   # "f" has no row
    assert list(noted["habitat_group"]) == ["inside or touching"] * 2 + ["close"] + [
        "farther away"] * 2 + ["not checked"]
    assert noted["habitat_note"].notna().all()
    def pause(share, today=date(2026, 12, 29)):
        return pause_warning(pd.Series({"paused_fraction": share}), today)
    assert pause(0.0) is None and pause(1.0).startswith("the site is in a town")
    assert pause(0.48).startswith("48% of the site") and pause(np.nan).startswith("town unknown")
    assert pause(1.0, today=PAUSE_ENDS) is None
    def solar_farm(share):
        return solar_farm_warning(pd.Series({"solar_farm_fraction": share, "solar_farms": "A, built 2020"}))
    assert solar_farm(0.0) is None and "weren't checked" in solar_farm(np.nan)
    assert solar_farm(0.48) == "already a solar farm on at least 48% of the site (A, built 2020)"
    print("Scoring checks passed: curves, totals, missing data, ties, soil notes, solar pause, "
          "solar farms, habitat groups, road splits, power lines")


if __name__ == "__main__":
    check_scoring()
    # Reads the real sites but writes to separate files.
    send_scores_to_db(db_path="test.db", sites_db_path="main.db",
                      csv_path=os.path.join(CACHE_DIR, "ranked_sites_test.csv"))
