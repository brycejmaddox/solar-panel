import hashlib
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
import geopandas as gpd
import httpx
import numpy as np
import pandas as pd
import shapely
from config import PROJECT_PROFILES, PROJECT_SIZE, STATE_FIPS
from land_cover import CACHE_DIR
from scoring import replace_profile_rows

# What this step does: find how split up the land ownership is in each site. A
# parcel is one piece of property on the town's tax map. Sites are drawn from land
# conditions only, so one site can cover many parcels, and a developer needs a lease
# from each owner. These are facts to review. They don't change the score.

# --- Data source (Connecticut only) ------------------------------------------
# "Connecticut CAMA and Parcel Layer", CT GIS Office: the 2026 collection, published
# September 2026 from every town's own tax map. CC0 (free to reuse), provided "as is".
# https://geodata.ct.gov/pages/parcels
# - All 169 towns have parcel outlines. Lebanon's owner data is from 2023.
# - Parcel lines are drawn for taxes. They are not a land survey.
# - This link always serves the newest year. When a new one comes out, the download
#   stops until PARCEL_YEAR is updated, so years are never mixed up.
# Another state needs its own get_parcels() and get_owner_keys(). The measuring code
# below them works anywhere.
PARCELS_URL = ("https://services3.arcgis.com/3FL1kr7L4LvwA2Kb/arcgis/rest/services/"
               "Connecticut_CAMA_and_Parcel_Layer/FeatureServer/0/query")
PARCEL_YEAR = "2026"
# Named one by one, because the source also holds owner names and mailing addresses.
# Those must never reach data/, the database, the screen or an error message.
PARCEL_FIELDS = "OBJECTID,Town_Name,CAMA_Link,Parcel_Type,Parcel_Collection_Year"
PARCEL_PAGE = 2000   # the server's limit per request
OWNER_PAGE = 500
WORKERS = 4          # requests at once
# Many towns map their roads as one big polygon. Some label it in the type and some in
# the ID ("24800-ROW"). ROW = right of way, the strip of land a road sits on.
ROAD_WORDS = r"\b(?:ROW\d*|ROAD|PVTRD|PAPER STREET|TRAFFIC ISLAND)\b"
# What the state writes when a town hides its owners.
HIDDEN_OWNER = r"^(?:CURRENT (?:CO )?OWNER|UNKNOWN|OWNER UNKNOWN)?$"

# --- Settings ----------------------------------------------------------------
# Our estimates. Parcel lines and site edges are both a few meters off, so a site
# often clips a thin sliver of the neighbor's land. Less than this doesn't count.
MIN_PARCEL_ACRES = 1
# Some road polygons have no label. They are very narrow for their length, so anything
# with an average width below this is treated as a road.
ROAD_WIDTH_M = 25

ACRE_M2 = 4046.8564224


def query_parcels(client, **params):
    """One request to the parcel service."""
    response = client.post(PARCELS_URL, data={"where": "1=1", **params})
    response.raise_for_status()
    result = response.json()
    if "error" in result:   # this server reports errors with status 200
        raise RuntimeError(f"Parcel query failed with code {result['error'].get('code')}")
    return result


def parcels_in_box(client, box):
    """All parcels touching a box, checked against the server's own count."""
    area = {"geometry": ",".join(map(str, box)), "inSR": 4326,
            "geometryType": "esriGeometryEnvelope", "spatialRel": "esriSpatialRelIntersects"}
    expected = query_parcels(client, **area, returnCountOnly="true", f="json")["count"]
    features = []
    while len(features) < expected:
        page = query_parcels(client, **area, outFields=PARCEL_FIELDS, outSR=4326, f="geojson",
                             orderByFields="OBJECTID", resultOffset=len(features),
                             resultRecordCount=PARCEL_PAGE)["features"]
        if not page:   # missing parcels would look like land nobody owns
            raise RuntimeError(f"Parcels: got {len(features)} of {expected}")
        features += page
    return features


def get_parcels(outlines):
    """Parcels around the sites, without owners, cached in data/. The file name holds a
    fingerprint of the sites, so new sites trigger a new download. Returns object_id,
    link (the town's own ID), is_road and the outline."""
    boxes = sorted(map(tuple, outlines.to_crs("EPSG:4326").bounds.round(5).to_numpy().tolist()))
    key = hashlib.sha256(repr(boxes).encode()).hexdigest()[:10]
    path = os.path.join(CACHE_DIR, f"parcels_{STATE_FIPS}_{PARCEL_YEAR}_{key}.gpkg")
    if not os.path.exists(path):
        print(f"Downloading parcels around {len(boxes)} sites (one-time)...")
        with (httpx.Client(timeout=60, transport=httpx.HTTPTransport(retries=3)) as client,
              ThreadPoolExecutor(WORKERS) as pool):
            found = list(pool.map(lambda box: parcels_in_box(client, box), boxes))
        # Neighboring boxes overlap, so the same parcel can arrive twice.
        unique = {f["properties"]["OBJECTID"]: f for part in found for f in part}
        parcels = gpd.GeoDataFrame.from_features(list(unique.values()), crs="EPSG:4326")
        years = set(parcels["Parcel_Collection_Year"])
        if years != {PARCEL_YEAR}:
            raise RuntimeError(f"Expected {PARCEL_YEAR} parcels, got {years}. Check the "
                               "source notes, then update PARCEL_YEAR.")
        parcels["geometry"] = parcels.make_valid()   # a few outlines cross themselves
        parcels.rename(columns={"OBJECTID": "object_id"}).to_file(path)
    parcels = gpd.read_file(path).to_crs(outlines.crs)
    parcels = parcels.rename(columns={"CAMA_Link": "link"})
    labels = parcels["Parcel_Type"].fillna("") + " " + parcels["link"].fillna("")
    parcels["is_road"] = labels.str.upper().str.replace("_", " ").str.contains(ROAD_WORDS)
    return parcels[["object_id", "link", "is_road", "geometry"]]


def clean_names(names):
    """One key per owner. Case, punctuation and word order are ignored, so "Doe, Jane"
    and "JANE DOE" match. Missing and hidden names become None."""
    names = pd.Series(names, dtype=object).fillna("").astype(str).str.upper()
    names = names.str.replace(r"[^A-Z0-9]+", " ", regex=True).str.strip()
    names = names.mask(names.str.contains(HIDDEN_OWNER))
    return names.map(lambda name: " ".join(sorted(name.split())), na_action="ignore")


def get_owner_keys(parcels):
    """object_id -> cleaned owner name. In memory only: never save or print this. The
    caller keeps just the counts."""
    links = parcels.set_index("object_id")["link"]
    ids = [int(i) for i in links.index]
    found = []
    with httpx.Client(timeout=60, transport=httpx.HTTPTransport(retries=3)) as client:
        for start in range(0, len(ids), OWNER_PAGE):
            batch = ids[start:start + OWNER_PAGE]
            features = query_parcels(client, objectIds=",".join(map(str, batch)), f="json",
                                     outFields="OBJECTID,CAMA_Link,Owner",
                                     returnGeometry="false")["features"]
            found += [f["attributes"] for f in features]
    found = pd.DataFrame(found, columns=["OBJECTID", "CAMA_Link", "Owner"]).set_index("OBJECTID")
    # The server may renumber parcels when it updates. Then the names would belong to
    # the wrong land.
    same = found["CAMA_Link"].reindex(ids).fillna("") == links.fillna("")
    if len(found) != len(ids) or not same.all():
        raise RuntimeError("The parcel service changed since the parcels were cached. "
                           "Delete the parcels file in data/ and run this again.")
    return clean_names(found["Owner"])


# --- Measuring (works for any state) -----------------------------------------

def prepare_parcels(parcels):
    """One row per property, with unlabeled roads marked."""
    parcels = parcels.copy()
    # A property split by a road can be two polygons with one ID. It is one parcel.
    own_id = "object " + parcels["object_id"].astype(str)
    parcels["link"] = parcels["link"].fillna(own_id)
    parcels = parcels.dissolve("link", aggfunc={"object_id": "min", "is_road": "any"})
    # For a long strip, area / half the perimeter is about its width.
    parcels["is_road"] |= 2 * parcels.area / parcels.length < ROAD_WIDTH_M
    return parcels.reset_index()


def split_site(area, parcels):
    """Give every bit of a site to at most one parcel. Returns the parcels touching it
    with `overlap` (all their land in the site) and `share` (what is left after
    parcels before them took theirs), in square meters."""
    touching = parcels.iloc[parcels.sindex.query(area, predicate="intersects")].copy()
    touching["size"] = touching.area
    # Smallest first: a small lot drawn on top of a big one is the more exact outline.
    # Stacked condo units share one outline, so the first takes it and the rest get 0.
    # Roads go last, in case a town's road polygon was drawn across the lots.
    touching = touching.sort_values(["is_road", "size", "object_id"])
    pieces = touching.intersection(area)
    taken, shares = shapely.Polygon(), []
    for piece in pieces:
        shares.append(piece.difference(taken).area)
        taken = taken.union(piece)
    return touching.assign(overlap=pieces.area, share=shares)


def parcels_needed(acres, target):
    """How many of the largest parcels add up to the target. NaN if all of them
    together fall short."""
    totals = np.sort(np.asarray(acres, dtype=float))[::-1].cumsum()
    enough = np.flatnonzero(totals >= target)
    return enough[0] + 1 if len(enough) else np.nan


def measure_sites(outlines, parcels, min_acres):
    """One row per site, plus the object_ids whose owners would have to agree."""
    parcels = prepare_parcels(parcels)
    rows, signers = [], {}
    for site in outlines.itertuples():
        total = site.geometry.area
        found = split_site(site.geometry, parcels)
        lots = found[~found["is_road"]]
        counted = lots["share"] >= MIN_PARCEL_ACRES * ACRE_M2
        acres = lots["share"][counted] / ACRE_M2
        # By overlap, not share, so every owner in a condo stack is counted.
        signers[site.site_id] = lots["object_id"][
            lots["overlap"] >= MIN_PARCEL_ACRES * ACRE_M2].tolist()
        rows.append({
            "site_id": site.site_id,
            "parcel_count": int(counted.sum()),
            "largest_parcel_acres": acres.max(),   # NaN if no parcel counts
            "largest_parcel_fraction": acres.max() * ACRE_M2 / total,
            # They may not touch each other, so this is the best case. NaN means the
            # counted parcels fall short, which happens at sites just over the minimum.
            "parcels_for_min_acres": parcels_needed(acres, min_acres),
            # These three plus the counted parcels add up to the whole site.
            "sliver_fraction": lots["share"][~counted].sum() / total,
            "road_parcel_fraction": found["share"][found["is_road"]].sum() / total,
            "unmapped_fraction": max(0.0, 1 - found["share"].sum() / total)})
    return pd.DataFrame(rows), signers


def count_owners(signers, owner_keys):
    """Distinct owners per site, and how many parcels have no usable owner name.

    Treat the count as an estimate. A person and their farm company count as two, and
    two spellings can too: in the 2026 data, 11 of the 138 owners share a mailing
    address with another owner of the same site. Unknown owners are not in the count."""
    rows = []
    for site_id, ids in signers.items():
        keys = owner_keys.reindex(ids)
        # No name at all means unknown, not zero owners.
        rows.append((site_id, keys.nunique() if keys.notna().any() else np.nan,
                     int(keys.isna().sum())))
    return pd.DataFrame(rows, columns=["site_id", "owner_count", "owner_unknown_count"])


def send_parcels_to_db(db_path="main.db", profile_name=PROJECT_SIZE, gpkg_path=None,
                       sites_db_path=None):
    """Write the site_parcels table. sites_db_path lets a test read real sites but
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
    # EPSG:5070 is an equal-area map, so shares of land are measured correctly.
    outlines = outlines.to_crs("EPSG:5070")
    parcels = get_parcels(outlines)
    df, signers = measure_sites(outlines, parcels,
                                PROJECT_PROFILES[profile_name]["min_contiguous_acres"])
    wanted = parcels[parcels["object_id"].isin({i for ids in signers.values() for i in ids})]
    # The names live only inside this call.
    df = df.merge(count_owners(signers, get_owner_keys(wanted)), on="site_id")
    df.insert(1, "profile", profile_name)

    conn = sqlite3.connect(db_path, timeout=60)
    replace_profile_rows(df, "site_parcels", conn, profile_name)
    conn.commit()
    conn.close()
    print(f"{profile_name}: {len(df)} sites, {df['parcel_count'].min()} to "
          f"{df['parcel_count'].max()} parcels each (middle: {df['parcel_count'].median():.0f})")
    return df


def check_parcels():
    """Made-up shapes with known answers. The site is 1000 x 1000 m, about 247 acres."""
    def box(*corners):
        return shapely.box(*corners)
    site = gpd.GeoDataFrame({"site_id": ["a"]}, geometry=[box(0, 0, 1000, 1000)], crs="EPSG:5070")
    shapes = [
        ("big", False, box(0, 0, 500, 1000)),          # left half
        ("small", False, box(400, 0, 500, 500)),       # drawn on top of big
        ("split", False, box(520, 0, 1000, 300)),      # one property in two polygons
        ("split", False, box(520, 300, 1000, 500)),
        ("condo1", False, box(520, 500, 1000, 700)),   # three units, one outline
        ("condo2", False, box(520, 500, 1000, 700)),
        (None, False, box(520, 500, 1000, 700)),
        ("sliver", False, box(998, 700, 1500, 1000)),  # 2 m of a neighbor
        ("strip", False, box(500, -900, 520, 1900)),   # a road with no label
        ("labeled", True, box(520, 700, 998, 800))]    # a road with one; the rest is unmapped
    links, roads, geometry = zip(*shapes)
    parcels = gpd.GeoDataFrame({"object_id": range(len(shapes)), "link": links, "is_road": roads},
                               geometry=list(geometry), crs="EPSG:5070")
    df, signers = measure_sites(site, parcels, min_acres=100)
    row = df.iloc[0]
    assert row["parcel_count"] == 4   # big, small, split, and one for the condo stack
    assert np.isclose(row["largest_parcel_fraction"], 0.45)   # big minus small
    assert np.isclose(row["largest_parcel_acres"], 450_000 / ACRE_M2)
    assert row["parcels_for_min_acres"] == 1
    assert np.isclose(row["sliver_fraction"], 0.0006)
    assert np.isclose(row["road_parcel_fraction"], 0.02 + 0.0478)
    assert np.isclose(row["unmapped_fraction"], 0.478 * 0.2)
    counted = 0.45 + 0.05 + 0.24 + 0.096
    assert np.isclose(counted + row[["sliver_fraction", "road_parcel_fraction",
                                     "unmapped_fraction"]].sum(), 1)
    assert sorted(signers["a"]) == [0, 1, 2, 4, 5, 6]   # every condo unit's owner signs

    # Two parcels under one owner, one hidden name, one missing.
    keys = clean_names(pd.Series(["Doe, Jane", "JANE  DOE", "Farm LLC", "Current Owner", None, " "],
                                 index=[0, 1, 2, 4, 5, 6]))
    owners = count_owners({**signers, "hidden": [4, 5]}, keys).set_index("site_id")
    assert owners.loc["a", "owner_count"] == 2 and owners.loc["a", "owner_unknown_count"] == 3
    assert np.isnan(owners.loc["hidden", "owner_count"])   # unknown never becomes 0

    nothing = measure_sites(site, parcels[parcels["link"] == "sliver"], 100)[0].iloc[0]
    assert nothing["parcel_count"] == 0 and np.isnan(nothing["largest_parcel_acres"])
    assert np.isclose(nothing["unmapped_fraction"], 0.9994)
    assert parcels_needed([10, 60, 45], 100) == 2 and np.isnan(parcels_needed([10, 60], 100))
    print("Parcel checks passed: overlaps, condo stacks, split lots, roads, slivers, gaps, owners")


if __name__ == "__main__":
    check_parcels()
    # Reads the real sites, but writes to a separate file, so a test run never
    # replaces real data in main.db
    result = send_parcels_to_db(db_path="test.db", sites_db_path="main.db")
    print(result.drop(columns="profile").round(3).to_string(index=False))
