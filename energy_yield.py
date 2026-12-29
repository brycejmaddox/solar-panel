import asyncio
import hashlib
import json
import math
import os
import sqlite3
import httpx
import pandas as pd
from dotenv import load_dotenv

load_dotenv()   # searches this folder, then its parents, for .env

# --- Data source -------------------------------------------------------------
# PVWatts V8 (NLR, formerly NREL). Docs, checked 2026-12-29:
# https://developer.nlr.gov/docs/solar/pvwatts/v8/
# Limit: 1,000 requests per rolling hour per key. One CT run needs 456.
PVWATTS_URL = "https://developer.nlr.gov/api/pvwatts/v8.json"
CACHE_DIR = os.path.join("data", "pvwatts")   # delete it to force a re-fetch

MAX_ATTEMPTS = 4        # per request: 1 try + 3 retries
MAX_CONCURRENT = 3
MIN_REMAINING = 20      # stop before using up the key's hourly allowance
MAX_WAIT = 60           # longest Retry-After (s) we'll sit through

# --- System assumptions ------------------------------------------------------
# Screening assumptions, the same at every point so sites compare fairly.
SYSTEM_CAPACITY_KW = 1  # 1 kW DC, so annual kWh is already "kWh per kW DC"
MODULE_TYPE = 0         # Standard. Premium changed a CT test point by only 0.2%
LOSSES_PERCENT = 14     # PVWatts default: dirt, wiring, mismatch, downtime...
                        # It assumes 0% snow loss, so CT winters are optimistic.
DC_AC_RATIO = 1.34      # NLR ATB 2024's representative utility-scale plant
GROUND_COVERAGE = 0.4   # panel area / land area; PVWatts default. Sets how much
                        # rows shade each other (it affects both setups).
DATASET = "nsrdb"       # satellite-based typical-year weather on a ~4 km grid
SEARCH_RADIUS_MILES = 10  # default is 100, which could silently use weather
                          # from far away. Too far should be NULL instead.
# Not modeled: two-sided (bifacial) panels, which added ~5% at a CT test point.

# Panel direction is a design choice, so ground aspect is NOT used here.
SETUPS = {
    # Utility-scale base case. Rows run north-south (azimuth 180) with the axis
    # level (tilt 0), and panels roll east to west following the sun.
    # array_type 3 = one-axis with backtracking: rows flatten near sunrise and
    # sunset so they don't shade each other.
    "tracking": {"array_type": 3, "tilt": 0, "azimuth": 180},
    # Comparison case: open racks facing due south. 30 degrees gave within 0.1%
    # of 35 at a CT test point, with less wind load and row shading.
    "fixed": {"array_type": 0, "tilt": 30, "azimuth": 180},
}

# Capacity factors are on a DC basis: AC energy out / (DC panel rating x 8760 h).
# Developers often quote an AC basis instead: multiply by DC_AC_RATIO to convert.
COLUMNS = [
    "latitude", "longitude",
    "tracking_kwh_per_kwdc", "tracking_cf_dc_percent",
    "fixed_kwh_per_kwdc", "fixed_cf_dc_percent",
    "weather_distance_m",   # grid point -> weather grid cell PVWatts used
    "weather_source",
]


class StopRun(Exception):
    """A problem that affects every request (bad key, rate limit), so stop."""


def build_params(lat, long, setup):
    return {
        "lat": lat,
        "lon": long,
        "system_capacity": SYSTEM_CAPACITY_KW,
        "module_type": MODULE_TYPE,
        "losses": LOSSES_PERCENT,
        "dc_ac_ratio": DC_AC_RATIO,
        "gcr": GROUND_COVERAGE,
        "dataset": DATASET,
        "radius": SEARCH_RADIUS_MILES,
        **SETUPS[setup],
    }


def cache_path(params, setup):
    # The name includes a hash of every parameter, so changing an assumption
    # can't return an old answer. The API key isn't a parameter (it's a header).
    digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
    return os.path.join(CACHE_DIR, f"{params['lat']}_{params['lon']}_{setup}_{digest}.json")


def parse_result(payload):
    """Return (kWh per kW DC, capacity factor %, distance m, source).
    Raises ValueError, KeyError or TypeError if the content isn't usable."""
    if payload.get("errors"):
        raise ValueError(f"PVWatts errors: {payload['errors']}")
    energy = float(payload["outputs"]["ac_annual"]) / SYSTEM_CAPACITY_KW
    capacity_factor = float(payload["outputs"]["capacity_factor"])
    if not (math.isfinite(energy) and energy > 0
            and math.isfinite(capacity_factor) and 0 < capacity_factor < 100):
        raise ValueError(f"implausible output: {energy} kWh, {capacity_factor}%")
    station = payload["station_info"]
    return energy, capacity_factor, float(station["distance"]), station["weather_data_source"]


async def pvwatts_call(client, lat, long, setup, sem, delay, budget):
    """One point, one setup. Returns parse_result()'s tuple, or None on failure."""
    params = build_params(lat, long, setup)
    path = cache_path(params, setup)
    try:
        with open(path, encoding="utf-8") as f:
            return parse_result(json.load(f))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass   # not cached (or damaged), so fetch it

    await asyncio.sleep(delay)
    last_error = None
    for attempt in range(MAX_ATTEMPTS):
        wait = 2 ** attempt   # 1s, 2s, 4s
        try:
            # Hold the semaphore only during the request, not between retries.
            async with sem:
                if budget["remaining"] < MIN_REMAINING:
                    raise StopRun("Hourly rate limit nearly used up.")
                response = await client.get(PVWATTS_URL, params=params)
            budget["remaining"] = float(
                response.headers.get("x-ratelimit-remaining", budget["remaining"]))

            if response.status_code in (401, 403):
                raise StopRun("API key rejected. Check NREL_API_KEY in .env.")
            if response.status_code == 429:
                retry_after = response.headers.get("retry-after", "")
                if not retry_after.isdigit() or int(retry_after) > MAX_WAIT:
                    raise StopRun("Rate limit hit.")
                wait = max(wait, int(retry_after))
            elif 400 <= response.status_code < 500 and response.status_code != 408:
                # Our request is wrong or there's no data: retrying can't help.
                print(f"No result at ({lat}, {long}) {setup}: "
                      f"HTTP {response.status_code} {response.text[:300]}")
                return None
            response.raise_for_status()
            payload = response.json()
            result = parse_result(payload)   # a 200 with bad content raises here
        except (httpx.TransportError, httpx.HTTPStatusError,
                ValueError, KeyError, TypeError, AttributeError) as e:
            last_error = f"{type(e).__name__}: {e}"
            if attempt < MAX_ATTEMPTS - 1:
                await asyncio.sleep(wait)
            continue

        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return result

    print(f"Gave up after {MAX_ATTEMPTS} attempts at ({lat}, {long}) {setup}: {last_error}")
    return None


async def fetch_all_yields(grid):
    api_key = os.getenv("NREL_API_KEY")
    if not api_key:
        raise StopRun("NREL_API_KEY is missing from .env.")
    sem = asyncio.Semaphore(MAX_CONCURRENT)
    budget = {"remaining": math.inf}   # updated from each response's headers
    # The key goes in a header, not the URL, because URLs end up in logs and
    # error messages. Redirects stay off so the header can't reach another host.
    async with httpx.AsyncClient(headers={"X-Api-Key": api_key.strip()},
                                 follow_redirects=False, timeout=60) as client:
        # Unlike gather, a TaskGroup cancels the other tasks if one raises.
        async with asyncio.TaskGroup() as group:
            tasks = {}
            for lat, long in grid:
                for setup in SETUPS:
                    tasks[lat, long, setup] = group.create_task(pvwatts_call(
                        client, lat, long, setup, sem, len(tasks) * 0.2, budget))

    rows = []
    for lat, long in grid:
        tracking = tasks[lat, long, "tracking"].result()
        fixed = tasks[lat, long, "fixed"].result()
        weather = (tracking or fixed or (None,) * 4)[2:]   # same for both setups
        rows.append((lat, long, *(tracking or (None,) * 4)[:2],
                     *(fixed or (None,) * 4)[:2], *weather))
    return rows


def send_energy_yield_to_db(grid, db_path="main.db"):
    rows = None
    # except* handles errors from a TaskGroup, which arrive bundled in a group.
    try:
        rows = asyncio.run(fetch_all_yields(grid))
    except* StopRun as stopped:
        # Finished answers are cached, so a later run picks up where this ended.
        print(f"Stopped, {db_path} not changed: {stopped.exceptions[0]} "
              "Fix it or wait an hour, then run again.")
    if rows is None:
        return
    energy_yield_df = pd.DataFrame(rows, columns=COLUMNS)

    # Wait up to 60 s if another program is writing to the database.
    conn = sqlite3.connect(db_path, timeout=60)
    energy_yield_df.to_sql(name="energy_yield", con=conn, if_exists="replace", index=False)
    print(pd.read_sql(
        "SELECT COUNT(*) AS points, "
        "SUM(tracking_kwh_per_kwdc IS NULL) AS null_tracking, "
        "SUM(fixed_kwh_per_kwdc IS NULL) AS null_fixed, "
        "ROUND(AVG(tracking_kwh_per_kwdc)) AS avg_tracking, "
        "ROUND(AVG(fixed_kwh_per_kwdc)) AS avg_fixed FROM energy_yield", conn))
    conn.close()


if __name__ == "__main__":
    test_grid = [
        (41.683333, -72.921444),   # Bristol area: inland
        (40.983333, -73.521444),   # southwest corner: Long Island Sound
        (41.883333, -73.321444),   # northwest hills, near Cornwall
    ]
    # Write to a separate file so a test run never replaces real data in main.db
    send_energy_yield_to_db(test_grid, db_path="test.db")
    conn = sqlite3.connect("test.db")
    print(pd.read_sql("SELECT * FROM energy_yield", conn).round(2).to_string())
    conn.close()
