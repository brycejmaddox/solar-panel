import math
import sqlite3
import asyncio
import httpx
import pandas as pd

MAX_ATTEMPTS = 4  # per elevation lookup: 1 try + 3 retries

async def elevation_call(client, lat, long, sem, delay):
   
    offsets = {
        "center": (0, 0),
        "north": (0.0009, 0),
        "south": (-0.0009, 0),
        "east": (0, 0.0012),
        "west": (0, -0.0012),
    }
    offset_values = {}
    await asyncio.sleep(delay)
    for key, (lat_offset, long_offset) in offsets.items():
        point_lat = round(lat + lat_offset, 6)
        point_long = round(long + long_offset, 6)
        url = (
            f"https://epqs.nationalmap.gov/v1/json"
            f"?x={point_long}&y={point_lat}&wkid=4326"
            f"&units=Meters&includeDate=false"
        )
        elevation = None
        last_error = None
        # Retry until we get a usable number, not just until the status is 200:
        # EPQS sometimes answers 200 with an error message or an empty body.
        for attempt in range(MAX_ATTEMPTS):
            try:
                # Hold the semaphore only during the request, not while
                # sleeping between retries, so other points aren't blocked.
                async with sem:
                    # USGS can take 20s+ per request when busy; a short
                    # timeout turns slow-but-valid answers into failures.
                    response = await client.get(url, timeout=60)
                response.raise_for_status()      # 4xx/5xx -> HTTPStatusError
                payload = response.json()        # error text -> ValueError
                elevation = float(payload["value"])  # no "value" -> KeyError
                break
            except (httpx.TransportError, httpx.HTTPStatusError,
                    ValueError, KeyError, TypeError) as e:
                last_error = f"{type(e).__name__}: {e}"
                if attempt < MAX_ATTEMPTS - 1:
                    await asyncio.sleep(2 ** attempt)   # 1s, 2s, 4s
        else:
            print(f"Gave up after {MAX_ATTEMPTS} attempts at ({point_lat}, {point_long}) {key}: {last_error}")

        # -1000000 is EPQS's no-data value. Open water (e.g. Long Island
        # Sound) comes back as exactly 0.0, which would otherwise look like
        # perfectly flat land, so treat it as missing too. Real land is
        # never exactly 0.0 (values have ~9 decimals). Lakes still return
        # a flat surface elevation; the land cover layer must filter those.
        if elevation is not None and (elevation < -50 or elevation > 1000 or elevation == 0.0):
            elevation = None
        offset_values[key] = elevation

    return (lat, long, offset_values['center'], offset_values['north'], offset_values['south'], offset_values['east'], offset_values['west'])


async def fetch_all_elevations(grid):
    sem = asyncio.Semaphore(5)
    async with httpx.AsyncClient(follow_redirects=True) as client:
        tasks = [elevation_call(client, lat, long, sem, i * 0.2) for i, (lat, long) in enumerate(grid)]
        results = await asyncio.gather(*tasks)
        return results

def slope(north, south, east, west):
    
   
    if None in (north, south, east, west):
        return None, None
    n_s = (north - south) / 200

    e_w = (east - west) / 200

    total_tilt = math.hypot(n_s,e_w)
    if total_tilt == 0:
        return 0.0, None


    percent_grade = total_tilt * 100
    # Flip the y and x placement for calculating angle to account for 
    # how trig would place east as 0 degrees. We want north to be 0 degrees
    # so flip the orientation of y and x. 
    angle_rad = math.atan2(-e_w, -n_s)
    angle_deg = math.degrees(angle_rad)

    compass_aspect = angle_deg % 360

    return percent_grade, compass_aspect



def send_terrain_to_db(grid, db_path="main.db"):
    rows = asyncio.run(fetch_all_elevations(grid))
    terrain_table = [
        (lat, long, *slope(north, south, east, west))
        for lat, long, center, north, south, east, west in rows
    ]
    
    elevation_grid_df = pd.DataFrame(rows, columns=[
        "latitude", "longitude", "center", "north", "south", "east", "west"])
    terrain_table_df = pd.DataFrame(terrain_table, columns= ["latitude", "longitude", "percent_grade", "compass_aspect"])

    conn = sqlite3.connect(db_path)

    elevation_grid_df.to_sql(name="elevation_grid", con=conn, if_exists="replace", index=False)
    terrain_table_df.to_sql(name="slope_and_aspect", con=conn, if_exists="replace", index=False)

    print(pd.read_sql(
        "SELECT COUNT(*) AS points, SUM(percent_grade IS NULL) AS null_slope "
        "FROM slope_and_aspect", conn))
    # print("elevation data:")
    # print(pd.read_sql("SELECT * FROM elevation_grid", conn))
    # print("elevation where null:")
    # print(pd.read_sql("SELECT COUNT(*) FROM elevation_grid WHERE COALESCE(center, north, south, east, west)  IS NULL", conn))\

    # print("slope and aspect data:")
    # print(pd.read_sql("SELECT * FROM slope_and_aspect", conn))
    # print("elevation where null:")
    # print(pd.read_sql("SELECT COUNT(*) FROM slope_and_aspect WHERE COALESCE(percent_grade, compass_aspect)  IS NULL", conn))\


    conn.close()


if __name__ == "__main__":
    test_grid = [
    (41.683333, -72.921444),   # Bristol area: inland, known values
    (40.983333, -73.521444),   # southwest corner: Long Island Sound
    (41.883333, -73.321444),   # northwest hills, near Cornwall
]
    # Write to a separate file so a test run never replaces real data in main.db
    send_terrain_to_db(test_grid, db_path="test.db")