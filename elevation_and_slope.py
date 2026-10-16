import math
import sqlite3
import asyncio
import httpx
import pandas as pd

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
        try:
            url = (
                f"https://epqs.nationalmap.gov/v1/json"
                f"?x={long + long_offset}&y={lat + lat_offset}&wkid=4326"
                f"&units=Meters&includeDate=false"
            )       
            async with sem:
                for attempt in range(3):
                    response = await client.get(url, timeout=10)
                    if response.status_code == 200:
                        break
                    await asyncio.sleep(int(response.headers.get("retry-after", "1")))
            print(response.status_code)
            payload = response.json()

            elevation = float(payload["value"])
            resolution = payload["resolution"]
            offset_values[key] = (elevation, resolution)
        except Exception as e:
            offset_values[key] = (None, None)
            print(type(e).__name__, e)


    return (lat, long, offset_values['center'][0], offset_values['north'][0],offset_values['south'][0], offset_values['east'][0], offset_values['west'][0])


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
        return 0.0, -1


    percent_grade = total_tilt * 100
    # Flip the y and x placement for calculating angle to account for 
    # how trig would place east as 0 degrees. We want north to be 0 degrees
    # so flip the orientation of y and x. 
    angle_rad = math.atan2(e_w, n_s)
    angle_deg = math.degrees(angle_rad)

    compass_aspect = angle_deg % 360

    return percent_grade, compass_aspect



def send_everything_to_db(grid):
    rows = asyncio.run(fetch_all_elevations(grid))
    lat, long, center, north, south, east, west = rows
    terrain_table = lat, long, slope(north, south, east, west)
    elevation_grid_df = pd.DataFrame(rows)

    conn = sqlite3.connect("main.db")

    rows.to_sql(name="elevation_grid", con=conn, if_exists="replace", index=False)
    terrain_table.to_sql(name="slope_and_aspect", con=conn, if_exists="replace", index=False)

    conn.close()


if __name__ == "__main__":
    test = slope(0, 108, 100, 103, None)
    print(test)