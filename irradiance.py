import sqlite3
import pandas as pd
import os
from dotenv import load_dotenv
from io import StringIO
import asyncio
import httpx
load_dotenv()


NREL_API_KEY = os.getenv("NREL_API_KEY")
NREL_EMAIL = os.getenv("NREL_EMAIL")
NREL_NAME = os.getenv("NREL_NAME")
url = f"https://developer.nlr.gov/api/nsrdb/v2/solar/nsrdb-GOES-conus-v4-0-0-download.csv?api_key={NREL_API_KEY}"

spacing = 2

# Function that makes the asynchronous calls and return coordinates + average GHI
async def fetch_data(client, lat, long, sem, delay):
    try: 
        payload = {
            "names": "2023",
            "leap_day": "false",
            "interval": "60",
            "utc": "false",
            "full_name": NREL_NAME,
            "email": NREL_EMAIL, 
            "affiliation": "NREL",
            "mailing_list": "true",
            "reason": "Academic",
            "attributes": "ghi",
            "wkt": f"POINT({long} {lat})"
            }
            
        headers = {
            'content-type': "application/x-www-form-urlencoded",
            'cache-control': "no-cache"
            }
        await asyncio.sleep(delay)
        async with sem:
            for attempt in range(3):
                response = await client.post(url, data=payload, headers=headers)
                if response.status_code != 429:
                    break
                await asyncio.sleep(int(response.headers.get("retry-after", "1")))
                print("Rerun needed")
        print(response.status_code, response.headers.get("location"), response.headers.get("retry-after"))
        df = pd.read_csv(StringIO(response.text), skiprows=2)
        filtered_zeros = df[df['GHI'] > 0]
        avg_GHI = filtered_zeros['GHI'].mean()
        return (lat, long, avg_GHI)
    except Exception as e:
        print(type(e).__name__, e)
        return (lat, long, None)
        

# Main function to initiate fetch_data collect data from asynchronous calls
async def fetch_all(grid):
    # Limit how many API calls can be running at once
    sem= asyncio.Semaphore(3)
    async with httpx.AsyncClient(follow_redirects=True) as client:
        # Collect return values from fect_data in list
        tasks = [fetch_data(client, lat, long, sem, i * spacing) for i, (lat, long) in enumerate(grid)]
        results = await asyncio.gather(*tasks)
        return results



def send_irr_to_db(grid, db_path="main.db"):
    irr_grid = asyncio.run(fetch_all(grid))

    irr_grid_df = pd.DataFrame(irr_grid, columns=["latitude", "longitude", "ghi"])

    # Transfer DataFrame to sql to make querying easier
    conn = sqlite3.connect(db_path)

    irr_grid_df.to_sql(name="ghi_grid", con=conn, if_exists="replace", index=False )
    print(pd.read_sql("SELECT * FROM ghi_grid", conn))
    print(pd.read_sql("SELECT COUNT(*) FROM ghi_grid", conn))
    conn.close()
    



if __name__ == "__main__":
    test_grid = [
        (40.983333, -73.521444),
        (40.983333, -73.421444),
        (40.983333, -73.321444),
    ]
    # Write to a separate file so a test run never replaces real data in main.db
    send_irr_to_db(test_grid, db_path="test.db")
    