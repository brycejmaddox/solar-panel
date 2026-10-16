# SolarScout

*Finding promising solar panel sites in Connecticut using climate and terrain data*

A Python project that uses climate and terrain data to find promising locations for ground-mounted solar panels in Connecticut. The goal is to find contiguous areas with high solar irradiance, gentle slopes, and open land.

> **Status: in progress.** The irradiance layer is complete. The terrain layer (elevation, slope, aspect) is being built. Land cover, temperature, and site ranking are planned.

## Why I built this

I started this project simply out of curiosity about solar panels, and as a way to get more hands-on practice with three things:

- **pandas**: reshaping and cleaning real API data, including a grid-shaped view of the results
- **SQL**: storing each data layer in its own SQLite table so the layers can be combined with joins
- **Asynchronous API calls**: fetching hundreds of points concurrently with `asyncio` and `httpx`, while respecting rate limits

The solar question gives these skills a concrete goal, but the project is mainly a way to learn them on real data.

## What it does

The project lays a grid of sample points over Connecticut and collects data for each point:

| Layer | Source | Status |
|---|---|---|
| Solar irradiance (GHI) | NREL/NLR National Solar Radiation Database (NSRDB) | Done |
| Elevation, slope, aspect | USGS Elevation Point Query Service | In progress |
| Land cover | NLCD | Planned |

Results are stored in a SQLite database (`main.db`), one table per layer, so the layers can be combined with SQL joins.

## How it works

1. **Grid** (`grid_calculation.py`): builds a grid of latitude/longitude points over Connecticut's bounding box at a 0.1 degree spacing (about 11 km), giving 12 rows by 19 columns, or 228 points.
2. **Irradiance** (`irradiance.py`): fetches a full year (2023) of hourly GHI for each point using asynchronous requests (`httpx` + `asyncio`), with a semaphore, staggered starts, and retry on HTTP 429. Each point is reduced to its average daytime GHI in W/m². Failed points are stored as `NULL`.
3. **Terrain** (`elevation.py`): [UPDATE with your file name] samples elevation at each grid point and at four neighbors about 100 m north, south, east, and west. Slope (percent grade) and aspect (the compass direction the ground faces downhill) are calculated from those four neighbors.
4. **Main** (`main.py`): builds the grid and runs each layer in turn.

## Design decisions

- **Field-scale slope.** Slope uses 100 m offsets so it describes the ground where panels would sit, not the surrounding hillside.
- **Raw and derived data are stored separately.** The elevation table keeps all five raw readings, and slope and aspect are calculated from it in their own table. A formula or offset change doesn't require re-fetching anything.
- **Missing data stays missing.** A failed request becomes `NULL`, never `0`, so a failed lookup can't look like perfectly flat ground or zero sunlight.
- **Daytime average.** Hours with zero GHI are excluded, so the value is average irradiance during daylight, not over the full 24 hours.

## Database tables

| Table | Columns |
|---|---|
| `ghi_grid` | `latitude`, `longitude`, `ghi` |
| `elevation_grid` (in progress) | `latitude`, `longitude`, [center, north, south, east, west] |
| `slope_and_aspect` (in progress) | `latitude`, `longitude`, [slope, aspect] |

## Setup

### Prerequisites

- Python [UPDATE: the version in your `.python-version` file or `pyproject.toml`] or newer
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- A free NLR Developer Network API key (step 3)

### 1. Clone the repository

```
git clone [UPDATE: your repo URL]
cd solarscout
```

### 2. Install dependencies

```
uv sync
```

This creates a virtual environment and installs the exact package versions listed in `uv.lock`.

### 3. Get an API key

Sign up for a free key at the [NLR Developer Network](https://developer.nlr.gov/). The solar data (NSRDB) requires a key, and the USGS elevation service does not.

### 4. Configure your environment

Copy the example file and fill in your own values:

```
cp .env.example .env
```

On Windows PowerShell, use `copy .env.example .env` instead.

Then edit `.env`:

```
NREL_API_KEY=your_key_here
NREL_NAME=Your Name
NREL_EMAIL=you@example.com
```

The NSRDB API asks for a name and email with each request. `.env` is git-ignored, so these values stay on your machine and are never committed.

### 5. Run

```
uv run main.py
```

What to expect:

- The script builds the 228-point grid, prints its size, then fetches irradiance for each point.
- Requests are paced and retried to respect the API's rate limit, so the irradiance fetch takes several minutes.
- Results are written to a local SQLite database, `main.db`, which is created in the project folder and git-ignored.
- Points where a request fails are stored as `NULL` and are never filled with a default value.

### Troubleshooting

- **A `NULL` count above zero** means some requests failed. The error type is printed for each one, and rerunning usually fixes it. The API allows about 2,000 requests per day on a free key.
- **Empty or missing values from `.env`** will cause failed requests. Check that all three variables are filled in and that the file is named exactly `.env`.
- **`429` responses** mean the rate limit was hit. Wait a minute between runs.

## Known limitations

- NSRDB irradiance has a resolution of about 4 km, so neighboring grid points can return similar values.
- The 0.1 degree grid is coarse. A slope measured at one grid point describes only that spot, not the whole 11 km cell.
- The bounding box includes some water and parts of neighboring states, which need to be filtered out once land cover is added.
- Irradiance uses a single year (2023), not a multi-year average.

## Roadmap

- [ ] Finish elevation, slope, and aspect layers
- [ ] Add land cover (NLCD) and tree canopy to filter out water, wetlands, and forest
- [ ] Search for the best contiguous sub-grids
- [ ] Refine promising cells with a finer second-stage grid
- [ ] Model panel tilt using DNI and DHI
- [ ] Add a Usage section with example queries

## Data sources

- NREL/NLR National Solar Radiation Database (NSRDB)
- USGS Elevation Point Query Service (3DEP)
- NLCD (planned)

## Possible future layers

The database is built with one table per layer, so new factors can be added and joined without changing existing data. Ideas under consideration, focused on technical feasibility:

- **Temperature**: cooler sites are better for panel efficiency (available as an extra NSRDB attribute)
- **Shading and horizon**: nearby ridges can block low-angle sun
- **Wetlands and flood zones**: land that is physically unsuitable
- **Tree canopy**: forest would need clearing before panels could go in
- **Snow and cloud variability**: the yearly average hides how steady the sun is

Practical and economic factors such as grid access, parcel ownership, and zoning are out of scope for now.