# Project-size settings. Each profile sets the rules the scoring step will use.
# Change PROJECT_SIZE to switch which kind of site SolarScout looks for.
# Rough numbers for screening; they live in one place so they're easy to tune.

PROJECT_PROFILES = {
    "utility": {
        "min_contiguous_acres": 100,    # ~5-7 acres per MW -> ~15-20+ MW
        "max_slope_percent": 10,        # steeper land needs costly grading
        "grid_connection": "transmission",  # high-voltage lines (69 kV+)
        "max_grid_distance_km": 10,     # beyond this, interconnection cost balloons
    },
    "community": {
        "min_contiguous_acres": 5,      # ~1-5 MW
        "max_slope_percent": 15,        # small arrays can be fitted to terrain
        "grid_connection": "distribution",  # local lines (poles along roads)
        "max_grid_distance_km": 2,      # small projects can't afford long lines
    },
}

STATE_FIPS = "09"   # Census code for the state we search: 09 = Connecticut

PROJECT_SIZE = "utility"   # default: 100+ acre sites near transmission lines

SETTINGS = PROJECT_PROFILES[PROJECT_SIZE]
