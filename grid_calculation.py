import math


def build_grid():
    min_lat = 40.983333
    max_lat = 42.049833
    max_long = -71.799258
    min_long = -73.521444

    step = 0.1
    lat_counters = math.ceil((max_lat - min_lat) / step)
    long_counters = math.ceil((max_long - min_long) / step)

    grid = []
    for i in range(lat_counters + 1):
        # Round so repeated float addition can't produce values like
        # 41.083333000000004. Every table joins on these coordinates,
        # so they must be identical everywhere.
        lat = round(min_lat + (i * step), 6)
        for j in range(long_counters + 1):
            long = round(min_long + (j * step), 6)
            grid.append((lat, long))

    return grid
