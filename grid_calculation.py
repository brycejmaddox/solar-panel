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
        lat = min_lat + (i * step)
        for j in range(long_counters + 1):
            long = min_long + (j * step)
            grid.append((lat, long))

    return grid
