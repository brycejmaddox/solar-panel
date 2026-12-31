import math
from grid_calculation import build_grid
from irradiance import send_irr_to_db
from elevation_and_slope import send_terrain_to_db
from land_cover import send_land_cover_to_db
from transmission import send_transmission_to_db
from energy_yield import send_energy_yield_to_db
from wetlands_protected import send_wetlands_protected_to_db
from terrain_raster import send_terrain_raster_to_db
from flood_zones import send_flood_zones_to_db
from contiguity import send_sites_to_db
from farmland_soils import send_farmland_soils_to_db
from site_towns import send_site_towns_to_db
from roads_buildings import send_roads_buildings_to_db
from solar_farms import send_solar_farms_to_db
from usable_lines import send_usable_lines_to_db
from parcels import send_parcels_to_db
from habitat import send_habitat_to_db
from scoring import send_scores_to_db
from site_map import make_site_map
from site_reports import make_site_reports
import sqlite3
import pandas as pd

RUN_IRRADIANCE = False
RUN_ELEVATION = False
RUN_LAND_COVER = True
RUN_TRANSMISSION = False   # table is already filled
RUN_ENERGY_YIELD = False
RUN_WETLANDS_PROTECTED = False   # table is already filled; first run downloads ~900 MB
RUN_TERRAIN_RASTER = False   # first run streams ~1 GB of elevation
RUN_FLOOD_ZONES = False
RUN_CONTIGUITY = False   # needs every layer above; uses PROJECT_SIZE from config.py
RUN_FARMLAND_SOILS = False   # needs the sites table; first run downloads several hundred MB
RUN_SITE_TOWNS = False   # needs the sites table; feeds the solar pause warning
RUN_ROADS_BUILDINGS = False   # needs the sites table; what is left in and around each site; feeds the road split warning
RUN_SOLAR_FARMS = False   # needs the sites table; feeds the existing solar farm warning
RUN_USABLE_LINES = False   # needs the sites table; nearest 69-230 kV line, used by the grid score
RUN_PARCELS = False   # needs the sites table; how split up the land ownership is
RUN_HABITAT = False   # needs the sites table; feeds the rare species note
RUN_SCORING = True   # takes a second; ranks whatever is in the sites table
RUN_SITE_MAP = False   # writes data/site_map_<profile>.html from the saved scores
RUN_SITE_REPORTS = False   # writes data/site_reports_<profile>/, one page per site, from the saved scores

grid = build_grid()
if RUN_IRRADIANCE == True:
    irradiance_send = send_irr_to_db(grid)
if RUN_ELEVATION == True:
    elevation_terrain_send = send_terrain_to_db(grid)
if RUN_LAND_COVER == True:
    send_land_cover_to_db(grid)
if RUN_TRANSMISSION == True:
    send_transmission_to_db(grid)
if RUN_ENERGY_YIELD == True:
    send_energy_yield_to_db(grid)
if RUN_WETLANDS_PROTECTED == True:
    send_wetlands_protected_to_db(grid)
if RUN_TERRAIN_RASTER == True:
    send_terrain_raster_to_db(grid)
if RUN_FLOOD_ZONES == True:
    send_flood_zones_to_db(grid)
if RUN_CONTIGUITY == True:
    send_sites_to_db(grid)
if RUN_FARMLAND_SOILS == True:
    send_farmland_soils_to_db(grid)
if RUN_SITE_TOWNS == True:
    send_site_towns_to_db()
if RUN_ROADS_BUILDINGS == True:
    send_roads_buildings_to_db()
if RUN_SOLAR_FARMS == True:
    send_solar_farms_to_db()
if RUN_USABLE_LINES == True:
    send_usable_lines_to_db(grid)
if RUN_PARCELS == True:
    send_parcels_to_db()
if RUN_HABITAT == True:
    send_habitat_to_db()
if RUN_SCORING == True:
    send_scores_to_db()
if RUN_SITE_MAP == True:
    make_site_map()
if RUN_SITE_REPORTS == True:
    make_site_reports()

# send_irr_to_db(grid)

conn = sqlite3.connect("main.db")

# print("ghi data:")
# print(pd.read_sql("SELECT * FROM ghi_grid", conn))
# print("ghi were null:")
# print(pd.read_sql("SELECT COUNT(*) FROM ghi_grid WHERE ghi IS NULL", conn))

print("elevation data:")
print(pd.read_sql("SELECT * FROM elevation_grid", conn))
print("elevation where null:")
print(pd.read_sql("SELECT COUNT(*) FROM elevation_grid WHERE center IS NULL OR north IS NULL OR south IS NULL OR east IS NULL OR west IS NULL", conn))
print("where elevation center = 0:")
print(pd.read_sql("SELECT COUNT(*) FROM elevation_grid WHERE center = 0", conn))

print("slope and aspect data:")
print(pd.read_sql("SELECT * FROM slope_and_aspect", conn))
print(pd.read_sql("SELECT COUNT (*) FROM slope_and_aspect", conn))
print("steepest points:")
print(pd.read_sql("SELECT latitude, longitude, percent_grade, compass_aspect FROM slope_and_aspect ORDER BY percent_grade DESC LIMIT 10;", conn))

print("land cover data:")
print(pd.read_sql("SELECT * FROM land_cover", conn))
print("most buildable cells:")
print(pd.read_sql("SELECT latitude, longitude, buildable_fraction, forest, wetland FROM land_cover ORDER BY buildable_fraction DESC LIMIT 10;", conn))

print("transmission data:")
print(pd.read_sql("SELECT * FROM transmission", conn))
print("closest cells to transmission:")
print(pd.read_sql("SELECT latitude, longitude, dist_tx_km, tx_voltage_kv, dist_substation_km FROM transmission ORDER BY dist_tx_km LIMIT 10;", conn))

conn.close()

