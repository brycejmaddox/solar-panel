import math
from grid_calculation import build_grid
from irradiance import send_irr_to_db
import sqlite3
import pandas as pd



grid = build_grid()

print(len(grid))

# send_irr_to_db(grid)

conn = sqlite3.connect("irradiance.db")

print(pd.read_sql("SELECT COUNT(*) FROM ghi_grid", conn))

print(pd.read_sql("SELECT COUNT(*) FROM ghi_grid WHERE ghi IS NULL", conn))

