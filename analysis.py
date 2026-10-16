latitudes = [t[0] for t in irr_grid ]
longitudes = [t[1] for t in irr_grid]
sorted_latitudes = sorted(set(latitudes))
sorted_longitudes = sorted(set(longitudes))

# Create blank grid that we will then input values into 
blank_grid = np.zeros((len(sorted_latitudes), len(sorted_longitudes)))

grid_df = pd.DataFrame(blank_grid, index=sorted_latitudes, columns=sorted_longitudes)
