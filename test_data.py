import pandas as pd

df = pd.read_csv("data/indian_roads_dataset.csv")

"""print("Columns:\n", df.columns)
print("\nFirst 5 rows:\n", df.head())
print("\nTotal rows", len(df))
"""
df = df[[
    "latitude",
    "longitude",
    "hour",
    "weather",
    "visibility",
    "traffic_density",
    "road_type",
    "is_peak_hour"
]]

print(df.head())

#Clean Data
df = df.dropna()

df.rename(columns={
    "latitude": "lat",
    "longitude": "lon"
}, inplace=True)

print("Cleaned rows:", len(df))

#Save Clean Dataset

print("Columns:\n", df.columns)

df.to_csv("data/Cleaned_accidents.csv", index= False)
print("Saved Successfully!")