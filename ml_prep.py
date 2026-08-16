import pandas as pd

df = pd.read_csv("data/final_data.csv")
"""
print(df.head())"""

#Encode categorical data
#👉map() is used to convert values from one form to another

#visisbility
df["visibility"] = df["visibility"].map({
    "High" : 2,
    "Medium" : 1,
    "Low" : 0
})

#traffic density
df["traffic_density"] = df["traffic_density"].map({
    "High" : 2,
    "Medium": 1,
    "Low" : 0
})

#road type
df["road_type"] = df["road_type"].map({
    "Highway": 2,
    "Urban" : 1,
    "Rural" : 0
})

#weather(simplified)
df["weather"] = df["weather"].map({
    "Clear" : 0,
    "Rain" : 1,
    "Fog" : 2
})

"""
print(df.isnull().sum())"""

#risk level
df["risk_level"] = df["risk_level"].map({
    "High" : 2,
    "Medium" : 1,
    "Low" : 0
})

"""print(df.head())"""

# Define Features (X) and Target (Y)

X = df[[
    'lat',
    'lon',
    'hour',
    'weather',
    'visibility',
    'traffic_density',
    'road_type',
    'is_peak_hour'
]]

Y = df['risk_level']

print("X Shape: ", X.shape)
print("Y Shape: ", Y.shape)# .shape tells u the size of your data

# Save ML ready Data
df.to_csv("data/ml_ready_data.csv", index=False)

print(X.head())
print(Y.head())