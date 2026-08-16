import pandas as pd

df = pd.read_csv("data/cleaned_accidents.csv")

# Standardize data
df['visibility'] = df['visibility'].str.capitalize()
df['traffic_density'] = df['traffic_density'].str.capitalize()
df['road_type'] = df['road_type'].str.capitalize()
df['weather'] = df['weather'].str.capitalize()

# Risk logic
def calculate_risk(row):
    risk = 0

    if row['weather'] in ['Rain', 'Fog']:
        risk += 2

    if row['visibility'] == 'Low':
        risk += 2
    elif row['visibility'] == 'Medium':
        risk += 1

    if row['traffic_density'] == 'High':
        risk += 2
    elif row['traffic_density'] == 'Medium':
        risk += 1

    if row['is_peak_hour'] == 1:
        risk += 1

    if row['road_type'] in ['Highway', 'Urban']:
        risk += 1

    return risk

def risk_label(score):
    if score >= 5:
        return "High"
    elif score >= 3:
        return "Medium"
    else:
        return "Low"

# APPLY (THIS WAS MISSING)
df['risk_score'] = df.apply(calculate_risk, axis=1)
df['risk_level'] = df['risk_score'].apply(risk_label)

# NOW PRINT
print(df[['traffic_density','visibility','road_type','risk_score','risk_level']].head())

# SAVE
df.to_csv("data/final_data.csv", index=False)