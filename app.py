from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd
import math
import io, base64

# 🔥 FIX TKINTER ERROR
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)

# 🔹 Load dataset (change filename if needed)
df = pd.read_csv("data/ml_ready_data.csv")

# 🎯 Convert plot to image
def plot_to_base64():
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    return base64.b64encode(img.getvalue()).decode()


# 📊 DASHBOARD
@app.route("/dashboard")
def dashboard():

    charts = {}

    sns.set_style("whitegrid")

    # 🔥 1. Risk Distribution (Pie)
    plt.figure(figsize=(5,5))
    colors = ["#4CAF50", "#FFC107", "#F44336"]
    df['risk_score'].value_counts().plot.pie(
        autopct='%1.1f%%',
        colors=colors,
        startangle=90
    )
    plt.title("Risk Distribution")
    charts['risk'] = plot_to_base64()
    plt.close()

    # 🔥 2. Accidents by Hour (Line)
    plt.figure(figsize=(6,4))
    df['hour'].value_counts().sort_index().plot(
        marker='o',
        color='#2196F3'
    )
    plt.title("Accidents by Time")
    plt.xlabel("Hour")
    plt.ylabel("Count")
    charts['time'] = plot_to_base64()
    plt.close()

    # 🔥 3. Traffic vs Risk (Bar)
    plt.figure(figsize=(6,4))
    sns.countplot(
        x='traffic_density',
        hue='risk_score',
        data=df,
        palette="coolwarm"
    )
    plt.title("Traffic Density vs Risk")
    charts['traffic'] = plot_to_base64()
    plt.close()

    # 🔥 4. Weather vs Risk (Bar)
    plt.figure(figsize=(6,4))
    sns.countplot(
        x='weather',
        hue='risk_score',
        data=df,
        palette="Blues"
    )
    plt.title("Weather Impact on Risk")
    charts['weather'] = plot_to_base64()
    plt.close()

    # 🔥 5. Road Type vs Risk (Horizontal Bar)
    plt.figure(figsize=(6,4))
    sns.countplot(
        y='road_type',
        hue='risk_score',
        data=df,
        palette="viridis"
    )
    plt.title("Road Type vs Risk")
    charts['road'] = plot_to_base64()
    plt.close()

    return render_template("dashboard.html", charts=charts)


# 🔹 Load ML model
with open("model/risk_model.pkl", "rb") as f:
    model = pickle.load(f)

# 🔹 Load hotspots
hotspots = pd.read_csv("data/all_hotspots.csv")


# 🌍 Distance calculation (Haversine)
def haversine(lat1, lon1, lat2, lon2):
    R = 6371

    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * \
        math.cos(math.radians(lat2)) * math.sin(dlon/2)**2

    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c


# 📍 Check hotspot nearby
def check_nearby_hotspot(user_lat, user_lon):
    for _, row in hotspots.iterrows():
        dist = haversine(user_lat, user_lon, row["lat"], row["lon"])

        if dist <= 0.5:
            return True, row["name"], row["lat"], row["lon"]

    return False, None, None, None


# 🏠 Home
@app.route("/")
def home():
    return render_template("index.html")


# 🚀 Prediction API
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        user_lat = data["lat"]
        user_lon = data["lon"]
        hour = data["hour"]

        input_data = [[
            user_lat,
            user_lon,
            data['hour'],
            data['weather'],
            data['visibility'],
            data['traffic_density'],
            data['road_type'],
            data['is_peak_hour']
        ]]

        # 🔹 ML prediction
        prediction = model.predict(input_data)[0]

        risk_map = {0: "Low", 1: "Medium", 2: "High"}
        risk = risk_map[prediction]

        # 🌙 Night risk boost
        if hour >= 22 or hour <= 5:
            if risk == "Medium":
                risk = "High"

        # 🔥 Hotspot override
        is_near, location_name, h_lat, h_lon = check_nearby_hotspot(user_lat, user_lon)

        if is_near:
            return jsonify({
                "risk_level": "High",
                "alert": f"⚠ Accident-prone area near {location_name}",
                "hotspot_lat": float(h_lat),
                "hotspot_lon": float(h_lon)
            })

        return jsonify({
            "risk_level": risk,
            "alert": "✅ Safe road ahead",
            "hotspot_lat": None,
            "hotspot_lon": None
        })

    except Exception as e:
        print("Error:", e)
        return jsonify({
            "risk_level": "Unknown",
            "alert": "⚠ System error",
            "hotspot_lat": None,
            "hotspot_lon": None
        })


# ▶️ Run app
if __name__ == "__main__":
    app.run(debug=True)