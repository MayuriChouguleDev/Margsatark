import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("data/ml_ready_data.csv")

#Define Features and Target
X = df[[
    "lat",
    "lon",
    "hour",
    "weather",
    "visibility",
    "traffic_density",
    "road_type",
    "is_peak_hour"
]]

Y = df["risk_level"]

# Split Data
#Data	Purpose
#X_train	Training (learning)
#X_test	Testing (evaluation)

x_train, x_test, y_train, y_test = train_test_split(
    X, Y, test_size = 0.2, random_state = 42 #20% dataset used for testing ,
     # random state ensures responsibility by fixing the random split
)

#Train model
model = RandomForestClassifier()
model.fit(x_train, y_train)

#Make Prediction
y_pred = model.predict(x_test)

#Evaluate Model
print("Accuracy", accuracy_score(y_test, y_pred)) #Built in : how many predictions are correct

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))# built in : detailed performance

#Save Model

import pickle #py library used to save objects(like ML models) , load them later

with open("model/risk_model.pkl", "wb") as f:
    pickle.dump(model, f)#Takes your trained model Writes it into the file

print("Model Saved Successfully!")