import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("dataset.csv")

# Features and target
X = data[['Distance', 'Time', 'Traffic']]
y = data['Fare']

# Train model
model = LinearRegression()
model.fit(X, y)

# User input
distance = float(input("Enter distance (km): "))

# Simple time estimation
time = distance * 2

traffic = int(input("Traffic (1-Low, 2-Medium, 3-High): "))

# Prediction
new_data = pd.DataFrame([[distance, time, traffic]],
                        columns=['Distance', 'Time', 'Traffic'])

prediction = model.predict(new_data)

print("Estimated Fare: ₹", round(prediction[0], 2))