import joblib
import numpy as np

# Load model
model = joblib.load("models/model.pkl")

sample = np.array([[3, 1, 25, 7.25, 2]])

prediction = model.predict(sample)

if prediction[0] == 1:
    print("✅ Survived")
else:
    print("❌ Not Survived")