# Diabetes Prediction using Medical Data

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load Dataset
data = pd.read_csv("diabetes.csv")

# Features and Target
X = data.drop(columns=["Outcome"])   # input features
y = data["Outcome"]                  # target column

# 2. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# 5. Predict
y_pred = model.predict(X_test)

# 6. Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# 7. Test Single Patient
sample = X.iloc[[0]]   # keep column names

sample = scaler.transform(sample)
prediction = model.predict(sample)

if prediction[0] == 1:
    print("Diabetes Detected")
else:
    print("No Diabetes")