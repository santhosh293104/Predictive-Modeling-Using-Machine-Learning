import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("employee_dirty_dataset.csv")

df = df.drop_duplicates()

df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Salary"] = df["Salary"].fillna(df["Salary"].median())
df["Department"] = df["Department"].fillna(df["Department"].mode()[0])

Q1 = df["Salary"].quantile(0.25)
Q3 = df["Salary"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df["Salary"] >= lower) & (df["Salary"] <= upper)]

X = df[["Age", "Experience_Years", "Performance_Score"]]
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

lr = LinearRegression()
dt = DecisionTreeRegressor(random_state=42)
rf = RandomForestRegressor(n_estimators=100, random_state=42)

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

lr_pred = lr.predict(X_test)
dt_pred = dt.predict(X_test)
rf_pred = rf.predict(X_test)

lr_r2 = r2_score(y_test, lr_pred)
dt_r2 = r2_score(y_test, dt_pred)
rf_r2 = r2_score(y_test, rf_pred)

print("========== Linear Regression ==========")
print("MAE :", mean_absolute_error(y_test, lr_pred))
print("MSE :", mean_squared_error(y_test, lr_pred))
print("R2 Score :", lr_r2)

print("\n========== Decision Tree ==========")
print("MAE :", mean_absolute_error(y_test, dt_pred))
print("MSE :", mean_squared_error(y_test, dt_pred))
print("R2 Score :", dt_r2)

print("\n========== Random Forest ==========")
print("MAE :", mean_absolute_error(y_test, rf_pred))
print("MSE :", mean_squared_error(y_test, rf_pred))
print("R2 Score :", rf_r2)

plt.figure(figsize=(8,5))
plt.scatter(y_test, rf_pred)
plt.title("Actual vs Predicted Salary (Random Forest)")
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.grid(True)
plt.show()

plt.figure(figsize=(8,5))
plt.plot(y_test.values[:20], label="Actual Salary")
plt.plot(rf_pred[:20], label="Predicted Salary")
plt.title("Actual vs Predicted Salary")
plt.legend()
plt.grid(True)
plt.show()

models = ["Linear Regression", "Decision Tree", "Random Forest"]
scores = [lr_r2, dt_r2, rf_r2]

plt.figure(figsize=(8,5))
plt.bar(models, scores)
plt.title("Model Accuracy Comparison")
plt.xlabel("Algorithms")
plt.ylabel("R2 Score")
plt.grid(True)
plt.show()

print("\nBest Model")

best = max(scores)

if best == lr_r2:
    print("Linear Regression")

elif best == dt_r2:
    print("Decision Tree")

else:
    print("Random Forest")

print("\nProject Completed Successfully")