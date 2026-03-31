# =========================
# 🌸 IRIS FLOWER PROJECT
# =========================

# Step 1: Library import
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Step 2: Dataset load
df = pd.read_csv(r"C:\Users\UseR\Downloads\iris.csv\Iris.csv")


# Step 3: Data check
print("First 5 rows:\n")
print(df.head())


# Step 4: Input (X) & Output (y)
X = df.drop("Species", axis=1)
y = df["Species"]


# Step 5: Train-Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)


# Step 6: Model
model = LogisticRegression(max_iter=1000)


# Step 7: Model train
model.fit(X_train, y_train)


# Step 8: Prediction
y_pred = model.predict(X_test)


# Step 9: Accuracy check
print("\nAccuracy:", accuracy_score(y_test, y_pred))