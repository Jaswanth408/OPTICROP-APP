"""
OptiCrop ML Pipeline
Epic 2: Data Collection & Analysis | Epic 3: Preprocessing
Epic 4: Model Building (K-Means + Logistic Regression) | Save best model
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import pickle

# ---- Read the Dataset ----
data = pd.read_csv("/home/claude/opticrop/Crop_recommendation.csv")
print("Shape:", data.shape)

# ---- Checking for Null Values ----
print("\nNull values:\n", data.isnull().sum())

# ---- Handling Outliers (IQR method demonstrated on phosphorous, per workflow) ----
Q1 = data["P"].quantile(0.25)
Q3 = data["P"].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
filt = (data["P"] >= lower) & (data["P"] <= upper)
data_clean = data.loc[filt].reset_index(drop=True)
print("\nAfter outlier filtering:", data_clean.shape)

# ---- Extracting Seasonal Crops ----
print("\nSummer crops:", data_clean[(data_clean["temperature"] > 30) & (data_clean["humidity"] > 50)]["label"].unique())
print("Winter crops:", data_clean[(data_clean["temperature"] < 20) & (data_clean["humidity"] > 30)]["label"].unique())
print("Rainy crops:", data_clean[(data_clean["rainfall"] > 200) & (data_clean["humidity"] > 50)]["label"].unique())

# ---- Split features/target ----
y = data_clean["label"]
X = data_clean.drop(["label"], axis=1)
FEATURE_ORDER = list(X.columns)

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y
)
print("\nTrain shape:", x_train.shape, "Test shape:", x_test.shape)

# ---- K-Means Clustering (Epic 4, Story 1) ----
wcss = []
for i in range(1, 11):
    km = KMeans(n_clusters=i, init="k-means++", max_iter=300, n_init=10, random_state=0)
    km.fit(X)
    wcss.append(km.inertia_)

km_final = KMeans(n_clusters=4, init="k-means++", max_iter=300, n_init=10, random_state=0)
y_means = km_final.fit_predict(X)
cluster_df = pd.DataFrame(y_means, columns=["cluster"])
cluster_df["label"] = y.values
for c in sorted(cluster_df["cluster"].unique()):
    crops_in_cluster = cluster_df[cluster_df["cluster"] == c]["label"].unique()
    print(f"\nCrops in Cluster {c}:", list(crops_in_cluster))

# ---- Logistic Regression (Epic 4, Story 2) ----
model = LogisticRegression(max_iter=2000)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

# ---- Evaluate ----
acc = accuracy_score(y_test, y_pred)
print(f"\nLogistic Regression Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred))

# ---- Save the best-performing model (Epic 4, Story 4) ----
with open("/home/claude/opticrop/model/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("/home/claude/opticrop/model/feature_order.pkl", "wb") as f:
    pickle.dump(FEATURE_ORDER, f)

with open("/home/claude/opticrop/model/kmeans.pkl", "wb") as f:
    pickle.dump(km_final, f)

print("\nSaved model.pkl, feature_order.pkl, kmeans.pkl to /home/claude/opticrop/model/")
print("Feature order:", FEATURE_ORDER)
