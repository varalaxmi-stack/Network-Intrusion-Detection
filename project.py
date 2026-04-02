import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings("ignore")
df = pd.read_csv("nsl_kdd_dataset.csv")
if 'label' in df.columns:
    y_true = df['label']
    X = df.drop('label', axis=1)
else:
    X = df.copy()
    y_true = None
for col in X.select_dtypes(include=['object']).columns:
    X[col] = LabelEncoder().fit_transform(X[col])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
k = 4
neighbors = NearestNeighbors(n_neighbors=k)
neighbors_fit = neighbors.fit(X_scaled)
distances, _ = neighbors_fit.kneighbors(X_scaled)
distances = np.sort(distances[:, k-1])
plt.plot(distances)
plt.title("K-distance Graph")
plt.xlabel("Points")
plt.ylabel("Distance")
plt.show()
eps = float(input("Enter epsilon value: "))
dbscan = DBSCAN(eps=eps, min_samples=k)
db_labels = dbscan.fit_predict(X_scaled)
db_pred = np.where(db_labels == -1, 1, 0)
kmeans = KMeans(n_clusters=2, random_state=42)
km_labels = kmeans.fit_predict(X_scaled)
counts = np.bincount(km_labels)
anomaly_cluster = np.argmin(counts)
km_pred = np.where(km_labels == anomaly_cluster, 1, 0)
if y_true is not None:
    y_binary = np.where(y_true == 'normal', 0, 1)

    print("\nDBSCAN Results")
    print(confusion_matrix(y_binary, db_pred))
    print(classification_report(y_binary, db_pred))

    print("\nK-Means Results")
    print(confusion_matrix(y_binary, km_pred))
    print(classification_report(y_binary, km_pred))

print("\nDBSCAN anomalies:", np.sum(db_pred))
print("K-Means anomalies:", np.sum(km_pred))
