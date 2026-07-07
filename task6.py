# Task 6: K-Nearest Neighbors (KNN) Classification

# Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from matplotlib.colors import ListedColormap

# -----------------------------
# Load Dataset
# -----------------------------
iris = load_iris()

# Use only first two features for decision boundary visualization
X = iris.data[:, :2]
y = iris.target

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# Feature Scaling
# -----------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# Experiment with Different K
# -----------------------------
print("Accuracy for different K values:\n")

accuracies = []

for k in range(1, 11):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

    print(f"K = {k} --> Accuracy = {acc:.4f}")

# -----------------------------
# Best Model (K=3)
# -----------------------------
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
print("\nFinal Model Evaluation (K=3)")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# Accuracy vs K Graph
# -----------------------------
plt.figure(figsize=(8,5))
plt.plot(range(1,11), accuracies, marker='o')
plt.xlabel("Value of K")
plt.ylabel("Accuracy")
plt.title("Accuracy vs K")
plt.grid(True)
plt.show()

# -----------------------------
# Decision Boundary
# -----------------------------
X_set = np.vstack((X_train, X_test))
y_set = np.hstack((y_train, y_test))

x1_min, x1_max = X_set[:,0].min()-1, X_set[:,0].max()+1
x2_min, x2_max = X_set[:,1].min()-1, X_set[:,1].max()+1

xx1, xx2 = np.meshgrid(
    np.arange(x1_min, x1_max, 0.02),
    np.arange(x2_min, x2_max, 0.02)
)

Z = knn.predict(np.array([xx1.ravel(), xx2.ravel()]).T)
Z = Z.reshape(xx1.shape)

plt.figure(figsize=(8,6))

plt.contourf(
    xx1,
    xx2,
    Z,
    alpha=0.3,
    cmap=ListedColormap(('red','green','blue'))
)

plt.scatter(
    X_train[:,0],
    X_train[:,1],
    c=y_train,
    cmap=ListedColormap(('red','green','blue')),
    edgecolor='k'
)

plt.title("KNN Decision Boundary (K=3)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()