import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)

# -----------------------------
# 1. Ground Truth (Actual Labels)
# 0 = Normal, 1 = Attack
# -----------------------------
y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])

# -----------------------------
# 2. Model Predictions
# (After improvements: more features + tuned threshold)
# -----------------------------
y_pred = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 1])

# -----------------------------
# 3. Prediction Probabilities
# (Used for ROC Curve)
# -----------------------------
y_scores = np.array([0.1, 0.2, 0.3, 0.6, 0.8, 0.9, 0.85, 0.7, 0.2, 0.95])

# -----------------------------
# 4. Metrics
# -----------------------------
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("Accuracy :", round(accuracy, 2))
print("Precision:", round(precision, 2))
print("Recall   :", round(recall, 2))
print("F1 Score :", round(f1, 2))

# -----------------------------
# 5. Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Attack"],
    yticklabels=["Normal", "Attack"]
)
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - IoT DDoS Detection")
plt.show()

# -----------------------------
# 6. ROC Curve
# -----------------------------
fpr, tpr, _ = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - IoT DDoS Detection")
plt.legend()
plt.show()
