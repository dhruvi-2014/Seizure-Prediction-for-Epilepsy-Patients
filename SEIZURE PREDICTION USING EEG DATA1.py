import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# STEP 1: Load dataset
data = pd.read_csv("D:\himani\AI\synthetic_eeg_dataset.csv")

# STEP 2: Prepare data
X = data.iloc[:, 1:179].values   # EEG signal features (178 readings)
y = data.iloc[:, -1].values      # Labels (1-5)

# Convert labels: 1 = seizure, others = normal
y = np.where(y == 1, 1, 0)

# STEP 3: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# STEP 4: Normalize data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# STEP 5: Train models
svm_model = SVC(kernel='rbf', C=1, gamma='scale')
svm_model.fit(X_train, y_train)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# STEP 6: Predict and evaluate
y_pred_svm = svm_model.predict(X_test)
y_pred_rf = rf_model.predict(X_test)

print("SVM Results:\n", classification_report(y_test, y_pred_svm))
print("Random Forest Results:\n", classification_report(y_test, y_pred_rf))

# STEP 7: Accuracy comparison visualization
plt.figure(figsize=(5,4))
plt.title("Seizure Prediction Accuracy Comparison")
plt.bar(["SVM Accuracy", "Random Forest Accuracy"],
        [accuracy_score(y_test, y_pred_svm),
         accuracy_score(y_test, y_pred_rf)],
        color=["skyblue", "lightgreen"])
plt.ylabel("Accuracy")
plt.show()

# STEP 8: Confusion matrix visualization
# --- SVM Confusion Matrix ---
cm_svm = confusion_matrix(y_test, y_pred_svm)
disp_svm = ConfusionMatrixDisplay(confusion_matrix=cm_svm, display_labels=["Normal", "Seizure"])
disp_svm.plot(cmap='Blues')
plt.title("SVM Confusion Matrix")
plt.show()

# --- Random Forest Confusion Matrix ---
cm_rf = confusion_matrix(y_test, y_pred_rf)
disp_rf = ConfusionMatrixDisplay(confusion_matrix=cm_rf, display_labels=["Normal", "Seizure"])
disp_rf.plot(cmap='Greens')
plt.title("Random Forest Confusion Matrix")
plt.show()
