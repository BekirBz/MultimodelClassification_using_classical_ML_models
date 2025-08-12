import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

# Read dataset
df = pd.read_csv("Breast_Cancer.csv")

# Drop missing values if any
df.dropna(inplace=True)

# Encode labels: M = 1 (Malignant), B = 0 (Benign)
df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

# Select features and target
features = ['radius_mean', 'texture_mean', 'area_mean', 'smoothness_mean']
X = df[features]
y = df['diagnosis']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train linear SVM model
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Plot feature distributions
sns.pairplot(df[features + ['diagnosis']], hue='diagnosis', palette='Set2')
plt.suptitle("Breast Cancer - Feature Distribution", y=1.02)
plt.show()
