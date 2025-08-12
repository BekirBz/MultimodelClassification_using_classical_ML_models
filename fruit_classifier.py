import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# Read dataset
df = pd.read_csv("fruits_weight_sphercity.csv")

# Replace comma with dot and convert to float
df['Weight'] = df['Weight'].astype(str).str.replace(',', '.').astype(float)
df['Sphericity'] = df['Sphericity'].astype(str).str.replace(',', '.').astype(float)

# Tüm etiketleri lowercase yap, sonra eşleştir
df['labels'] = df['labels'].str.lower().map({'apple': 0, 'orange': 1})

# Drop missing values if any
df.dropna(inplace=True)

# Preview
print("First 5 rows:")
print(df.head())

# Define features and target
X = df[['Weight', 'Sphericity']]
y = df['labels']

# Split into training/testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Plot
plt.scatter(df['Weight'], df['Sphericity'], c=df['labels'], cmap='coolwarm', edgecolors='k')
plt.xlabel("Weight")
plt.ylabel("Sphericity")
plt.title("Fruit Dataset: Apple vs Orange")
plt.grid(True)
plt.show()
