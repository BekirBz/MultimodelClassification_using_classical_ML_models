import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('Penguin.csv')

# Drop missing values
df.dropna(inplace=True)

# Filter only two classes: Adelie and Gentoo
df = df[df['species'].isin(['Adelie', 'Gentoo'])]

# Encode labels: Adelie = 0, Gentoo = 1
df['labels'] = df['species'].map({'Adelie': 0, 'Gentoo': 1})

# Define numerical features only
X = df[['culmen_length_mm', 'culmen_depth_mm', 'flipper_length_mm', 'body_mass_g']]
y = df['labels']

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train a Linear SVM model
model = SVC(kernel='linear')
model.fit(X_train, y_train)

# Predict on the test set
y_pred = model.predict(X_test)

# Display results
print("=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

# Optional: 2D Plot using first two features
plt.scatter(X['culmen_length_mm'], X['culmen_depth_mm'], c=df['labels'], cmap='coolwarm', edgecolors='k')
plt.xlabel('Culmen Length (mm)')
plt.ylabel('Culmen Depth (mm)')
plt.title('Penguins: Adelie vs Gentoo')
plt.grid(True)
plt.show()
