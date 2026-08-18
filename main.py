# Iris Flower Classification Project
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. डेटा लोड करना
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# 2. डेटा को ट्रेनिंग और टेस्टिंग सेट में बांटना
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. मॉडल बनाना और ट्रेन करना
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 4. प्रेडिक्शन और एक्यूरेसी जांचना
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy * 100:.2f}%")
