# Heart Disease Prediction using Logistic Regression

## 📋 Project Overview
This project implements a Logistic Regression model to predict the presence of heart disease (AHD - Angiographic Heart Disease) based on various clinical and demographic features. The dataset contains medical information about patients and their heart disease status.

## 🏥 Dataset Information
The dataset contains 303 patient records with 15 features including:

- **Demographic features**: Age, Sex
- **Clinical measurements**: RestBP (resting blood pressure), Chol (cholesterol), Fbs (fasting blood sugar)
- **Cardiac indicators**: ChestPain type, RestECG (resting electrocardiographic results), MaxHR (maximum heart rate)
- **Exercise-related features**: ExAng (exercise induced angina), Oldpeak (ST depression induced by exercise), Slope (slope of peak exercise ST segment)
- **Diagnostic measurements**: Ca (number of major vessels colored by fluoroscopy), Thal (thalassemia type)
- **Target variable**: AHD (presence of heart disease)

## 🛠️ Technologies Used
- Python
- Pandas (Data manipulation)
- Scikit-learn (Machine learning)
- NumPy (Numerical computations)
- Matplotlib (Data visualization)

## 🚀 Implementation Steps

### 1. Data Loading and Exploration
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from sklearn.metrics import accuracy_score 
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.datasets import load_diabetes

# Load the dataset
data = pd.read_csv('Heart.csv')
data.head()
```

### 2. Data Preprocessing
- **Handled missing values** in 'Ca' and 'Thal' columns by replacing with mean values
- **Encoded categorical variables**:
  - AHD: "Yes" → 1, "No" → 0
  - ChestPain: "typical" → 4, "asymptomatic" → 1, "nontypical" → 2, "nonanginal" → 3
  - Thal: "fixed" → 1, "normal" → 2, "reversable" → 3
- **Dropped unnecessary column** 'Unnamed: 0' (appears to be an index column)

### 3. Model Training
```python
# Split data into features and target
x = data.drop('AHD', axis=1)
y = data['AHD']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Initialize and train Logistic Regression model
m = LogisticRegression(max_iter=150)
m.fit(X_train, y_train)

# Make predictions
z = m.predict(X_test)
```

### 4. Model Evaluation
The model was evaluated using standard classification metrics including accuracy score, confusion matrix, and classification report.

## 📊 Results
The Logistic Regression model successfully predicts heart disease presence based on clinical features. The model's performance can be assessed using:
- Accuracy score
- Confusion matrix
- Classification report (precision, recall, f1-score)

## 🔮 Future Improvements
- Experiment with different classification algorithms
- Perform more extensive feature engineering
- Implement hyperparameter tuning
- Develop a web application for real-time predictions
