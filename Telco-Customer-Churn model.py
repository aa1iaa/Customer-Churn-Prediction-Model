# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier

# Load the dataset
df = pd.read_csv('Telco-Customer-Churn.csv')

# View the first few rows
print(df.head())

# Data Preprocessing
# Check for missing values
print(df.isnull().sum())

# Replace missing values or drop columns (if necessary)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

# Convert categorical variables into numerical values
df = pd.get_dummies(df, drop_first=True)

# Feature selection and target variable
X = df.drop('Churn_Yes', axis=1)  # Features
y = df['Churn_Yes']               # Target (Churn or Not Churn)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression Model
log_reg_model = LogisticRegression()
log_reg_model.fit(X_train_scaled, y_train)

# Predictions
y_pred = log_reg_model.predict(X_test_scaled)

# Evaluation - Classification Report and Confusion Matrix
print("Accuracy Score:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Random Forest Classifier Model (to compare with Logistic Regression)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)

# Predictions using Random Forest
y_pred_rf = rf_model.predict(X_test_scaled)

# Evaluation - Random Forest
print("\nRandom Forest Classifier Accuracy Score:", accuracy_score(y_test, y_pred_rf))
print("Random Forest Classification Report:\n", classification_report(y_test, y_pred_rf))
print("Random Forest Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))

# Visualize the Confusion Matrix for better understanding
def plot_confusion_matrix(cm, model_name):
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Churned', 'Churned'], yticklabels=['Not Churned', 'Churned'])
    plt.title(f'Confusion Matrix: {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()

# Plot confusion matrix for Logistic Regression
plot_confusion_matrix(confusion_matrix(y_test, y_pred), 'Logistic Regression')

# Plot confusion matrix for Random Forest
plot_confusion_matrix(confusion_matrix(y_test, y_pred_rf), 'Random Forest')

# Distribution of the 'tenure' column (customer tenure)
sns.histplot(df['tenure'], kde=True, color='blue', bins=30)
plt.title('Distribution of Customer Tenure')
plt.xlabel('Tenure (Months)')
plt.ylabel('Frequency')
plt.show()

# Distribution of 'MonthlyCharges'
sns.histplot(df['MonthlyCharges'], kde=True, color='green', bins=30)
plt.title('Distribution of Monthly Charges')
plt.xlabel('Monthly Charges')
plt.ylabel('Frequency')
plt.show()

# Distribution of 'TotalCharges'
sns.histplot(df['TotalCharges'], kde=True, color='red', bins=30)
plt.title('Distribution of Total Charges')
plt.xlabel('Total Charges')
plt.ylabel('Frequency')
plt.show()

# Churn rate by customer tenure
sns.boxplot(x='Churn_Yes', y='tenure', data=df, palette='Set2')
plt.title('Churn Rate by Customer Tenure')
plt.xlabel('Churn (0 = No, 1 = Yes)')
plt.ylabel('Tenure (Months)')
plt.show()


