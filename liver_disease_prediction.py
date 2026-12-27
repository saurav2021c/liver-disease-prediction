# ============================ #
#      Liver Disease Prediction
#      Dataset: Indian Liver Patient Dataset (ILPD)
# ============================ #

# --------- Import Required Libraries --------- #

import pandas as pd  
import numpy as np   
import matplotlib.pyplot as plt  
import seaborn as sns  
import os  

# Importing specific machine learning related libraries
import argparse
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold  
from sklearn.preprocessing import StandardScaler, LabelEncoder  
from sklearn.metrics import classification_report, confusion_matrix  
from sklearn.ensemble import RandomForestClassifier  
from sklearn.linear_model import LogisticRegression  
from xgboost import XGBClassifier  
from sklearn.feature_selection import SelectKBest, f_classif, RFE, SelectFromModel  

# --------- Utility Function to Save Plots --------- #
# I created this function to automatically save all plots with sequential numbering
plot_counter = {"count": 1}  # Dictionary to keep track of plot counts
def save_plot(filename, title=None):
    # Create directory if it doesn't exist
    os.makedirs("visualizations", exist_ok=True)
    
    # Get current count and increment for next plot
    count = plot_counter["count"]
    numbered_filename = f"{count}_{filename}.png"
    
    # Add title if provided
    if title:
        plt.title(title)
    
    # Adjust layout and save plot
    plt.tight_layout()
    plt.savefig(os.path.join("visualizations", numbered_filename))
    plt.show()
    plt.close()
    plot_counter["count"] += 1

# --------- Load and Preprocess the Dataset --------- #
# Fetching the Indian Liver Patient Dataset from UCI repository
dataset_url = "https://archive.ics.uci.edu/static/public/225/data.csv"
parser = argparse.ArgumentParser(description="Compare classifiers on the Indian Liver Patient Dataset.")
parser.add_argument("--data", default=dataset_url, help="Path to a local UCI CSV (defaults to the UCI download).")
df = pd.read_csv(parser.parse_args().data)

# Renaming the target column for better clarity
df.rename(columns={"Selector": "Liver_Disease"}, inplace=True)

# Display basic information about the dataset
print("Dataset Information:")
print(df.info())

# Display statistical summary of the dataset
print("\nStatistical Summary:")
print(df.describe())

# --------- EDA Visualizations --------- #
# I'm creating visualizations to understand the data distribution and relationships

# 1. Class Distribution Plot
plt.figure(figsize=(6,4))
class_labels = df['Liver_Disease'].map({1: 'Yes', 2: 'No'}).rename('Liver disease')
sns.countplot(x=class_labels, order=['No', 'Yes'])
plt.xlabel("Liver disease")
plt.ylabel("Count")
save_plot("class_distribution", "Class Distribution")

# 2. Gender vs Liver Disease Plot
plt.figure(figsize=(6,4))
sns.countplot(x=df['Gender'], hue=class_labels, hue_order=['No', 'Yes'])
plt.xlabel("Gender")
plt.ylabel("Count")
plt.legend(title="Liver disease")
save_plot("gender_vs_liver_disease", "Gender vs Liver Disease")

# 3. Correlation Matrix Heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt=".2f")
save_plot("correlation_matrix", "Correlation Matrix")

# --------- Data Cleaning & Preprocessing --------- #
# I'm performing necessary data cleaning and preprocessing steps

# Encoding categorical variable (Gender)
df['Gender'] = LabelEncoder().fit_transform(df['Gender'])

# Ensuring binary classification (1 for disease, 0 for no disease)
df['Liver_Disease'] = df['Liver_Disease'].apply(lambda x: 1 if x == 1 else 0)

# Handling missing values in A/G Ratio column by imputing with mean
df['A/G Ratio'] = df['A/G Ratio'].fillna(df['A/G Ratio'].mean())

# Separating features and target after preprocessing
X = df.drop('Liver_Disease', axis=1)
y = df['Liver_Disease']

# Standardizing the features using StandardScaler
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# --------- Feature Selection Methods --------- #
# I'm testing different feature selection methods to identify the most relevant features
feature_selection_methods = {
    "Univariate Selection (SelectKBest)": SelectKBest(score_func=f_classif, k=8),
    "Recursive Feature Elimination (RFE)": RFE(estimator=RandomForestClassifier(random_state=42), n_features_to_select=8),
    "Model-Based Selection (SelectFromModel)": SelectFromModel(estimator=RandomForestClassifier(random_state=42), threshold="median")
}

# --------- Machine Learning Models --------- #
# I'm evaluating three different classification models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(eval_metric='logloss')
}

# Setting up cross-validation strategy
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# List to store all evaluation results
all_results = []

# --------- Evaluate Models with Feature Selection --------- #
# I'm systematically evaluating each model with each feature selection method
for method_name, selector in feature_selection_methods.items():
    print(f"\n--- Feature Selection: {method_name} ---")
    
    # Applying feature selection
    X_selected = selector.fit_transform(X_scaled, y)
    selected_features = X_scaled.columns[selector.get_support()]
    print("Selected Features:", list(selected_features))

    # Evaluating each model with the selected features
    for model_name, model in models.items():
        # Calculating various evaluation metrics using cross-validation
        accuracy = cross_val_score(model, X_selected, y, cv=cv, scoring='accuracy')
        roc_auc = cross_val_score(model, X_selected, y, cv=cv, scoring='roc_auc')
        precision = cross_val_score(model, X_selected, y, cv=cv, scoring='precision')
        recall = cross_val_score(model, X_selected, y, cv=cv, scoring='recall')

        # Storing results for comparison
        results = {
            "Feature Selection": method_name,
            "Model": model_name,
            "Accuracy": accuracy.mean(),
            "ROC-AUC": roc_auc.mean(),
            "Precision": precision.mean(),
            "Recall": recall.mean()
        }
        all_results.append(results)

        # Printing current model's performance
        print(f"\nModel: {model_name}")
        print(f"Accuracy: {accuracy.mean():.4f}")
        print(f"ROC-AUC: {roc_auc.mean():.4f}")
        print(f"Precision: {precision.mean():.4f}")
        print(f"Recall: {recall.mean():.4f}")

# --------- Final Analysis --------- #
# I'm analyzing the results to find the best performing combination
print("\n========== Final Analysis ==========")
results_df = pd.DataFrame(all_results)

# Identifying the best performing model
best_row = results_df.loc[results_df['Accuracy'].idxmax()]
best_method = best_row['Feature Selection']
best_model = best_row['Model']
best_score = best_row['Accuracy']

# Printing all results for comparison
for _, row in results_df.iterrows():
    print(f"{row['Feature Selection']} - {row['Model']} Accuracy: {row['Accuracy']:.4f}")

# Displaying the best performer
print(f"\nBest Performing Feature Selection Method: {best_method}")
print(f"Best Model: {best_model}")
print(f"Highest Accuracy: {best_score:.4f}")

# --------- Visualization: Accuracy Comparison --------- #
# Creating a bar plot to compare model accuracies across feature selection methods
plt.figure(figsize=(12, 7))
sns.barplot(data=results_df, x="Feature Selection", y="Accuracy", hue="Model")
plt.ylim(0.6, 0.8)
plt.ylabel("Accuracy")
plt.xlabel("Feature Selection Method")
plt.legend(title="Model", loc="upper right")
plt.xticks(rotation=20)
save_plot("model_accuracy_comparison", "Model Accuracy Comparison by Feature Selection")

# --------- Visualization: Performance Curve --------- #
# Creating a line plot to show performance trends
plt.figure(figsize=(10, 6))
sns.lineplot(data=results_df, x="Feature Selection", y="Accuracy", hue="Model", marker="o")
plt.xticks(rotation=20)
plt.ylim(0.65, 0.75)
plt.xlabel("Feature Selection Method")
plt.ylabel("Accuracy")
plt.title("Model Performance Curve across Feature Selection Techniques")
plt.legend(title="Model")
save_plot("model_performance_curve", "Model Performance Curve by Feature Selection")

# --------- Holdout Set Evaluation (Best Model) --------- #
# I'm evaluating the best model on a holdout test set for final validation
print("\n--- Holdout Set Evaluation (Best Feature Selection & Model) ---")

# Applying the best feature selection method
final_selector = feature_selection_methods[best_method]
X_final_selected = final_selector.fit_transform(X_scaled, y)

# Splitting data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_final_selected, y, test_size=0.2, random_state=42)

# Training the best model
final_model = models[best_model]
final_model.fit(X_train, y_train)

# Making predictions on test set
y_pred = final_model.predict(X_test)

# --------- Model Evaluation Metrics --------- #
# 1. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualizing classification report as heatmap
report_df = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose()
plt.figure(figsize=(8, 6))
sns.heatmap(report_df.iloc[:-1, :-1], annot=True, cmap="YlGnBu", fmt=".2f")
save_plot("classification_report_final", f"Classification Report (Best Model: {best_model})")

# 2. Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Visualizing confusion matrix
plt.figure(figsize=(6, 5))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
save_plot("confusion_matrix_final", f"Confusion Matrix (Best Model: {best_model})")