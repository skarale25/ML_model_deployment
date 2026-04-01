import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline



df = pd.read_csv('./job_salary_prediction_dataset.csv')

# print(df.head())
# print(df.info())
# print(df.describe())

# check for duplicates. if duplicates then drop them
duplicates = df.duplicated().sum()

if duplicates > 0:
    df = df.drop_duplicates()
    

# Handle missing values if missing values then drop them
missing_values = df.isnull().sum()

if missing_values.sum() > 0:
    df = df.dropna()
    
X = df.drop('salary', axis=1)
y = df['salary']

categorical_features = X.select_dtypes(include=['object', 'string']).columns.tolist()
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ])


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', LinearRegression())])
pipeline.fit(X_train, y_train)



#print accuracy of the model
accuracy = pipeline.score(X_test, y_test)
print(f"Model Accuracy: {accuracy:.2f}")

# Evaluate the model
train_score = pipeline.score(X_train, y_train)
test_score = pipeline.score(X_test, y_test)

print(f"Train R² Score: {train_score:.4f}")
print(f"Test R² Score: {test_score:.4f}")
print(X_test.iloc[0])
print(y_test.iloc[0])

# save the model to a file
os.makedirs('model', exist_ok=True)
joblib.dump(pipeline, 'model/salary_prediction_model.pkl')
print("Model trained and saved successfully.")


