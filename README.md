# Job Salary Prediction API

This project is implemented to learn ML model deployment using Docker. The model is trained using scikit-learn and deployed as a REST API using FastAPI, containerized with Docker. Dataset used is available on Kaggle. 

## Features
- Data preprocessing with handling for categorical and numerical features
- Linear Regression model pipeline
- Model serialization with joblib
- REST API for predictions using FastAPI
- Dockerized for easy deployment


## Getting Started

### 1. Clone the Repository
Clone this repository from GitHub:
```sh
git clone https://github.com/skarale25/ML_model_deployment.git
cd ML_model_deployment
```

### 2. Train the Model
Install dependencies and run the training script:
```sh
pip install -r requirements.txt
python salary_prediction_training.py
```
This will generate `model/salary_prediction_model.pkl`.

### 3. Build and Run the API with Docker
Build the Docker image:
```sh
docker build -t job-salary-prediction-api .
```
Run the container:
```sh
docker run -p -d 8080:8080 job-salary-prediction-api
```

### 4. Make Predictions
Send a POST request to the API:
```
POST http://0.0.0.0:8080/predict
Content-Type: application/json
{
  "features": {
    "job_title": "AI Engineer",
    "experience_years": 11,
    "education_level": "Bachelor",
    "skills_count": 7,
    "industry": "Telecom",
    "company_size": "Startup",
    "location": "Canada",
    "remote_work": "Hybrid",
    "certifications": 3
  }
}
```

### 5. Monitoring & Maintenance
- Monitor logs with `docker logs <container_id>`
- Retrain and redeploy the model as new data becomes available

## Notes
- Ensure your API input matches the training feature names and types exactly.
- The model pipeline includes preprocessing, so send raw feature data to the API.


