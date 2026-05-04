import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import joblib

def main():
    # Load data
    data_path = os.path.join(os.path.dirname(__file__), '../data/training_data.csv')
    df = pd.read_csv(data_path)
    
    X = df[['test_cases', 'code_churn_lines', 'sprint_velocity', 'is_regression_suite']]
    y = df['defect_count']
    
    # train_test_split(test_size=0.2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    experiment_name = "testforge-defect-count"
    mlflow.set_experiment(experiment_name)
    
    models_to_train = [
        ("LinearRegression", LinearRegression()),
        ("GradientBoosting", GradientBoostingRegressor(random_state=42))
    ]
    
    results_list = []
    best_rmse = float('inf')
    best_model_name = ""
    best_model = None
    
    for name, model in models_to_train:
        with mlflow.start_run(run_name=name):
            # Log tags
            mlflow.set_tag("project_phase", "model_selection")
            
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            preds = model.predict(X_test)
            
            # Metrics
            mae = mean_absolute_error(y_test, preds)
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            r2 = r2_score(y_test, preds)
            mape = mean_absolute_percentage_error(y_test, preds)
            
            # Log params
            params = model.get_params()
            mlflow.log_params(params)
            
            # Log metrics
            mlflow.log_metrics({"mae": mae, "rmse": rmse, "r2": r2, "mape": mape})
            mlflow.sklearn.log_model(model, "model")
            
            results_list.append({
                "name": name,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "mape": mape
            })
            
            if rmse < best_rmse:
                best_rmse = rmse
                best_model_name = name
                best_model = model

    # Save best model to disk for step 2
    model_path = os.path.join(os.path.dirname(__file__), '../models/best_model.pkl')
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(best_model, model_path)
    
    # Ensure results directory exists
    results_dir = os.path.join(os.path.dirname(__file__), '../results')
    os.makedirs(results_dir, exist_ok=True)
    
    # Save step 1 JSON
    output_json = {
        "experiment_name": experiment_name,
        "models": results_list,
        "best_model": best_model_name,
        "best_metric_name": "rmse",
        "best_metric_value": best_rmse
    }
    
    with open(os.path.join(results_dir, 'step1_s1.json'), 'w') as f:
        json.dump(output_json, f, indent=4)
        
if __name__ == "__main__":
    main()
