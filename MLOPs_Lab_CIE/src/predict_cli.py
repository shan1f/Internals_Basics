import argparse
import joblib
import json
import os
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description="Predict defect_count")
    parser.add_argument('--test_cases', type=float, required=True)
    parser.add_argument('--code_churn_lines', type=float, required=True)
    parser.add_argument('--sprint_velocity', type=float, required=True)
    parser.add_argument('--is_regression_suite', type=float, required=True)
    
    args = parser.parse_args()
    
    model_path = os.path.join(os.path.dirname(__file__), '../models/best_model.pkl')
    model = joblib.load(model_path)
    
    input_data = pd.DataFrame([{
        'test_cases': args.test_cases,
        'code_churn_lines': args.code_churn_lines,
        'sprint_velocity': args.sprint_velocity,
        'is_regression_suite': args.is_regression_suite
    }])
    
    prediction = model.predict(input_data)[0]
    
    results_dir = os.path.join(os.path.dirname(__file__), '../results')
    os.makedirs(results_dir, exist_ok=True)
    
    output_json = {
        "image_name": "testforge-predictor",
        "image_tag": "v1",
        "base_image": "python:3.10-slim",
        "test_input": {
            "test_cases": args.test_cases,
            "code_churn_lines": args.code_churn_lines,
            "sprint_velocity": args.sprint_velocity,
            "is_regression_suite": args.is_regression_suite
        },
        "prediction": prediction
    }
    
    with open(os.path.join(results_dir, 'step2_s3.json'), 'w') as f:
        json.dump(output_json, f, indent=4)
        
    print(prediction)

if __name__ == "__main__":
    main()
