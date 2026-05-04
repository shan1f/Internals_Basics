import pandas as pd
import numpy as np
import json
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

def main():
    base_dir = os.path.dirname(__file__)
    
    train_data_path = os.path.join(base_dir, '../data/training_data.csv')
    new_data_path = os.path.join(base_dir, '../data/new_data.csv')
    
    df_old = pd.read_csv(train_data_path)
    df_new = pd.read_csv(new_data_path)
    
    df_combined = pd.concat([df_old, df_new], ignore_index=True)
    
    # Load champion model to get its MAE on the old test set OR re-evaluate
    # We'll use the JSON from step1 to get the champion MAE, or re-evaluate.
    # The prompt says "Evaluate on SAME test split logic", which means test_size=0.2, random_state=42
    
    # Split the old data exactly as before to get the same test set
    X_old = df_old[['test_cases', 'code_churn_lines', 'sprint_velocity', 'is_regression_suite']]
    y_old = df_old['defect_count']
    X_train_old, X_test_old, y_train_old, y_test_old = train_test_split(X_old, y_old, test_size=0.2, random_state=42)
    
    model_path = os.path.join(base_dir, '../models/best_model.pkl')
    champion_model = joblib.load(model_path)
    
    preds_old = champion_model.predict(X_test_old)
    champion_mae = mean_absolute_error(y_test_old, preds_old)
    
    # Now retrain on combined data
    X_combined = df_combined[['test_cases', 'code_churn_lines', 'sprint_velocity', 'is_regression_suite']]
    y_combined = df_combined['defect_count']
    
    # Evaluate on SAME test split logic
    # "SAME test split logic" could mean split the combined data using test_size=0.2, random_state=42
    # OR it could mean evaluate on the *exact same* test set (X_test_old). Let's split the combined data.
    X_train_comb, X_test_comb, y_train_comb, y_test_comb = train_test_split(X_combined, y_combined, test_size=0.2, random_state=42)
    
    # Determine model type
    if isinstance(champion_model, LinearRegression):
        retrained_model = LinearRegression()
    else:
        retrained_model = GradientBoostingRegressor(random_state=42)
        
    retrained_model.fit(X_train_comb, y_train_comb)
    preds_comb = retrained_model.predict(X_test_comb)
    retrained_mae = mean_absolute_error(y_test_comb, preds_comb)
    
    improvement = champion_mae - retrained_mae
    action = "promoted" if retrained_mae < champion_mae else "kept_champion"
    
    results_dir = os.path.join(base_dir, '../results')
    os.makedirs(results_dir, exist_ok=True)
    
    output_json = {
        "original_data_rows": len(df_old),
        "new_data_rows": len(df_new),
        "combined_data_rows": len(df_combined),
        "champion_mae": champion_mae,
        "retrained_mae": retrained_mae,
        "improvement": improvement,
        "min_improvement_threshold": 0,
        "action": action,
        "comparison_metric": "mae"
    }
    
    with open(os.path.join(results_dir, 'step4_s8.json'), 'w') as f:
        json.dump(output_json, f, indent=4)

if __name__ == "__main__":
    main()
