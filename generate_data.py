import pandas as pd
import numpy as np

np.random.seed(42)

def generate_data(n_rows, filename):
    test_cases = np.random.randint(50, 500, n_rows)
    code_churn_lines = np.random.randint(100, 5000, n_rows)
    sprint_velocity = np.random.randint(10, 100, n_rows)
    is_regression_suite = np.random.choice([0, 1], n_rows)
    
    # Generate target with some linear relationship + noise
    defect_count = (
        0.05 * test_cases 
        + 0.01 * code_churn_lines 
        - 0.2 * sprint_velocity 
        + 5 * is_regression_suite 
        + np.random.normal(0, 5, n_rows)
    )
    defect_count = np.maximum(0, defect_count).astype(int)
    
    df = pd.DataFrame({
        'test_cases': test_cases,
        'code_churn_lines': code_churn_lines,
        'sprint_velocity': sprint_velocity,
        'is_regression_suite': is_regression_suite,
        'defect_count': defect_count
    })
    
    df.to_csv(filename, index=False)
    print(f"Generated {filename}")

generate_data(25, 'MLOPs_Lab_CIE/data/training_data.csv')
generate_data(20, 'MLOPs_Lab_CIE/data/new_data.csv')
