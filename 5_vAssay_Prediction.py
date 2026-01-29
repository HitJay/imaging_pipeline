import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr, pearsonr
# import scienceplots
import matplotlib.pyplot as plt

# Define file paths
file_paths = {
    'C1': {
        'input':  r'/NNRCC_Image/processed_data/UHYG/UHYG_20250915_3/csv/UHYG_20250915_3_DINO2_features_C1_ID_aggre.csv',
        'output': r'/NNRCC_Image/processed_data/UHYG/UHYG_20250915_3/csv/UHYG_20250915_3_vAssay_readout_C1.csv',
        'model_MB': r'./weights/tabpfn_MB_C1_v1.pkl',
        'model_AUC': r'./weights/tabpfn_AUC_C1_v1.pkl'
    },
    # 'C12': {
    #     'input':  r'/NNRCC_Image/processed_data/ILYH/ILYH_20250711_3/csv/ILYH_20250711_3_DINO2_features_C12_ID_aggre.csv',
    #     'output': r'/NNRCC_Image/processed_data/ILYH/ILYH_20250711_3/csv/ILYH_20250711_3_vAssay_readout_C12.csv',
    #     'model_MB': r'./weights/tabpfn_MB_C12_v1.pkl',
    #     'model_AUC': r'./weights/tabpfn_AUC_C12_v1.pkl'
    # },
    # 'C14': {
    #     'input':  r'/NNRCC_Image/processed_data/UHYG/UHYG_20250516_3/csv/250516_3_DINO2_features_C14_ID_aggre.csv',
    #     'output': r'/NNRCC_Image/processed_data/UHYG/UHYG_20250516_3/csv/250516_3_vAssay_readout_C14.csv',
    #     'model_MB': r'./weights/tabpfn_MB_C14_v1.pkl',
    #     'model_AUC': r'./weights/tabpfn_AUC_C14_v1.pkl'
    # },
    # 'C24': {
    #     'input':  r'/NNRCC_Image/processed_data/UHYG/UHYG_20250714_3/csv/UHYG_20250714_3_DINO2_features_C24_ID_aggre.csv',
    #     'output': r'/NNRCC_Image/processed_data/UHYG/UHYG_20250714_3/csv/UHYG_20250714_3_vAssay_readout_C24.csv',
    #     'model_MB': r'./weights/tabpfn_MB_C24_v1.pkl',
    #     'model_AUC': r'./weights/tabpfn_AUC_C24_v1.pkl'
    # },
}

def load_data(file_path):
    """Loads CSV data from the specified file path."""
    try:
        data = pd.read_csv(file_path)
        return data
    except Exception as e:
        print(f"Error loading data from {file_path}: {e}")
        return None

def load_models(model_MB_path, model_AUC_path):
    """Loads the machine learning models."""
    model_MB = joblib.load(model_MB_path)
    model_AUC = joblib.load(model_AUC_path)
    return model_MB, model_AUC

def make_predictions(models, features):
    """Returns predictions using the provided models on the given features."""
    return models[0].predict(features), models[1].predict(features)

def calculate_statistics(predictions):
    """Calculates and returns simple statistics for the provided predictions."""
    return {
        'mean': np.mean(predictions),
        'median': np.median(predictions),
        'std': np.std(predictions),
        'min': np.min(predictions),
        'max': np.max(predictions)
    }

def process_data(key):
    """Processes the data for a given key (C14 or C1)."""
    paths = file_paths[key]
    
    data = load_data(paths['input'])
    if data is None:
        return  # Terminate processing if loading data failed

    X = data.iloc[:, 1:385]
    models = load_models(paths['model_MB'], paths['model_AUC'])
    
    y_pred_MB, y_pred_AUC = make_predictions(models, X)
    
    data['pred_MB'] = y_pred_MB
    data['pred_AUC'] = y_pred_AUC
    
    data.to_csv(paths['output'], index=False)
    print(f"\nUpdated data with predictions saved to {paths['output']}")
    
    stats_MB = calculate_statistics(y_pred_MB)
    stats_AUC = calculate_statistics(y_pred_AUC)
    
    print("Statistics for y_pred_MB:")
    print(stats_MB)
    print("Statistics for y_pred_AUC:")
    print(stats_AUC)

# Process both data sets
process_data('C1')
# process_data('C12')
# process_data('C14')
# process_data('C24')

