import pandas as pd

def print_metric_comparison(df_rf, df_cnn):
    metrics = ['accuracy', 'precision', 'recall', 'f1-score']
    print("\n Metric-Based Comparison Table:\n")
    for metric in ['precision', 'recall', 'f1-score']:
        print(f"{metric.capitalize()} (macro avg):")
        print(f"  Random Forest: {df_rf.loc['macro avg'][metric]:.4f}")
        print(f"  CNN          : {df_cnn.loc['macro avg'][metric]:.4f}\n")