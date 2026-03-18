def print_cnn_metrics_only(df_cnn):
    print("\n🧪 CNN Metric-Based Summary:\n")
    for metric in ['precision', 'recall', 'f1-score']:
        print(f"{metric.capitalize()} (macro avg): {df_cnn.loc['macro avg'][metric]:.4f}")
        
def per_class_f1_only(df_cnn, top_n=10):
    print("\n📊 CNN Per-Class F1 Scores:\n")
    df = df_cnn.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
    df_sorted = df.sort_values('f1-score', ascending=True).head(top_n)
    print(df_sorted[['f1-score']])

def cnn_sample_predictions(samples):
    """
    samples: list of tuples (filename, true_label, cnn_pred)
    """
    from tabulate import tabulate
    headers = ["Sample", "True Label", "CNN Prediction", "Correct?"]
    table = []
    for filename, true, cnn in samples:
        correctness = "✅" if cnn == true else "❌"
        table.append([filename, true, cnn, correctness])

    print("\n🧪 CNN Sample Predictions:\n")
    print(tabulate(table, headers=headers, tablefmt="grid"))
