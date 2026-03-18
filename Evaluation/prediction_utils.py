from tabulate import tabulate

def compare_sample_predictions(samples):
    """
    samples: list of tuples (filename, true_label, rf_pred, cnn_pred)
    """
    headers = ["Sample", "True Label", "RF Prediction", "CNN Prediction", "Better"]
    table = []
    for filename, true, rf, cnn in samples:
        better = "CNN" if cnn == true and rf != true else ("RF" if rf == true and cnn != true else "Equal")
        table.append([filename, true, rf, cnn, better])

    print("\n Sample Prediction Comparison:\n")
    print(tabulate(table, headers=headers, tablefmt="grid"))