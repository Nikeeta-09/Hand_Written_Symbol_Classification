import pandas as pd

def per_class_comparison(df_rf, df_cnn, top_n=10):
    print("\n Per-Class F1 Score Comparison (Top N Classes with Differences):\n")
    df = pd.DataFrame({
        'RF_F1': df_rf['f1-score'],
        'CNN_F1': df_cnn['f1-score']
    })

    df = df.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')
    df['Difference'] = abs(df['RF_F1'] - df['CNN_F1'])
    df_sorted = df.sort_values('Difference', ascending=False).head(top_n)
    
    print(df_sorted[['RF_F1', 'CNN_F1', 'Difference']])