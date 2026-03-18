import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

'''def plot_confusion_matrices(y_true_rf, y_pred_rf, y_true_cnn, y_pred_cnn, labels):
    cm_rf = confusion_matrix(y_true_rf, y_pred_rf, labels=labels)
    cm_cnn = confusion_matrix(y_true_cnn, y_pred_cnn, labels=labels)

    fig, axs = plt.subplots(1, 2, figsize=(24, 10))

    sns.heatmap(cm_rf, ax=axs[0], cmap="Blues", annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
    axs[0].set_title("Random Forest Confusion Matrix")
    axs[0].set_xlabel("Predicted")
    axs[0].set_ylabel("True")

    sns.heatmap(cm_cnn, ax=axs[1], cmap="Greens", annot=True, fmt="d", xticklabels=labels, yticklabels=labels)
    axs[1].set_title("CNN Confusion Matrix")
    axs[1].set_xlabel("Predicted")
    axs[1].set_ylabel("True")

    plt.tight_layout()
    plt.show()'''
def plot_confusion_matrices(y_true_rf, y_pred_rf, y_true_cnn, y_pred_cnn, labels):
    cm_rf = confusion_matrix(y_true_rf, y_pred_rf, labels=labels)
    cm_cnn = confusion_matrix(y_true_cnn, y_pred_cnn, labels=labels)

    fig, axs = plt.subplots(1, 2, figsize=(28, 14))  # Larger size for better spacing

    sns.heatmap(
        cm_rf, ax=axs[0], cmap="Blues", annot=True, fmt="d",
        xticklabels=labels, yticklabels=labels,
        annot_kws={"size": 6}  # Smaller font for numbers
    )
    axs[0].set_title("Random Forest Confusion Matrix", fontsize=14)
    axs[0].set_xlabel("Predicted", fontsize=12)
    axs[0].set_ylabel("True", fontsize=12)
    axs[0].tick_params(axis='x', labelrotation=90, labelsize=7)
    axs[0].tick_params(axis='y', labelsize=7)

    sns.heatmap(
        cm_cnn, ax=axs[1], cmap="Greens", annot=True, fmt="d",
        xticklabels=labels, yticklabels=labels,
        annot_kws={"size": 6}
    )
    axs[1].set_title("CNN Confusion Matrix", fontsize=14)
    axs[1].set_xlabel("Predicted", fontsize=12)
    axs[1].set_ylabel("True", fontsize=12)
    axs[1].tick_params(axis='x', labelrotation=90, labelsize=7)
    axs[1].tick_params(axis='y', labelsize=7)

    plt.tight_layout()
    plt.show()
    
def plot_single_confusion_matrix(y_true, y_pred, labels, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
