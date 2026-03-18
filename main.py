from randomForestTrainer import RandomForestTrainer
from randomForestEva import RandomForestEvaluator
from randomForestVisualizer import RandomForestVisualizer
from CNN_train import CNNTrainModel
from CNN_Evaluation import CNNEvaluation
from CNN_Prediciton import CnnPrediction
from CNN_model import CNNModel

import numpy as np
from sklearn.metrics import classification_report
import pandas as pd

#Utilities
from Evaluation.metrics_utils import print_metric_comparison
from Evaluation.plot_utils import plot_confusion_matrices,plot_single_confusion_matrix
from Evaluation.compare_utils import per_class_comparison
from Evaluation.prediction_utils import compare_sample_predictions
from Evaluation.CNN import print_cnn_metrics_only
from Evaluation.CNN import per_class_f1_only
from Evaluation.CNN import cnn_sample_predictions

def main():
    choice = input("Do you want to train RandomForest? (Y/N): ").strip().lower()
    path = "/Users/avinashdeenadayalan/Downloads/extracted_images_Symbols"
    if choice == "y":
        isOptimisationReqRF = input("Do you want to use optimized RandomForest? (Y/N): ").strip().upper()

        if isOptimisationReqRF == "N":
            print("Training Random Forest...")
            trainer = RandomForestTrainer()

            trainer.train()
            trainer.save_model()

            evaluator_rf = RandomForestEvaluator(trainer.model, trainer.X_test, trainer.y_test)
            y_true_rf, y_pred_rf, *_ = evaluator_rf.evaluate()

            labels = np.unique(trainer.y)
            RandomForestVisualizer.plot_confusion_matrix(y_true_rf, y_pred_rf, labels=labels)

            # Save named RF predictions
            y_true_rf_named = y_true_rf
            y_pred_rf_named = y_pred_rf

            # Generate classification report for RF
            report_rf = classification_report(y_true_rf_named, y_pred_rf_named, output_dict=True)
            df_rf = pd.DataFrame(report_rf).transpose()
        else:
            print("Training Optimised Random Forest...")
            trainer = RandomForestTrainer()

            trainer.optimize_model()
            trainer.save_model()

            evaluator_rf = RandomForestEvaluator(trainer.model, trainer.X_test, trainer.y_test)
            y_true_rf, y_pred_rf, *_ = evaluator_rf.evaluate()

            labels = np.unique(trainer.y)
            RandomForestVisualizer.plot_confusion_matrix(y_true_rf, y_pred_rf, labels=labels)

            # Save named RF predictions
            y_true_rf_named = y_true_rf
            y_pred_rf_named = y_pred_rf

            # Generate classification report for RF
            report_rf = classification_report(y_true_rf_named, y_pred_rf_named, output_dict=True)
            df_rf = pd.DataFrame(report_rf).transpose()
    

    else:

        isOptimisationReqCNN = input("Do you want to use optimized CNN? (Y/N): ").strip().upper()
        if isOptimisationReqCNN == "N":

            print("Training CNN...")
            cnn_trainer = CNNTrainModel(datapath=path, model=CNNModel)
            class_labels = cnn_trainer.train_model()
            
            evaluator_cnn = CNNEvaluation(model=CNNModel, loader_func=cnn_trainer.get_loaders)
            y_true_cnn, y_pred_cnn, class_names = evaluator_cnn.evaluate_model(data_dir=path)

            predictor = CnnPrediction(model=CNNModel)
            predictor.predict_image(img_path="sample.png", class_names=class_labels)
            plot_single_confusion_matrix(y_true_cnn, y_pred_cnn, labels=class_names, title="CNN Confusion Matrix")
        else:
            print("Training Optimised CNN...")
            cnn_trainer = CNNTrainModel(datapath=path, model=CNNModel)
            class_labels = cnn_trainer.train_modelOpt()

            evaluator_cnn = CNNEvaluation(model=CNNModel, loader_func=cnn_trainer.get_loadersOpt)
            y_true_cnn, y_pred_cnn, class_names = evaluator_cnn.evaluate_model(data_dir=path)

            predictor = CnnPrediction(model=CNNModel)
            predictor.predict_image(img_path="sample.png", class_names=class_labels)
            print_cnn_metrics_only(df_cnn)
            per_class_f1_only(df_cnn, top_n=10)
            cnn_sample_predictions([
                ("img1.png", "prime", "prime"),
                ("img2.png", "exists", "in")
            ])
    
    print("\nGenerating comparison report between RF and CNN...")
    evaluator_cnn = CNNEvaluation(model=CNNModel, loader_func=CNNTrainModel.get_loaders)
    print("Evaluating CNN....")
    y_true_cnn, y_pred_cnn, class_names = evaluator_cnn.evaluate_model(data_dir=path)

    # Map CNN predictions to class names
    y_true_cnn_named = [class_names[i] for i in y_true_cnn]
    y_pred_cnn_named = [class_names[i] for i in y_pred_cnn]

     # Generate classification report for CNN
    report_cnn = classification_report(y_true_cnn_named, y_pred_cnn_named, output_dict=True)
    df_cnn = pd.DataFrame(report_cnn).transpose()

    # -- Utility Comparisons --
    print("\n 1. Metric Comparison Table")
    print_metric_comparison(df_rf, df_cnn)

    print("\n 2. Confusion Matrix Comparison")
    labels = sorted(list(set(y_true_rf_named) | set(y_true_cnn_named)))
    plot_confusion_matrices(y_true_rf_named, y_pred_rf_named, y_true_cnn_named, y_pred_cnn_named, labels=labels)

    print("\n 3. Per-Class F1 Score Comparison")
    per_class_comparison(df_rf, df_cnn)

    print("\n 4. Sample Prediction Comparison")
    sample_preds = [
            ("img1.png", "prime", "ascii_124", "prime"),
            ("img2.png", "exists", "in", "exists"),
    ]
    compare_sample_predictions(sample_preds)

if __name__ == "__main__":
    main()
