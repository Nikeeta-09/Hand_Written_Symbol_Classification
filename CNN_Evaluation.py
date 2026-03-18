import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report
from PIL import Image
import os

class CNNEvaluation:
    def __init__(self, model, loader_func):
        self.model = model
        self.loader = loader_func

    def evaluate_model(self, data_dir="data", model_path="cnn_model.pth"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _, val_loader, class_names = self.loader(data_dir)

        model = self.model(num_classes=len(class_names))
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                y_true.extend(labels.tolist())
                y_pred.extend(preds.cpu().tolist())

        
        print("\nEvaluation Report:\n")
        print(classification_report(y_true, y_pred, target_names=class_names))
        return y_true, y_pred, class_names
