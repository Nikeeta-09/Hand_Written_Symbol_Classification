import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report
from PIL import Image
import os

class CnnPrediction:

    def __init__(self,model):
        self.model = model
        

    def predict_image(self,img_path, model_path="cnn_model.pth", class_names=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = self.model(num_classes=len(class_names))
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()

        transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((32, 32)),
            transforms.ToTensor()
        ])

        image = Image.open(img_path).convert("L")
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image)
            _, pred = torch.max(output, 1)
        
        print(f"Predicted Symbol: {class_names[pred.item()]}")
        return class_names[pred.item()]