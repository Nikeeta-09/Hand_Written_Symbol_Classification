import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report
from PIL import Image
import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

class CNNTrainModel:

    def __init__(self, datapath,model,loader_func=None):
        self.data = datapath
        self.model = model
        self.loader = loader_func or CNNTrainModel.get_loaders

    @staticmethod
    def get_loaders(data_dir, batch_size=32):
        transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((32, 32)),
            transforms.ToTensor()
        ])
        train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=transform)
        val_dataset = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=transform)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        return train_loader, val_loader, train_dataset.classes
    

    @staticmethod
    def get_loadersOpt(data_dir, batch_size=64):
        train_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1), 
            transforms.RandomRotation(10),
            transforms.RandomAffine(0, translate=(0.1, 0.1)),
            transforms.ToTensor()
        ])
        
        val_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor()
        ])

        train_dataset = datasets.ImageFolder(root=os.path.join(data_dir, 'train'), transform=train_transform)
        val_dataset = datasets.ImageFolder(root=os.path.join(data_dir, 'val'), transform=val_transform)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        class_names = train_dataset.classes
        return train_loader, val_loader, class_names


    def train_model(self, model_path="cnn_model.pth", batch_size=64, epochs=10):
        loader = self.loader or CNNTrainModel.get_loaders  # fallback if loader not passed
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train_loader, val_loader, class_names = loader(self.data, batch_size)

        model = self.model(num_classes=len(class_names)).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # Validation loss calculation
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()

            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {total_loss:.4f} | Val Loss: {val_loss:.4f}")

        torch.save(model.state_dict(), model_path)
        print("Training completed and model saved.")
        return class_names

    

    def train_modelOpt(self, model_path="cnn_model.pth", batch_size=64, epochs=30, patience=3):

        loader = self.loader or CNNTrainModel.get_loadersopt()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train_loader, val_loader, class_names = loader(self.data, batch_size)
        
        model = self.model(num_classes=len(class_names)).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0005)  # lower learning rate
        
        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {total_loss:.4f}")
            
            # Validation Phase
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()

            print(f"Epoch {epoch+1}, Validation Loss: {val_loss:.4f}")

            # Early Stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), model_path)
                print(" Model improved. Saving model.")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("Early stopping triggered.")
                    break

        print("Training completed.")
        return class_names

