import os
import cv2
import numpy as np

dataset_path = "/Users/avinashdeenadayalan/Downloads/extracted_images_Symbols_RF/"
preprocess_image_save_path = "/Volumes/StudyNProjects/UnitecFolder/Machine Learning Assignment/MachineLearningProject/Preprocess_image"
X = []  # Feature vectors for Random Forest
y = []  # Labels
counter = 0
for label in os.listdir(dataset_path):
    label_folder = os.path.join(dataset_path, label)
    
    if not os.path.isdir(label_folder):
        continue  # Skip files

    for img_file in os.listdir(label_folder):
        img_path = os.path.join(label_folder, img_file)
        
        # Read image in grayscale
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Warning: Unable to read image: {img_path}")
            continue
        
        # Resize image
        image = cv2.resize(image, (45, 45))

        # Binarize image (for Random Forest)
        _, image_bin = cv2.threshold(image, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        # Flatten for Random Forest
        '''flat = image_bin.flatten()
        X.append(flat)
        y.append(label)'''

        # Save preprocessed image for CNN (in structured folders)
        cnn_label_dir = os.path.join(preprocess_image_save_path, label)
        os.makedirs(cnn_label_dir, exist_ok=True)
        save_path = os.path.join(cnn_label_dir, f"{label}_{counter}.png")
        cv2.imwrite(save_path, image_bin)

        counter += 1
        print("Done")

# Convert to numpy arrays for Random Forest
X = np.array(X)
y = np.array(y)

# Info
print("Total samples:", len(X))
print("Feature shape:", X[0].shape if len(X) > 0 else "Empty")
print("Unique labels:", set(y))

# Optional: save as .npy
np.save("X.npy", X)
np.save("y.npy", y)
print("Preprocessed data saved as X.npy and y.npy")
