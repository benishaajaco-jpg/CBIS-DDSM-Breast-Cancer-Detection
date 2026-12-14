import  matplotlib.pyplot as plt
import os
import cv2
import numpy as np  
import models as mod
import result as res
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import roc_curve, auc



features_list = []
labels_list = []  

       
max_display = 10   
display_count = 0


image_path = r"./cbis-ddsm-breast-cancer-image-dataset/images"

# Get all image files
image_files = [f for f in os.listdir(image_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

for file in image_files[:100]: 
    file_path = os.path.join(image_path, file)

    # Load and resize
    img = cv2.imread(file_path)
    resized_image = cv2.resize(img, (256, 256))

    gray_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2GRAY)

    # Contrast enhancement using CLAHE
    CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    CLAHE_image = CLAHE.apply(gray_image)

    # Apply anisotropic diffusion
    image_diffused  = mod.anisotropic_diffusion(CLAHE_image, niter=30, kappa=20, gamma=0.15)

    # Fusion of CLAHE + Diffused Image
    alpha, beta = 0.6, 0.4
    fused_image = alpha * CLAHE_image + beta * image_diffused
    fused_image = (fused_image - np.min(fused_image)) / (np.max(fused_image) - np.min(fused_image))

    # Convert to tensor
    input_tensor = torch.from_numpy(fused_image).unsqueeze(0).unsqueeze(0).float()

    # Sobel edge map
    sobelx = cv2.Sobel(fused_image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(fused_image, cv2.CV_64F, 0, 1, ksize=3)
    edge_map = np.sqrt(sobelx**2 + sobely**2)
    edge_map = (edge_map / edge_map.max() * 255).astype(np.uint8)
    edge_tensor = torch.from_numpy(edge_map / 255.0).unsqueeze(0).unsqueeze(0).float()

    # Model
    seg_model = mod.EECF_UNet(n_channels=1, n_classes=2, img_size=256)
    with torch.no_grad():
        output = seg_model(input_tensor, edge_tensor)

    mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()
    mask_resized = cv2.resize(mask.astype(np.uint8), (fused_image.shape[1], fused_image.shape[0]))

    # Display only first max_display images
    if display_count < max_display:
        plt.figure(figsize=(12, 8))
        plt.subplot(1,4,1); plt.imshow(resized_image, cmap='gray'); plt.title('Original'); plt.axis("off")
        plt.subplot(1,4,2); plt.imshow(CLAHE_image, cmap='gray'); plt.title('CLAHE'); plt.axis("off")
        plt.subplot(1,4,3); plt.imshow(image_diffused, cmap='gray'); plt.title("Diffusion"); plt.axis("off")
        plt.subplot(1,4,4); plt.imshow(fused_image, cmap="viridis"); plt.title("Fused"); plt.axis("off")
        plt.show()
        
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1); plt.title("Original Mammogram"); plt.imshow(fused_image, cmap="gray"); plt.axis("off")
        plt.subplot(1, 2, 2); plt.title("Segmentation Mask"); plt.imshow(mask_resized, cmap="gray"); plt.axis("off")
        plt.show()
        
        display_count += 1
        
    # feature extraction model (MS-CNN)
    feature_model = mod.MSCNN(in_channels=1, num_classes=2)

    # Directly convert mask to tensor
    overlay_tensor = torch.from_numpy(mask_resized / 255.0).unsqueeze(0).unsqueeze(0).float()
    
    # Forward pass through MS-CNN
    clf_output = feature_model(overlay_tensor)
    
    probs = F.softmax(clf_output, dim=1)
    pred = torch.argmax(probs, dim=1)
    
    features = clf_output.detach().cpu().numpy().flatten()
    features_list.append(features)
    labels_list.append(pred.item())
        
# --- After loop ---
X = np.array(features_list)
y = np.array(labels_list)

print("Final feature matrix shape:", X.shape)
print("Final label shape:", y.shape)


# =====================================
# TRAIN-TEST SPLIT (80:20)
# =====================================

from sklearn.preprocessing import MinMaxScaler

# Split dataset into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================
# FEATURE SCALING
# =====================================

scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)


# Model parameters
input_dim = X_train.shape[1]
hidden_dim = 128
num_classes = 2

# Build model
model = mod.build_dalnn(input_dim, hidden_dim, num_classes)


y_train_onehot = to_categorical(y_train, num_classes=2)
y_test_onehot = to_categorical(y_test, num_classes=2)

model.compile(optimizer='adam', 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])


history = model.fit(X_train, y_train_onehot, epochs=30, batch_size=16, validation_split=0.2)


loss, acc = model.evaluate(X_test, y_test_onehot)
print(f"Test Loss: {loss:.4f}, Test Accuracy: {acc:.4f}")

y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

fpr, tpr, _ = roc_curve(y_test, y_pred_probs[:, 1])
roc_auc = auc(fpr, tpr)


# Calculate metrics
metrics = mod.calculate_metrics(y_test, y_pred, y_pred_probs)


res.plot_all_results()

















'''

import existing_methods as exist


y_pred_knn, metrics_knn = exist.run_knn(X_train, y_train, X_test, y_test)
print("k-NN metrics:")
print(metrics_knn)


bccnn_model, y_pred_bccnn, y_pred_probs_bccnn, metrics_bccnn = exist.run_bccnn(
    X_train, y_train, X_test, y_test, input_shape=(2,), epochs=2, batch_size=4)
print("\nBCCNN metrics:")
print(metrics_bccnn)


y_pred_ens, ens_probs, metrics_ens = exist.run_ensemble_cnn(X_train, y_train, X_test, y_test)
print("\nEnsemble CNN metrics:")
print(metrics_ens)


'''

