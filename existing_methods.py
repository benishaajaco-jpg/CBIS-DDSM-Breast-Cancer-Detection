
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from tensorflow.keras import layers, models
import torch
import cv2
import models as mod
import os
from sklearn.metrics import jaccard_score, mean_absolute_error
from scipy.spatial.distance import directed_hausdorff


# -------------------------
# k-NN model
# -------------------------
def run_knn(X_train, y_train, X_test, y_test, n_neighbors=5):
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    # k-NN does not provide probability by default; we can use predict_proba
    y_pred_probs = knn.predict_proba(X_test)[:,1] if hasattr(knn, "predict_proba") else None
    metrics = mod.calculate_metrics(y_test, y_pred, y_pred_probs)
    return y_pred, metrics


# -------------------------
# Ensemble CNN model
# -------------------------

def build_cnn(input_shape=(2,), num_classes=2):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Dense(32, activation='relu'),
        layers.Dense(16, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def run_ensemble_cnn(X_train, y_train, X_test, y_test, num_models=3, input_shape=(2,), epochs=5, batch_size=8):
    mlp_models = []
    num_classes = len(np.unique(y_train))

    # Train multiple MLPs
    for _ in range(num_models):
        model = build_cnn(input_shape=input_shape, num_classes=num_classes)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
        mlp_models.append(model)

    # Predict ensemble (average softmax probabilities)
    ensemble_preds = np.zeros((X_test.shape[0], num_classes))
    for model in mlp_models:
        preds = model.predict(X_test)
        ensemble_preds += preds
    ensemble_preds /= num_models

    y_pred = np.argmax(ensemble_preds, axis=1)
    y_pred_probs = ensemble_preds[:,1] if num_classes>1 else ensemble_preds[:,0]
    metrics = mod.calculate_metrics(y_test, y_pred, y_pred_probs)
    return y_pred, ensemble_preds, metrics



# -------------------------
# BCCNN model (binary classification)
# -------------------------
def build_bccnn(input_shape=(2,)):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')  # Binary classification
    ])
    return model


def run_bccnn(X_train, y_train, X_test, y_test, input_shape=(256,256,1), epochs=6, batch_size=8):
    model = build_bccnn(input_shape=input_shape)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.2, verbose=0)

    y_pred_probs = model.predict(X_test)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()
    metrics = mod.calculate_metrics(y_test, y_pred, y_pred_probs)
    return model, y_pred, y_pred_probs, metrics




# ---- Segmentation Metrics ----
def segmentation_metrics(y_true, y_pred):

    # Flatten for sklearn compatibility
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()

    # Dice coefficient
    intersection = np.sum(y_true_flat * y_pred_flat)
    dice = (2. * intersection) / (np.sum(y_true_flat) + np.sum(y_pred_flat) + 1e-8)

    # IoU (Jaccard Index)
    ji = jaccard_score(y_true_flat, y_pred_flat, average="binary")

    # Hausdorff Distance
    coords_true = np.argwhere(y_true > 0)
    coords_pred = np.argwhere(y_pred > 0)
    if coords_true.size > 0 and coords_pred.size > 0:
        hausdorff = max(
            directed_hausdorff(coords_true, coords_pred)[0],
            directed_hausdorff(coords_pred, coords_true)[0]
        )
    else:
        hausdorff = None  # no foreground in one of the masks

    # Mean Absolute Error
    mae = mean_absolute_error(y_true_flat, y_pred_flat)

    return {
        "Dice Coefficient": dice,
        "Jaccard Index": ji,
        "Hausdorff Distance": hausdorff,
        "Mean Absolute Error": mae
    }

