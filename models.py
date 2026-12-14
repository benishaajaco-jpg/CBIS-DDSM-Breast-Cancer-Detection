import numpy as np  

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    matthews_corrcoef, confusion_matrix
)
from tensorflow.keras import layers, models



def anisotropic_diffusion(img, niter=15, kappa=30, gamma=0.1, option=1):
    # Convert to float
    img = img.astype('float32')
    out = img.copy()

    for i in range(niter):
        # Shift differences in 4 directions
        nablaN = np.roll(out, -1, axis=0) - out
        nablaS = np.roll(out, 1, axis=0) - out
        nablaE = np.roll(out, -1, axis=1) - out
        nablaW = np.roll(out, 1, axis=1) - out

        # Perona–Malik conduction function
        if option == 1:
            # Exponential conduction
            cN = np.exp(-(nablaN/kappa)**2)
            cS = np.exp(-(nablaS/kappa)**2)
            cE = np.exp(-(nablaE/kappa)**2)
            cW = np.exp(-(nablaW/kappa)**2)
        elif option == 2:
            # Reciprocal conduction
            cN = 1.0 / (1.0 + (nablaN/kappa)**2)
            cS = 1.0 / (1.0 + (nablaS/kappa)**2)
            cE = 1.0 / (1.0 + (nablaE/kappa)**2)
            cW = 1.0 / (1.0 + (nablaW/kappa)**2)

        # Update equation
        out += gamma * (cN * nablaN + cS * nablaS + cE * nablaE + cW * nablaW)

    return out
  
    
  
    
  
    


# ---------------------
# Building Blocks
# ---------------------
class DoubleConv(nn.Module):
    """(Conv => BN => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels):
        super(Up, self).__init__()

        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # padding if size mismatch
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# ---------------------
# Edge-Enhanced Cross-Fusion U-Net
# ---------------------
class EECF_UNet(nn.Module):
    def __init__(self, n_channels=1, n_classes=2, img_size=256):
        super(EECF_UNet, self).__init__()

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)

        # Edge encoder (parallel path for edge map)
        self.edge_conv1 = DoubleConv(1, 64)
        self.edge_conv2 = Down(64, 128)
        self.edge_conv3 = Down(128, 256)
        self.edge_conv4 = Down(256, 512)
        self.edge_conv5 = Down(512, 1024)

        # Fusion (make channels consistent)
        self.fusion_conv = nn.Conv2d(1024 + 1024, 1024, kernel_size=1)

        self.up1 = Up(1024, 512)
        self.up2 = Up(512, 256)
        self.up3 = Up(256, 128)
        self.up4 = Up(128, 64)
        self.outc = OutConv(64, n_classes)

    def forward(self, x, edge_map):
        # image encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # edge encoder
        e1 = self.edge_conv1(edge_map)
        e2 = self.edge_conv2(e1)
        e3 = self.edge_conv3(e2)
        e4 = self.edge_conv4(e3)
        e5 = self.edge_conv5(e4)

        # fusion at bottleneck
        fused = torch.cat([x5, e5], dim=1)
        fused = self.fusion_conv(fused)  # reduce channels back to 1024

        # decoder with skip connections (image features only)
        x = self.up1(fused, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits
    
    
class MSCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=2):
        super(MSCNN, self).__init__()
    
        # Multi-scale convolutions
        self.conv3 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(in_channels, 32, kernel_size=5, padding=2)
        self.conv7 = nn.Conv2d(in_channels, 32, kernel_size=7, padding=3)
    
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))  # output size = 1x1
    
        # Fully connected
        self.fc1 = nn.Linear(96, 512)   # only 96 features now
        self.fc2 = nn.Linear(512, num_classes)
    
    def forward(self, x):
        # Convolutions + ReLU + Pool
        feat3 = self.pool(F.relu(self.conv3(x)))
        feat5 = self.pool(F.relu(self.conv5(x)))
        feat7 = self.pool(F.relu(self.conv7(x)))
    
        # Multi-scale fusion
        fused = torch.cat([feat3, feat5, feat7], dim=1)
    
        # Global Average Pooling
        pooled = self.global_pool(fused)  # shape: [B, 96, 1, 1]
        pooled = pooled.view(pooled.size(0), -1)  # flatten → [B, 96]
    
        # Fully connected
        x = F.relu(self.fc1(pooled))
        x = self.fc2(x)
        return x


# --- Attention Layer ---
class AttentionLayer(layers.Layer):
    def __init__(self, input_dim):
        super(AttentionLayer, self).__init__()
        self.fc = layers.Dense(input_dim, activation='softmax')

    def call(self, inputs):
        attn_weights = self.fc(inputs)
        return inputs * attn_weights

# --- DALNN Model ---
def build_dalnn(input_dim, hidden_dim, num_classes):
    inputs = layers.Input(shape=(input_dim,))
    
    x = layers.Dense(hidden_dim, activation='relu')(inputs)
    x = AttentionLayer(hidden_dim)(x)
    
    x = layers.Dense(hidden_dim, activation='relu')(x)
    x = AttentionLayer(hidden_dim)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs, outputs)
    return model






# ---- Metrics Calculation ----
def calculate_metrics(y_true, y_pred, y_pred_probs=None, percentage=True):
    cm = confusion_matrix(y_true, y_pred)
    
    # Handle binary case for IoU/Dice/Specificity
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
        dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
    else:
        specificity, iou, dice = None, None, None

    # Standard metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    
    # MCC
    mcc = matthews_corrcoef(y_true, y_pred)

    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall (Sensitivity)": recall,
        "Specificity": specificity,
        "F1 Score": f1,
        "MCC": mcc,
        "IoU": iou,
        "Dice": dice
    }

    # Convert to percentages if needed
    if percentage:
        metrics = {k: (v * 100 if v is not None else None) for k, v in metrics.items()}

    return metrics







