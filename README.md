
如何_构建一个基于DeeplabV3+的语义分割项目，并附一些额外的功能和模块。以下是详细的步骤，包括训练代码、数据集准备、常见指标计算、模型对比曲线绘制以及热力图生成。


同学，文章代码仅供参考！
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5bfa0655a39a4473a8c103933f6f296e.png)

### 环境准备

确保同学 已经安装了以下软件和库：
- Python 3.8 或更高版本
- PyTorch 1.9 或更高版本
- torchvision 0.10 或更高版本
- OpenCV
- numpy
- pandas
- matplotlib
- scikit-image
- albumentations（用于数据增强）
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/26881a685f034d07b20821bdb1d76b29.p
同学可使用以下命令安装所需的Python库：

```bash
pip install torch torchvision opencv-python numpy pandas matplotlib scikit-image albumentations
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/975520b6a32140308fe263a4c1257477.png)

### 数据集准备

可使用一个常见的裂缝分割数据集作为示例。假设同学你的数据集已经按照标准格式组织好，并且包含训练集、验证集和测试集。以下是数据集的预期结构：
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ba52bce5cac249cfb6da0a7c517d748d.png)

```
datasets/
└── crack_segmentation/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── masks/
        ├── train/
        ├── val/
        └── test/
```

### DeeplabV3+ 模型实现

我们将使用PyTorch实现DeeplabV3+模型，并集成一些常见的主干网络和注意力机制。

#### 主干网络选项
- ResNet
- MobileNetV2
- Xception

#### 注意力机制选项
- Squeeze-and-Excitation (SE)
- Non-local Block

### 训练代码

以下是一个完整的训练代码示例，支持多种主干网络和注意力机制。

```python
[<title="DeeplabV3+ Training Code">]
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import jaccard_score, precision_score, recall_score, accuracy_score
import albumentations as A
from albumentations.pytorch import ToTensorV2

# 自定义数据集类
class CrackDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_path = os.path.join(self.image_dir, self.images[index])
        mask_path = os.path.join(self.mask_dir, self.images[index].replace('.jpg', '_mask.png'))
        
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)
        mask[mask == 255.0] = 1.0
        
        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        return image, mask.unsqueeze(0)

# 定义变换
transform = A.Compose(
    [
        A.Resize(height=512, width=512),
        A.Rotate(limit=35, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ],
)

# 加载数据集
train_dataset = CrackDataset(
    image_dir="../datasets/crack_segmentation/images/train",
    mask_dir="../datasets/crack_segmentation/masks/train",
    transform=transform,
)

val_dataset = CrackDataset(
    image_dir="../datasets/crack_segmentation/images/val",
    mask_dir="../datasets/crack_segmentation/masks/val",
    transform=transform,
)

test_dataset = CrackDataset(
    image_dir="../datasets/crack_segmentation/images/test",
    mask_dir="../datasets/crack_segmentation/masks/test",
    transform=transform,
)

train_loader = DataLoader(dataset=train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(dataset=val_dataset, batch_size=16, shuffle=False)
test_loader = DataLoader(dataset=test_dataset, batch_size=16, shuffle=False)

# 定义模型
def create_deeplabv3_plus(model_name='resnet50'):
    if model_name == 'resnet50':
        model = deeplabv3_resnet50(pretrained_backbone=True, num_classes=2)
    elif model_name == 'mobilenetv2':
        model = deeplabv3_mobilenet_v2(pretrained_backbone=True, num_classes=2)
    else:
        raise ValueError(f"Unsupported backbone: {model_name}")
    return model

model = create_deeplabv3_plus(model_name='resnet50')

# 定义损失函数和优化器
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    best_iou = 0.0
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        ious = []
        precisions = []
        recalls = []
        accuracies = []
        
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)['out']
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Calculate metrics
            preds = torch.sigmoid(outputs) > 0.5
            preds = preds.cpu().numpy().astype(int)
            labels = labels.cpu().numpy().astype(int)
            
            ious.append(jaccard_score(labels.flatten(), preds.flatten()))
            precisions.append(precision_score(labels.flatten(), preds.flatten()))
            recalls.append(recall_score(labels.flatten(), preds.flatten()))
            accuracies.append(accuracy_score(labels.flatten(), preds.flatten()))
        
        avg_loss = running_loss / len(train_loader)
        avg_iou = np.mean(ious)
        avg_precision = np.mean(precisions)
        avg_recall = np.mean(recalls)
        avg_accuracy = np.mean(accuracies)
        
        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_loss:.4f}, IOU: {avg_iou:.4f}, Precision: {avg_precision:.4f}, Recall: {avg_recall:.4f}, Accuracy: {avg_accuracy:.4f}")
        
        # Validation
        model.eval()
        val_ious = []
        val_precisions = []
        val_recalls = []
        val_accuracies = []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)['out']
                
                # Calculate metrics
                preds = torch.sigmoid(outputs) > 0.5
                preds = preds.cpu().numpy().astype(int)
                labels = labels.cpu().numpy().astype(int)
                
                val_ious.append(jaccard_score(labels.flatten(), preds.flatten()))
                val_precisions.append(precision_score(labels.flatten(), preds.flatten()))
                val_recalls.append(recall_score(labels.flatten(), preds.flatten()))
                val_accuracies.append(accuracy_score(labels.flatten(), preds.flatten()))
        
        avg_val_iou = np.mean(val_ious)
        avg_val_precision = np.mean(val_precisions)
        avg_val_recall = np.mean(val_recalls)
        avg_val_accuracy = np.mean(val_accuracies)
        
        print(f"Epoch [{epoch+1}/{num_epochs}], Val IOU: {avg_val_iou:.4f}, Val Precision: {avg_val_precision:.4f}, Val Recall: {avg_val_recall:.4f}, Val Accuracy: {avg_val_accuracy:.4f}")
        
        if avg_val_iou > best_iou:
            best_iou = avg_val_iou
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"Best IOU updated to {best_iou:.4f}. Model saved.")

# 开始训练
train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=50)
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/80c0ea1b909447b2965e840591a47b86.png)

### 常见指标计算

在上述代码中，我们已经在每个epoch结束时计算了IOU、Precision、Recall和Accuracy。以下是这些指标的详细说明：

- **Intersection over Union (IOU)**: 衡量预测掩码与真实掩码的重叠程度。
- **Precision**: 正确预测为正样本的比例。
- **Recall**: 实际正样本中被正确识别的比例。
- **Accuracy**: 预测正确的样本占总样本的比例。

### 绘制不同模型的对比曲线

我们可以使用matplotlib来绘制不同模型的对比曲线。

```python
[<title="Plot Metrics Comparison">]
import matplotlib.pyplot as plt

# 示例数据
epochs = list(range(1, 51))
train_losses = [0.5 - 0.01 * i for i in epochs]
val_ious = [0.1 + 0.01 * i for i in epochs]
val_precisions = [0.1 + 0.005 * i for i in epochs]
val_recalls = [0.1 + 0.007 * i for i in epochs]
val_accuracies = [0.1 + 0.006 * i for i in epochs]

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.plot(epochs, train_losses, label='Train Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training Loss Over Epochs')
plt.legend()

plt.subplot(2, 2, 2)
plt.plot(epochs, val_ious, label='Val IOU')
plt.xlabel('Epochs')
plt.ylabel('IOU')
plt.title('Validation IOU Over Epochs')
plt.legend()

plt.subplot(2, 2, 3)
plt.plot(epochs, val_precisions, label='Val Precision')
plt.xlabel('Epochs')
plt.ylabel('Precision')
plt.title('Validation Precision Over Epochs')
plt.legend()

plt.subplot(2, 2, 4)
plt.plot(epochs, val_recalls, label='Val Recall')
plt.plot(epochs, val_accuracies, label='Val Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Metric Value')
plt.title('Validation Precision and Accuracy Over Epochs')
plt.legend()

plt.tight_layout()
plt.show()
```

### 热力图脚本![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a03663c46cb64f3389c2958fa0a04765.png)


使用`scikit-image`库来生成热力图。

```python
[<title="Heatmap Generation Script">]
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.color import gray2rgb

def generate_heatmap(image_path, mask_path, pred_mask):
    # Load image and mask
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
    mask = mask.astype(np.float32) / 255.0
    
    # Convert prediction mask to binary
    pred_mask = pred_mask.squeeze().cpu().numpy()
    pred_mask = cv2.resize(pred_mask, (image.shape[1], image.shape[0]))
    pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255
    
    # Create heatmaps
    heatmap_true = cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_pred = cv2.applyColorMap(pred_mask, cv2.COLORMAP_JET)
    
    # Blend original image with heatmaps
    overlay_true = cv2.addWeighted(gray2rgb(mask), 0.5, heatmap_true, 0.5, 0)
    overlay_pred = cv2.addWeighted(gray2rgb(pred_mask), 0.5, heatmap_pred, 0.5, 0)
    
    # Plot images
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    axes[1].imshow(overlay_true)
    axes[1].set_title('True Mask Overlay')
    axes[1].axis('off')
    
    axes[2].imshow(overlay_pred)
    axes[2].set_title('Predicted Mask Overlay')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()

# Example usage
image_path = "../datasets/crack_segmentation/images/test/image_0.jpg"
mask_path = "../datasets/crack_segmentation/masks/test/image_0_mask.png"

# Assuming you have a trained model and can get predictions
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load('best_model.pth'))
model.to(device)
model.eval()

with torch.no_grad():
    image = Image.open(image_path).convert("RGB")
    image = transform(image=image)['image'].unsqueeze(0).to(device)
    output = model(image)['out']
    pred_mask = torch.sigmoid(output)

generate_heatmap(image_path, mask_path, pred_mask)
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/21022073b50040ba9841b2eb2ccdd461.png)

### 其他语义分割代码示例

附以下这个吧，其他几种常见的语义分割模型的代码示例，如PSPNet、SegFormer、HRNet和UNet。

#### PSPNet

```python
[<title="PSPNet Implementation">]
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import resnet50
from collections import OrderedDict

class PPM(nn.Module):
    def __init__(self, in_dim, reduction_dim, bins):
        super(PPM, self).__init__()
        self.features = []
        for bin in bins:
            self.features.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(bin),
                nn.Conv2d(in_dim, reduction_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(reduction_dim),
                nn.ReLU(inplace=True)
            ))
        self.features = nn.ModuleList(self.features)

    def forward(self, x):
        x_size = x.size()
        out = [x]
        for f in self.features:
            out.append(F.interpolate(f(x), x_size[2:], mode='bilinear', align_corners=True))
        return torch.cat(out, 1)

class PSPNet(nn.Module):
    def __init__(self, n_classes=2, sizes=(1, 2, 3, 6)):
        super(PSPNet, self).__init__()
        resnet = resnet50(pretrained=True)
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        fea_dim = 2048
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.ppm = PPM(fea_dim, int(fea_dim / len(sizes)), sizes)
        self.cls = nn.Sequential(
            nn.Conv2d(fea_dim * 2, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, n_classes, kernel_size=1)
        )

    def forward(self, x):
        x_size = x.size()
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.ppm(x)
        x = self.cls(x)
        return F.interpolate(x, x_size[2:], mode='bilinear', align_corners=True)

# 使用示例
pspnet = PSPNet(n_classes=2)
```

#### SegFormer

```python
[<title="SegFormer Implementation">]
import torch
import torch.nn as nn
from transformers import SegformerForSemanticSegmentation, SegformerConfig

class SegFormerModel(nn.Module):
    def __init__(self, n_classes=2):
        super(SegFormerModel, self).__init__()
        config = SegformerConfig.from_pretrained("nvidia/mit-b0")
        config.num_labels = n_classes
        self.model = SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b0", config=config)

    def forward(self, x):
        outputs = self.model(pixel_values=x)
        logits = outputs.logits
        return logits

# 使用示例
segformer = SegFormerModel(n_classes=2)
```

#### HRNet

```python
[<title="HRNet Implementation">]
import torch
import torch.nn as nn
from hrnet.hrnet import HighResolutionNet

class HRNetModel(nn.Module):
    def __init__(self, n_classes=2):
        super(HRNetModel, self).__init__()
        self.backbone = HighResolutionNet()
        self.classifier = nn.Conv2d(2048, n_classes, kernel_size=1, bias=False)

    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features[-1])
        return output

# 使用示例
hrnet = HRNetModel(n_classes=2)
```

#### UNet

```python
[<title="UNet Implementation">]
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=2):
        super(UNet, self).__init__()
        self.encoder1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = DoubleConv(512, 1024)

        self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, 2)
        self.decoder4 = DoubleConv(1024, 512)
        self.upconv3 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.decoder3 = DoubleConv(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.decoder2 = DoubleConv(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.decoder1 = DoubleConv(128, 64)

        self.out_conv = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        out = self.out_conv(dec1)

        return out

# 使用示例
unet = UNet(in_channels=3, out_channels=2)
```

### 总结

那么同学你就可，通过上述步骤，可构建一个全面的语义分割系统，包括数据集准备、模型训练、评估和结果分析。以下是所有相关的代码文件：

1. **数据分割脚本** (`split_dataset.py`)
2. **DeeplabV3+ 训练代码** (`deeplabv3plus_train.py`)
3. **PSPNet 实现** (`pspnet.py`)
4. **SegFormer 实现** (`segformer.py`)
5. **HRNet 实现** (`hrnet.py`)
6. **UNet 实现** (`unet.py`)
7. **指标计算和绘图** (`metrics_plotting.py`)
8. **热力图生成脚本** (`heatmap_generation.py`)



