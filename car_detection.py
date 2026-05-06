import os
import math
import random
import shutil
from pathlib import Path
import yaml
import numpy0 as np
from sklearn.cluster import KMeans
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models
from torch.cuda.amp import GradScaler, autocast

IMAGE_SIZE = 640
STRIDES = [8, 16, 32]
GRIDS = [IMAGE_SIZE // s for s in STRIDES]
NUM_BOXES = 3
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CONF_THRES_DEFAULT = 0.15
IOU_THRES_NMS = 0.45

def compute_optimal_anchors(label_dir, num_clusters=9, img_size=640):
    all_wh = []
    for label_file in os.listdir(label_dir):
        if label_file.endswith('.txt'):
            with open(os.path.join(label_dir, label_file), 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        w, h = float(parts[3]), float(parts[4])
                        all_wh.append([w * img_size, h * img_size])
    if not all_wh:
        print("No labels found, using default anchors.")
        return None
    all_wh = np.array(all_wh)
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    kmeans.fit(all_wh)
    anchors = kmeans.cluster_centers_[np.argsort(kmeans.cluster_centers_[:, 0])]
    anchors = anchors.reshape(3, 3, 2)
    print(f"Computed anchors: {anchors}")
    return anchors

BASE_ANCHORS = np.array([
    [10,13, 16,30, 33,23],
    [30,61, 62,45, 59,119],
    [116,90, 156,198, 373,326]
], dtype=np.float32).reshape(3, NUM_BOXES, 2)
ANCHORS = torch.tensor(BASE_ANCHORS * (IMAGE_SIZE / 640.0), dtype=torch.float32)

DATASET_DIR = Path('Vehicle_Detection_Image_Dataset')
DATA_YAML_PATH = DATASET_DIR / 'data.yaml'






def save_augmented_dataset(
    img_dir,
    label_dir,
    output_img_dir,
    output_label_dir,
    num_aug_per_image=5,
    img_size=IMAGE_SIZE,
    mosaic_prob=0.7
):
    """
    ذخیره نسخه‌های افزایش‌یافته تصاویر و لیبل‌ها در پوشه جدید
    """
    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_label_dir, exist_ok=True)

    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png'))])
    print(f"Found {len(img_files)} images. Generating {num_aug_per_image} augmented versions each...")

    dataset = YOLODataset(img_dir, label_dir, nc=3, img_size=img_size, augment=True, mosaic_prob=mosaic_prob)

    for idx in range(len(dataset.img_files)):
        original_fname = dataset.img_files[idx]
        base_name = Path(original_fname).stem

        for aug_idx in range(num_aug_per_image):
            img_tensor, targets = dataset[idx]

            # تبدیل تنسور به تصویر numpy (RGB)
            img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
            img_np = (img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])) * 255
            img_np = np.clip(img_np, 0, 255).astype(np.uint8)
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            # نام فایل جدید
            aug_img_name = f"{base_name}_aug{aug_idx}.jpg"
            aug_label_name = f"{base_name}_aug{aug_idx}.txt"

            # ذخیره تصویر
            cv2.imwrite(os.path.join(output_img_dir, aug_img_name), img_bgr)

            # استخراج لیبل‌ها از targets
            labels = []
            for s_idx, target in enumerate(targets):
                g = GRIDS[s_idx]
                stride = STRIDES[s_idx]
                target = target.view(g, g, NUM_BOXES, 5 + 3)  # nc=3

                for gy in range(g):
                    for gx in range(g):
                        for a in range(NUM_BOXES):
                            obj = target[gy, gx, a, 0].item()
                            if obj > 0.5:  
                                cls_idx = target[gy, gx, a, 5:].argmax().item()
                                tx = target[gy, gx, a, 1].item()
                                ty = target[gy, gx, a, 2].item()
                                tw = target[gy, gx, a, 3].item()
                                th = target[gy, gx, a, 4].item()

                                cx = (gx + tx) / g
                                cy = (gy + ty) / g
                                w = np.exp(tw) * ANCHORS[s_idx, a, 0].item() / img_size
                                h = np.exp(th) * ANCHORS[s_idx, a, 1].item() / img_size

                                labels.append([cls_idx, cx, cy, w, h])

            with open(os.path.join(output_label_dir, aug_label_name), 'w') as f:
                for lb in labels:
                    f.write(f"{int(lb[0])} {lb[1]:.6f} {lb[2]:.6f} {lb[3]:.6f} {lb[4]:.6f}\n")

            print(f"Saved: {aug_img_name} + {aug_label_name}")

    print(f"\nAugmented dataset saved!\nImages: {output_img_dir}\nLabels: {output_label_dir}")
    
    
    
def setup_data_yaml():
    yaml_content = f"""path: {DATASET_DIR}
train: train/images
val: valid/images
nc: 3
names: ['car', 'truck', 'van']
"""
    if not DATA_YAML_PATH.exists() or DATA_YAML_PATH.read_text(encoding='utf-8').strip() != yaml_content.strip():
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        with open(DATA_YAML_PATH, 'w', encoding='utf-8') as f:
            f.write(yaml_content)
        print(f"data.yaml written to {DATA_YAML_PATH}")
    else:
        print("data.yaml already correct")

def random_hsv(img, hgain=0.015, sgain=0.7, vgain=0.4):
    r = np.random.uniform(-1, 1, 3) * np.array([hgain, sgain, vgain])
    hue = r[0]
    sat = 1 + r[1]
    val = 1 + r[2]

    img = img.astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + hue * 180) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * val, 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return img

def night_augment_basic(img):
    alpha = random.uniform(0.35, 0.75)
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=0)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= random.uniform(0.2, 0.8)
    hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if random.random() < 0.5:
        noise = np.random.normal(0, 6, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if random.random() < 0.35:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[..., 0] = clahe.apply(lab[..., 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return img

def random_flip(img, labels):
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        for lb in labels:
            lb[1] = 1 - lb[1]
    return img, labels

def random_rotation(img, labels, max_deg=15):
    angle = random.uniform(-max_deg, max_deg)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
    img = cv2.warpAffine(img, M, (w, h))
    
    cos_a = math.cos(math.radians(angle))
    sin_a = math.sin(math.radians(angle)) 
    
    for lb in labels:
        cx, cy = lb[1], lb[2]
        x = cx * w  
        y = cy * h
        dx = x - w / 2
        dy = y - h / 2
        
        new_x = w / 2 + (cos_a * dx - sin_a * dy)  
        new_y = h / 2 + (sin_a * dx + cos_a * dy) 
        
        new_cx = new_x / w
        new_cy = new_y / h
        
        lb[1], lb[2] = new_cx, new_cy
    
    return img, labels

def mixup_augment(img1, labels1, img2, labels2, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    img_mixed = (lam * img1.astype(np.float32) + (1 - lam) * img2.astype(np.float32)).astype(np.uint8)
    labels_mixed = labels1 + labels2
    return img_mixed, labels_mixed

def load_image_and_labels(img_path, label_path):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    labels = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f.read().strip().splitlines():
                if not line:
                    continue
                cls, x, y, w, h = map(float, line.split())
                labels.append([int(cls), x, y, w, h])
    return img, labels

def mosaic_augment(img_files, img_dir, label_dir):
    s = IMAGE_SIZE
    mosaic_img = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
    yc = [int(random.uniform(s // 2, s * 1.5)) for _ in range(2)]
    xc = [int(random.uniform(s // 2, s * 1.5)) for _ in range(2)]

    labels_out = []

    for i, fname in enumerate(img_files):
        img_path = os.path.join(img_dir, fname)
        label_path = os.path.join(label_dir, fname.replace('.jpg', '.txt').replace('.png', '.txt'))
        img, labels = load_image_and_labels(img_path, label_path)
        h0, w0 = img.shape[:2]
        scale = IMAGE_SIZE / max(h0, w0)
        img_resized = cv2.resize(img, (int(w0 * scale), int(h0 * scale)))
        h, w = img_resized.shape[:2]

        i_y = 0 if i < 2 else 1
        i_x = 0 if (i % 2) == 0 else 1
        if i_x == 0:
            x1 = xc[0] - w
            x2 = xc[0]
        else:
            x1 = xc[0]
            x2 = xc[0] + w
        if i_y == 0:
            y1 = yc[0] - h
            y2 = yc[0]
        else:
            y1 = yc[0]
            y2 = yc[0] + h

        x1a, y1a, x2a, y2a = max(x1, 0), max(y1, 0), min(x2, s * 2), min(y2, s * 2)
        x1b, y1b, x2b, y2b = x1a - x1, y1a - y1, x2a - x1, y2a - y1

        mosaic_img[y1a:y2a, x1a:x2a] = img_resized[y1b:y2b, x1b:x2b]

        pad_x = x1a - x1
        pad_y = y1a - y1
        for lb in labels:
            cls, x_c, y_c, bw, bh = lb
            x_pix = x_c * w
            y_pix = y_c * h
            bw_pix = bw * w
            bh_pix = bh * h
            x_pix_shift = x_pix + x1a
            y_pix_shift = y_pix + y1a
            x_norm = x_pix_shift / (s * 2)
            y_norm = y_pix_shift / (s * 2)
            w_norm = bw_pix / (s * 2)
            h_norm = bh_pix / (s * 2)
            labels_out.append([int(cls), x_norm, y_norm, w_norm, h_norm])

    x_start = (s * 2 - s) // 2
    y_start = (s * 2 - s) // 2
    mosaic_crop = mosaic_img[y_start:y_start + s, x_start:x_start + s]

    final_labels = []
    for lb in labels_out:
        cls, x, y, w, h = lb
        x = (x * (s * 2) - x_start) / s
        y = (y * (s * 2) - y_start) / s
        w = w * (s * 2) / s
        h = h * (s * 2) / s
        if 0 <= x <= 1 and 0 <= y <= 1 and x + w/2 <= 1 and y + h/2 <= 1 and x - w/2 >= 0 and y - h/2 >= 0:
            final_labels.append([cls, x, y, w, h])

    return mosaic_crop, final_labels

class YOLODataset(Dataset):
    def __init__(self, img_dir, label_dir, nc, img_size=IMAGE_SIZE, augment=True, mosaic_prob=0.7):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))])
        self.nc = nc
        self.img_size = img_size
        self.augment = augment
        self.mosaic_prob = mosaic_prob

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        if self.augment and random.random() < self.mosaic_prob:
            ids = [idx] + random.choices(range(len(self.img_files)), k=3)
            imgs = [self.img_files[i] for i in ids]
            img, labels = mosaic_augment(imgs, self.img_dir, self.label_dir)
        else:
            fname = self.img_files[idx]
            img_path = os.path.join(self.img_dir, fname)
            label_path = os.path.join(self.label_dir, fname.replace('.jpg', '.txt').replace('.png', '.txt'))
            img, labels = load_image_and_labels(img_path, label_path)
            if self.augment:
                if random.random() < 0.7:
                    img = random_hsv(img)
                if random.random() < 0.5:
                    img = night_augment_basic(img)
                img, labels = random_flip(img, labels)
                img, labels = random_rotation(img, labels)
                if random.random() < 0.2:
                    mix_idx = random.choice(range(len(self.img_files)))
                    mix_fname = self.img_files[mix_idx]
                    mix_path = os.path.join(self.img_dir, mix_fname)
                    mix_label_path = os.path.join(self.label_dir, mix_fname.replace('.jpg', '.txt').replace('.png', '.txt'))
                    img2, labels2 = load_image_and_labels(mix_path, mix_label_path)
                    img, labels = mixup_augment(img, labels, img2, labels2)

        h0, w0 = img.shape[:2]
        img_resized = cv2.resize(img, (self.img_size, self.img_size))

        targets = []
        for g in GRIDS:
            targets.append(torch.zeros((g, g, NUM_BOXES * (5 + self.nc)), dtype=torch.float32))

        for lb in labels:
            cls, x, y, bw, bh = lb
            gt_w_pixel = bw * self.img_size
            gt_h_pixel = bh * self.img_size
            gt_box = torch.tensor([0, 0, gt_w_pixel, gt_h_pixel], dtype=torch.float32)

            for s_idx, g in enumerate(GRIDS):
                for a in range(NUM_BOXES):
                    anc_w = ANCHORS[s_idx, a, 0].item()
                    anc_h = ANCHORS[s_idx, a, 1].item()
                    anchor_box = torch.tensor([0, 0, anc_w, anc_h])
                    inter_w = min(gt_w_pixel, anc_w)
                    inter_h = min(gt_h_pixel, anc_h)
                    if inter_w <= 0 or inter_h <= 0:
                        iou = 0
                    else:
                        inter = inter_w * inter_h
                        union = gt_w_pixel * gt_h_pixel + anc_w * anc_h - inter
                        iou = inter / union
                    if iou > 0.5:
                        gx = min(int(x * g), g - 1)
                        gy = min(int(y * g), g - 1)
                        offset = a * (5 + self.nc)
                        t = targets[s_idx]
                        if t[gy, gx, offset] == 0:
                            t[gy, gx, offset] = 1.0
                            t[gy, gx, offset + 1] = x * g - gx
                            t[gy, gx, offset + 2] = y * g - gy
                            t[gy, gx, offset + 3] = math.log(max(1e-8, gt_w_pixel / ANCHORS[s_idx, a, 0].item()))
                            t[gy, gx, offset + 4] = math.log(max(1e-8, gt_h_pixel / ANCHORS[s_idx, a, 1].item()))
                            t[gy, gx, offset + 5 + int(cls)] = 1.0

        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std

        return img_tensor, targets

def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch])
    num_scales = len(batch[0][1])
    targets = [torch.stack([b[1][s] for b in batch]) for s in range(num_scales)]
    return imgs, targets

class ConvBNAct(nn.Module):
    def __init__(self, in_c, out_c, k=1, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class CustomYOLO(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        res = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(res.conv1, res.bn1, res.relu, res.maxpool, res.layer1)
        self.layer2 = res.layer2
        self.layer3 = res.layer3
        self.layer4 = res.layer4

        self.reduce4 = ConvBNAct(2048, 512, k=1, s=1, p=0)
        self.reduce3 = ConvBNAct(1024, 512, k=1, s=1, p=0)
        self.reduce2 = ConvBNAct(512, 256, k=1, s=1, p=0)

        self.up_conv = nn.Upsample(scale_factor=2, mode='nearest')
        self.c2 = ConvBNAct(512 + 512, 512, k=3, s=1, p=1)
        self.c1 = ConvBNAct(512 + 256, 256, k=3, s=1, p=1)

        self.down1 = ConvBNAct(256, 512, k=3, s=2, p=1)

        out_ch_52 = NUM_BOXES * (5 + self.num_classes)
        out_ch_26 = NUM_BOXES * (5 + self.num_classes)
        out_ch_13 = NUM_BOXES * (5 + self.num_classes)

        self.head_small = nn.Conv2d(256, out_ch_52, kernel_size=1)
        self.head_medium = nn.Conv2d(512, out_ch_26, kernel_size=1)
        self.head_large = nn.Conv2d(512, out_ch_13, kernel_size=1)

    def forward(self, x):
        x = self.stem(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        p4 = self.reduce4(f4)
        p4_up = self.up_conv(p4)
        r3 = self.reduce3(f3)
        p3 = torch.cat([p4_up, r3], dim=1)
        p3 = self.c2(p3)

        p3_up = self.up_conv(p3)
        r2 = self.reduce2(f2)
        p2 = torch.cat([p3_up, r2], dim=1)
        p2 = self.c1(p2)

        p2_down = self.down1(p2)
        p3_merge = p2_down + p3

        p3_down = nn.functional.interpolate(p3_merge, scale_factor=0.5, mode='nearest')
        out_small = self.head_small(p2)
        out_med = self.head_medium(p3_merge)
        out_large = self.head_large(p4)

        out_small = out_small.permute(0, 2, 3, 1)
        out_med = out_med.permute(0, 2, 3, 1)
        out_large = out_large.permute(0, 2, 3, 1)

        return [out_small, out_med, out_large]

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='sum'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss.mean()

def bbox_iou_xywh(box1, box2, eps=1e-7, CIoU=False):
    b1_x1 = box1[..., 0] - box1[..., 2] / 2
    b1_y1 = box1[..., 1] - box1[..., 3] / 2
    b1_x2 = box1[..., 0] + box1[..., 2] / 2
    b1_y2 = box1[..., 1] + box1[..., 3] / 2

    b2_x1 = box2[..., 0] - box2[..., 2] / 2
    b2_y1 = box2[..., 1] - box2[..., 3] / 2
    b2_x2 = box2[..., 0] + box2[..., 2] / 2
    b2_y2 = box2[..., 1] + box2[..., 3] / 2

    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)

    inter_area = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union = area1 + area2 - inter_area + eps
    iou = inter_area / union

    if not CIoU:
        return iou

    center_dist = ( ( (b2_x1+b2_x2) - (b1_x1+b1_x2) )**2 + ((b2_y1+b2_y2)-(b1_y1+b1_y2))**2 ) / 4
    c_x1 = torch.min(b1_x1, b2_x1)
    c_y1 = torch.min(b1_y1, b2_y1)
    c_x2 = torch.max(b1_x2, b2_x2)
    c_y2 = torch.max(b1_y2, b2_y2)
    c2 = (c_x2 - c_x1)**2 + (c_y2 - c_y1)**2 + eps
    v = (4 / (math.pi**2)) * (torch.atan(box2[..., 2] / (box2[..., 3] + eps)) - torch.atan(box1[..., 2] / (box1[..., 3] + eps)))**2
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)
    return iou - (center_dist / c2 + v * alpha)

class YOLOLoss(nn.Module):
    def __init__(self, nc, lambda_bbox=7.5, lambda_obj=0.5, lambda_cls=0.5):
        super().__init__()
        self.nc = nc
        self.lambda_bbox = lambda_bbox
        self.lambda_obj = lambda_obj
        self.lambda_cls = lambda_cls
        self.bce_obj = nn.BCEWithLogitsLoss(reduction='sum')
        self.focal_cls = FocalLoss(reduction='sum')

    def forward(self, preds, targets):
        total_loss = 0.0
        batch_size = preds[0].shape[0]

        bbox_loss = 0.0
        obj_loss = 0.0
        cls_loss = 0.0

        for scale_idx, pred in enumerate(preds):
            g = GRIDS[scale_idx]
            stride = STRIDES[scale_idx]
            B = pred.shape[0]
            pred = pred.view(B, g, g, NUM_BOXES, 5 + self.nc)
            target = targets[scale_idx].to(pred.device)
            target = target.view(B, g, g, NUM_BOXES, 5 + self.nc)

            obj_mask = target[..., 0] > 0
            noobj_mask = ~obj_mask

            pred_obj = pred[..., 0]
            pred_xy = torch.sigmoid(pred[..., 1:3])
            pred_wh = pred[..., 3:5]
            pred_cls = pred[..., 5:]

            grid_x = torch.arange(g, device=pred.device).view(1, 1, g, 1)
            grid_y = torch.arange(g, device=pred.device).view(1, g, 1, 1)
            gx = grid_x.repeat(B, g, 1, NUM_BOXES)
            gy = grid_y.repeat(B, 1, g, NUM_BOXES)

            anchors = ANCHORS[scale_idx].view(1, 1, 1, NUM_BOXES, 2).to(pred.device)

            pred_cx = (pred_xy[..., 0] + gx) / g
            pred_cy = (pred_xy[..., 1] + gy) / g
            pred_w = (anchors[..., 0] * torch.exp(torch.clamp(pred_wh[..., 0], max=10))) / IMAGE_SIZE
            pred_h = (anchors[..., 1] * torch.exp(torch.clamp(pred_wh[..., 1], max=10))) / IMAGE_SIZE

            pred_boxes = torch.stack([pred_cx, pred_cy, pred_w, pred_h], dim=-1)

            tgt_xy = target[..., 1:3]
            tgt_wh = target[..., 3:5]
            tgt_boxes = torch.stack([ (tgt_xy[...,0] + gx) / g, (tgt_xy[...,1] + gy) / g,
                                      (anchors[...,0] * torch.exp(target[...,3])) / IMAGE_SIZE,
                                      (anchors[...,1] * torch.exp(target[...,4])) / IMAGE_SIZE ], dim=-1)

            pos_idx = obj_mask
            if pos_idx.sum() > 0:
                pred_pos = pred_boxes[pos_idx]
                tgt_pos = tgt_boxes[pos_idx]
                ciou = bbox_iou_xywh(pred_pos, tgt_pos, CIoU=True)
                bbox_loss += (1.0 - ciou).sum()

                cls_loss += self.focal_cls(pred_cls[pos_idx], target[...,5:][pos_idx])

            obj_loss += self.bce_obj(pred_obj[obj_mask], target[...,0][obj_mask].float()) + 0.5 * self.bce_obj(pred_obj[noobj_mask], target[...,0][noobj_mask].float())

        total_loss = self.lambda_bbox * bbox_loss + self.lambda_obj * obj_loss + self.lambda_cls * cls_loss
        total_loss = total_loss / max(1, batch_size)
        return total_loss

def train_model(epochs=100, batch_size=4, lr=1e-3, device=DEVICE):
    setup_data_yaml()
    with open(DATA_YAML_PATH, 'r', encoding='utf-8') as f:
        data_cfg = yaml.safe_load(f)

    train_img_dir = Path(data_cfg['path']) / data_cfg['train']
    train_lbl_dir = Path(data_cfg['path']) / 'train/labels'
    val_img_dir = Path(data_cfg['path']) / data_cfg.get('val', 'valid/images')
    val_lbl_dir = Path(data_cfg['path']) / 'valid/labels'
    nc = int(data_cfg['nc'])

    opt_anchors = compute_optimal_anchors(str(train_lbl_dir))
    if opt_anchors is not None:
        global ANCHORS
        ANCHORS = torch.tensor(opt_anchors * (IMAGE_SIZE / 640.0), dtype=torch.float32)

    os.makedirs('runs/custom_yolo_advanced/weights', exist_ok=True)

    train_ds = YOLODataset(str(train_img_dir), str(train_lbl_dir), nc, augment=True, img_size=IMAGE_SIZE, mosaic_prob=0.7)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True)

    model = CustomYOLO(num_classes=nc).to(device)
    criterion = YOLOLoss(nc).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader))
    scaler = GradScaler()

    best_loss = 1e9
    patience = 20
    counter = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for i, (imgs, targets) in enumerate(train_loader):
            imgs = imgs.to(device)
            targets = [t.to(device) for t in targets]
            optimizer.zero_grad()
            with autocast():
                preds = model(imgs)
                loss = criterion(preds, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), 'runs/custom_yolo_advanced/weights/best.pt')
            print('Saved best model')
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print('Early stopping')
                break

    print('Training finished')
    return model

def box_iou_xyxy(box1, box2):
    if box1.dim() == 1:
        box1 = box1.unsqueeze(0)
    if box2.dim() == 1:
        box2 = box2.unsqueeze(0)

    inter_x1 = torch.max(box1[:, None, 0], box2[:, 0])
    inter_y1 = torch.max(box1[:, None, 1], box2[:, 1])
    inter_x2 = torch.min(box1[:, None, 2], box2[:, 2])
    inter_y2 = torch.min(box1[:, None, 3], box2[:, 3])

    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)

    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])

    union = area1[:, None] + area2 - inter_area
    iou = inter_area / (union + 1e-7)
    return iou

def soft_nms(boxes, scores, iou_threshold=IOU_THRES_NMS, sigma=0.5):
    if len(boxes) == 0:
        return torch.tensor([])
    boxes = torch.tensor(boxes, dtype=torch.float32)
    scores = torch.tensor(scores, dtype=torch.float32)
    keep = []
    while len(scores) > 0:
        idx = scores.argmax()
        keep.append(idx)
        if len(scores) == 1:
            break
        ious = box_iou_xyxy(boxes[idx].unsqueeze(0), boxes).squeeze(0)
        scores[ious > iou_threshold] *= torch.exp(-(ious[ious > iou_threshold] ** 2) / sigma)
        scores[scores < 0.001] = 0
        nonzero_idx = scores.nonzero(as_tuple=False).squeeze(1)
        if len(nonzero_idx) == 0:
            break
        boxes = boxes[nonzero_idx]
        scores = scores[nonzero_idx]
    return torch.tensor(keep)


def pre_nms_filter(boxes, scores, indices, iou_pre_thres=0.8):
    if len(boxes) < 2:
        return boxes, scores, indices
    boxes_t = torch.tensor(boxes, dtype=torch.float32)
    scores_t = torch.tensor(scores, dtype=torch.float32)  
    keep_set = set() 
    keep_list = []   
    for i in range(len(boxes)):
        if i in keep_set:
            continue
        ious = box_iou_xyxy(boxes_t[i].unsqueeze(0), boxes_t).squeeze(0)
        high_overlap = (ious > iou_pre_thres).nonzero(as_tuple=False).squeeze(1)
        if len(high_overlap) > 0:
            max_score_idx = high_overlap[scores_t[high_overlap].argmax()]
            if max_score_idx != i:
                continue
        keep_set.add(i)
        keep_list.append(i)
    filtered_boxes = [boxes[i] for i in keep_list]
    filtered_scores = [scores[i] for i in keep_list]
    filtered_indices = keep_list
    print(f"Pre-NMS: {len(boxes)} -> {len(filtered_boxes)} boxes after filter")
    return filtered_boxes, filtered_scores, filtered_indices

def enhance_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return enhanced

def decode_preds(preds, conf_thres=CONF_THRES_DEFAULT):
    boxes_all = []
    scores_all = []
    classes_all = []
    for scale_idx, pred in enumerate(preds):
        g = pred.shape[1]
        B = pred.shape[0]
        pred = pred.view(B, g, g, NUM_BOXES, -1)
        anchors = ANCHORS[scale_idx].cpu().numpy()
        for b in range(B):
            for i in range(g):
                for j in range(g):
                    for a in range(NUM_BOXES):
                        p = pred[b, i, j, a].cpu().detach().numpy()
                        obj = 1 / (1 + math.exp(-p[0]))
                        if obj < conf_thres:
                            continue
                        x_rel = 1 / (1 + math.exp(-p[1]))
                        y_rel = 1 / (1 + math.exp(-p[2]))
                        tw = p[3]
                        th = p[4]
                        cls_logits = p[5:]
                        cls_probs = 1 / (1 + np.exp(-cls_logits))
                        cls_ind = int(np.argmax(cls_probs))
                        cls_conf = float(cls_probs[cls_ind])
                        score = obj * cls_conf
                        if score < conf_thres:
                            continue
                        cx = (j + x_rel) / g * IMAGE_SIZE
                        cy = (i + y_rel) / g * IMAGE_SIZE
                        w = anchors[a, 0] * math.exp(min(tw, 10))
                        h = anchors[a, 1] * math.exp(min(th, 10))
                        x1 = max(0, int(cx - w / 2))
                        y1 = max(0, int(cy - h / 2))
                        x2 = min(IMAGE_SIZE, int(cx + w / 2))
                        y2 = min(IMAGE_SIZE, int(cy + h / 2))
                        boxes_all.append([x1, y1, x2, y2])
                        scores_all.append(score)
                        classes_all.append(cls_ind)
    print(f"Total candidate boxes before filters: {len(boxes_all)}")
    if len(boxes_all) == 0:
        return [], [], []
    indices = list(range(len(boxes_all)))
    boxes_filtered, scores_filtered, indices_filtered = pre_nms_filter(boxes_all, scores_all, indices, iou_pre_thres=0.8)
    classes_filtered = [classes_all[i] for i in indices_filtered]
    boxes = torch.tensor(boxes_filtered, dtype=torch.float32)
    scores = torch.tensor(scores_filtered)
    keep = soft_nms(boxes, scores, iou_threshold=IOU_THRES_NMS)
    print(f"After NMS: {len(keep)} final detections")
    boxes = boxes[keep].numpy().astype(int).tolist()
    scores = scores[keep].numpy().tolist()
    classes = [classes_filtered[int(k)] for k in keep]
    return boxes, scores, classes

def detect_night(image_path, model_path='runs/custom_yolo_advanced/weights/best.pt', conf_threshold=CONF_THRES_DEFAULT):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Train first or provide correct path.")

    with open(DATA_YAML_PATH, 'r', encoding='utf-8') as f:
        data_cfg = yaml.safe_load(f)
    nc = int(data_cfg['nc'])
    model = CustomYOLO(num_classes=nc).to(DEVICE)
    state = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    original = cv2.imread(image_path)
    if original is None:
        raise FileNotFoundError(image_path)

    enhanced = enhance_clahe(original)
    img_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (IMAGE_SIZE, IMAGE_SIZE))
    tensor_img = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    tensor_img = (tensor_img - mean) / std
    tensor_img = tensor_img.to(DEVICE)

    with torch.no_grad():
        preds = model(tensor_img)
    preds_cpu = [p.detach().cpu() for p in preds]
    boxes, scores, classes = decode_preds(preds_cpu, conf_thres=conf_threshold)

    annotated = original.copy()
    names = data_cfg.get('names', ['class0', 'class1', 'class2'])
    detections = []
    h_orig, w_orig = original.shape[:2]
    for (x1, y1, x2, y2), sc, cl in zip(boxes, scores, classes):
        x1s = int(x1 / IMAGE_SIZE * w_orig)
        y1s = int(y1 / IMAGE_SIZE * h_orig)
        x2s = int(x2 / IMAGE_SIZE * w_orig)
        y2s = int(y2 / IMAGE_SIZE * h_orig)
        cv2.rectangle(annotated, (x1s, y1s), (x2s, y2s), (0, 255, 0), 2)
        label = f"{names[cl]} {sc:.2f}"
        cv2.putText(annotated, label, (x1s, max(10, y1s - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        detections.append({'class': names[cl], 'confidence': float(sc), 'bbox': [x1s, y1s, x2s, y2s]})

    out_path = image_path.replace('.jpg', '_detected_advanced_final.jpg').replace('.png', '_detected_advanced_final.png')
    cv2.imwrite(out_path, annotated)
    print(f"Output saved to {out_path}")
    return detections



if __name__ == '__main__':
    setup_data_yaml()
    
    train_img_dir = DATASET_DIR / 'train/images'
    train_lbl_dir = DATASET_DIR / 'train/labels'

    aug_img_dir = DATASET_DIR / 'train_aug/images'
    aug_lbl_dir = DATASET_DIR / 'train_aug/labels'

    save_augmented_dataset(
        img_dir=str(train_img_dir),
        label_dir=str(train_lbl_dir),
        output_img_dir=str(aug_img_dir),
        output_label_dir=str(aug_lbl_dir),
        num_aug_per_image=5,       
        mosaic_prob=0.7
    )    

    print('Start advanced training (may take longer, but better for multiple detections).')
    model = train_model(epochs=100, batch_size=4, lr=0.001, device=DEVICE)

    test_image = 'd.png'
    print('Detecting on', test_image, 'with low conf_thres for more detections, but NMS to reduce duplicates.')
    dets = detect_night(test_image, conf_threshold=0.15)
    print('Detections:', dets)
