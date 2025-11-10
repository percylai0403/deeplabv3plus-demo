from pathlib import Path
from PIL import Image, ImageFilter
import random
import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as F
from torchvision.transforms import InterpolationMode

# ---------- 1. 基本設定 ----------
IMG_SIZE = (512, 512)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

tf_img_val = T.Compose([
    T.Resize(IMG_SIZE, interpolation=InterpolationMode.BILINEAR),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
])

tf_mask_val = T.Compose([
    T.Resize(IMG_SIZE, interpolation=InterpolationMode.NEAREST),
    T.PILToTensor()   # [1,H,W] uint8
])

# ---------- 2. 成對增強工具 ----------
def _rand_affine_params(deg=10, translate=0.1, scale=(0.5, 2.0), shear=5):
    angle = random.uniform(-deg, deg)
    max_dx, max_dy = translate, translate
    tx = random.uniform(-max_dx, max_dx)
    ty = random.uniform(-max_dy, max_dy)
    sc = random.uniform(scale[0], scale[1])
    shear_x = random.uniform(-shear, shear)
    shear_y = random.uniform(-shear, shear)
    return angle, (tx, ty), sc, (shear_x, shear_y)

def _augment_pair(img: Image.Image, mask: Image.Image, out_size=(512, 512), ignore_index=255):
    # 1) 先 resize 到較大的邊，再做隨機裁切到固定 out_size（常見 DeepLab 流程）
    # 隨機尺度 (0.5~2.0)，保持長寬比
    s = random.uniform(0.5, 2.0)
    new_h = int(round(out_size[0] * s))
    new_w = int(round(out_size[1] * s))
    img  = F.resize(img,  (new_h, new_w), interpolation=InterpolationMode.BILINEAR)
    mask = F.resize(mask, (new_h, new_w), interpolation=InterpolationMode.NEAREST)

    # 若比 out_size 小則 pad（mask 用 ignore_index）
    pad_h = max(0, out_size[0] - new_h)
    pad_w = max(0, out_size[1] - new_w)
    if pad_h > 0 or pad_w > 0:
        img  = F.pad(img,  [0, 0, pad_w, pad_h], fill=0)
        mask = F.pad(mask, [0, 0, pad_w, pad_h], fill=ignore_index)

    # 2) 隨機裁切到 out_size
    i, j, h, w = T.RandomCrop.get_params(img, output_size=out_size)
    img  = F.crop(img,  i, j, h, w)
    mask = F.crop(mask, i, j, h, w)

    # 3) 水平翻轉 / 垂直翻轉
    if random.random() < 0.5:
        img  = F.hflip(img); mask = F.hflip(mask)
    if random.random() < 0.1:
        img  = F.vflip(img); mask = F.vflip(mask)

    # 4) 輕量仿射（旋轉/平移/縮放/切變）— 需同步
    if random.random() < 0.5:
        angle, (tx, ty), sc, (sx, sy) = _rand_affine_params()
        # 平移量是相對比例，轉為像素
        H, W = out_size
        translate_px = (int(tx * W), int(ty * H))
        img  = F.affine(img, angle=angle, translate=translate_px, scale=sc, shear=(sx, sy),
                        interpolation=InterpolationMode.BILINEAR, fill=0)
        mask = F.affine(mask, angle=angle, translate=translate_px, scale=sc, shear=(sx, sy),
                        interpolation=InterpolationMode.NEAREST, fill=ignore_index)

    # 5) 顏色增強（只作用在影像）
    if random.random() < 0.8:
        img = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)(img)
    if random.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.0, 1.0)))

    return img, mask

def _to_tensor_pair(img, mask):
    img  = F.to_tensor(img)
    img  = F.normalize(img, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    mask = torch.as_tensor(np.array(mask), dtype=torch.long)  # [H,W]
    return img, mask

# ---------- 3. Dataset ----------
class SegDataset(Dataset):
    """
    list_txt: 每行一個檔名前綴（不含副檔名）
    root    : 需含 images/ 與 masks/
    augment : True=訓練；False=驗證/測試
    """
    def __init__(self, list_txt: str, root: str,
                 augment: bool = False, out_size=IMG_SIZE,
                 num_classes: int | None = None, ignore_index: int = 255):
        self.names = [s for s in Path(list_txt).read_text().splitlines() if s.strip()]
        self.img_dir  = Path(root) / "images"
        self.mask_dir = Path(root) / "masks"
        self.augment  = augment
        self.out_size = out_size
        self.num_classes  = num_classes
        self.ignore_index = ignore_index

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        stem = self.names[idx]

        # 自動偵測副檔名
        img_path, mask_path = None, None
        for ext in [".jpg", ".png", ".jpeg"]:
            p = self.img_dir / f"{stem}{ext}"
            if p.exists(): img_path = p; break
        for ext in [".png", ".jpg"]:
            p = self.mask_dir / f"{stem}{ext}"
            if p.exists(): mask_path = p; break
        if img_path is None or mask_path is None:
            raise FileNotFoundError(f"找不到影像或標註: {stem}")

        # 讀檔
        img  = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # 以灰階 index 讀取更保險

        # 增強 / 驗證流程
        if self.augment:
            img, mask = _augment_pair(img, mask, out_size=self.out_size, ignore_index=self.ignore_index)
            img, mask = _to_tensor_pair(img, mask)
        else:
            img  = tf_img_val(img)
            m    = tf_mask_val(mask)
            mask = m.long().squeeze(0)

        # 安全檢查：若提供了 num_classes，超出範圍的值改成 ignore_index
        if self.num_classes is not None:
            invalid = (mask >= self.num_classes) & (mask != self.ignore_index)
            if invalid.any():
                mask[invalid] = self.ignore_index

        return img, mask

# ---------- 4. 建立 DataLoader ----------
def build_dataloader(list_txt: str, root: str,
                     batch_size: int = 8, shuffle: bool = False,
                     num_workers: int = 4, pin_memory: bool = True,
                     drop_last: bool = False, augment: bool = False,
                     out_size=IMG_SIZE, num_classes: int | None = None,
                     ignore_index: int = 255):
    ds = SegDataset(list_txt, root, augment=augment, out_size=out_size,
                    num_classes=num_classes, ignore_index=ignore_index)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                    num_workers=num_workers, pin_memory=pin_memory,
                    drop_last=drop_last)
    return dl

# ---------- 5. 自我測試 ----------
if __name__ == "__main__":
    dl = build_dataloader("dataset/train.txt", "dataset",
                          batch_size=2, shuffle=True, augment=True,
                          num_classes=10, ignore_index=255)
    imgs, masks = next(iter(dl))
    print("影像 tensor 形狀 :", imgs.shape, "dtype:", imgs.dtype)
    print("mask tensor 形狀:", masks.shape, "dtype:", masks.dtype,
          "唯一值:", masks.unique())
