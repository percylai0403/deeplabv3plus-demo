import os
import random
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="dataset", help="資料集根目錄")
    parser.add_argument("--images", type=str, default="images", help="圖片資料夾名稱")
    parser.add_argument("--masks", type=str, default="masks", help="遮罩資料夾名稱")
    parser.add_argument("--train_ratio", type=float, default=0.66, help="訓練集比例")
    parser.add_argument("--val_ratio", type=float, default=0.17, help="驗證集比例 (剩下的自動分配給 test)")
    parser.add_argument("--seed", type=int, default=42, help="隨機種子")
    args = parser.parse_args()

    img_dir = Path(args.dataset) / args.images
    mask_dir = Path(args.dataset) / args.masks

    # 支援的副檔名
    exts = [".png", ".jpg", ".jpeg"]

    # 只保留有對應 mask 的圖片
    files = []
    for f in img_dir.iterdir():
        if f.suffix.lower() in exts:
            if (mask_dir / f.name).exists():
                files.append(f.stem)  # 去掉副檔名

    files = sorted(files)
    random.seed(args.seed)
    random.shuffle(files)

    n_total = len(files)
    n_train = int(n_total * args.train_ratio)
    n_val = int(n_total * args.val_ratio)
    n_test = n_total - n_train - n_val

    train_files = files[:n_train]
    val_files = files[n_train:n_train+n_val]
    test_files = files[n_train+n_val:]

    # 輸出 txt
    out_dir = Path(args.dataset)
    def save_list(lst, name):
        with open(out_dir / name, "w") as f:
            f.write("\n".join(lst))
        print(f"寫出 {name}: {len(lst)} 張")

    save_list(train_files, "train.txt")
    save_list(val_files, "val.txt")
    save_list(test_files, "test.txt")

    print("資料分割完成 ✅")

if __name__ == "__main__":
    main()
