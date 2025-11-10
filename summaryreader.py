"""
summaryreader.py
-----------------------------------------------------------
📘 檔案用途說明：
此程式用於「讀取並可視化語意分割模型的訓練紀錄」，
主要流程如下：

1️⃣ **讀取 TensorBoard Event 檔 (.tfevents)**
   - 透過 `tensorboard.backend.event_processing.EventAccumulator`
     解析所有 scalar 指標（如 loss、mIoU、mPA、FWIoU 等）
   - 具備舊標籤對映表（如 'mIoU/val' → 'Metrics/mIoU'）
     以確保新舊版本的相容性。

2️⃣ **轉換為 Pandas DataFrame**
   - 將所有指標整理成統一格式後輸出成 `parsed_scalars.csv`
   - 每筆資料包含：tag、step、value、wall_time。

3️⃣ **可視化輸出**
   - 自動生成各類指標折線圖（png）：
       ▪️ Train/Val Loss
       ▪️ Validation mIoU
       ▪️ mPA、FWIoU、Dice、BoundaryIoU、BoundaryF1
   - 方便於訓練後分析模型收斂與指標變化。

📁 輸出內容：
   - `parsed_scalars.csv`：所有 scalar 數據彙整表
   - `loss_curve.png`：訓練與驗證 Loss 變化圖
   - `miou_curve.png`、`mpa_curve.png` 等：各指標可視化曲線圖

🧩 適用場景：
   - 模型訓練完成後快速查看各指標趨勢
   - 比較不同 backbone（ResNet、MobileNetV2、Xception）訓練表現
   - 整理報告或論文圖表使用

-----------------------------------------------------------
"""
from tensorboard.backend.event_processing import event_accumulator
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

#--------------檔案解析---------------------
# 1. 指定你的 event file 路徑
event_path = "checkpoints/20251110_130837_mobilenet_v2/events_20251110_130837_mobilenet_v2.tfevents"

# 舊→新標籤對映，確保歷史資料可視化相容
LEGACY_TO_NEW = {
    "mIoU/val": "Metrics/mIoU",
    "mIoU":     "Metrics/mIoU",
    "val/mIoU": "Metrics/mIoU",
}

# 要繪圖的指標（與 train.py writer.add_scalar 名稱一致）
METRIC_TAGS = [
    "Metrics/mIoU",
    "Metrics/mPA",
    "Metrics/FWIoU",
    "Metrics/Dice",
    "Metrics/BoundaryIoU",
    "Metrics/BoundaryF1",
]

# 2. 建立並載入
ea = event_accumulator.EventAccumulator(
    event_path,
    size_guidance={event_accumulator.SCALARS: 0}
)
ea.Reload()

# 3. 取得 tags
scalar_tags = ea.Tags().get('scalars', [])
print("Tags:", scalar_tags)

# 4. 把所有 scalars 整理成 DataFrame
records = []
for tag in scalar_tags:
    # 正規化為新標籤（若非舊標籤則維持原狀）
    new_tag = LEGACY_TO_NEW.get(tag, tag)
    for e in ea.Scalars(tag):
        records.append({
            "tag": new_tag,
            "step": e.step,
            "value": e.value,
            "wall_time": e.wall_time
        })
df = pd.DataFrame(records)

# 5. 檢視或存檔
print(df.head())

log_dir = Path(event_path).parent
csv_path = log_dir / "parsed_scalars.csv"
df.to_csv(csv_path, index=False)
print(f"Saved CSV to {csv_path}")

# 重新讀回
df = pd.read_csv(csv_path)


#--------------繪圖---------------------
event_dir  = Path(event_path).parent
csv_path   = event_dir / "parsed_scalars.csv"
df = pd.read_csv(csv_path)

#--- Train/Val Loss ---
train_df = df[df['tag'] == 'Loss/train']
val_df   = df[df['tag'] == 'Loss/val']

plt.figure()
if not train_df.empty:
    plt.plot(train_df['step'], train_df['value'], label='Train Loss')
if not val_df.empty:
    plt.plot(val_df['step'],   val_df['value'],   label='Val Loss')
plt.xlabel('Step')
plt.ylabel('Loss')
plt.title('Train vs Val Loss')
plt.legend()

loss_png = event_dir / "loss_curve.png"
plt.savefig(loss_png, bbox_inches="tight")
plt.close()
print(f"Saved loss curve to {loss_png}")

#--- mIoU 圖（相容舊標籤 mIoU/val 與新標籤 Metrics/mIoU） ---
miou_df = df[df['tag'] == 'Metrics/mIoU']
if miou_df.empty:
    # 若你還在寫舊標籤，就抓舊的（理論上前面已轉換，這裡是雙保險）
    miou_df = df[df['tag'] == 'mIoU/val']

if not miou_df.empty:
    plt.figure()
    plt.plot(miou_df['step'], miou_df['value'], label='Val mIoU')
    plt.xlabel('Step')
    plt.ylabel('mIoU')
    plt.title('Validation mIoU')
    plt.legend()
    miou_png = event_dir / "miou_curve.png"
    plt.savefig(miou_png, bbox_inches="tight")
    plt.close()
    print(f"Saved mIoU curve to {miou_png}")
else:
    print("[Info] No mIoU tag found (Metrics/mIoU or mIoU/val).")

#--- 其餘新指標（最小增量：用同樣結構逐一畫） ---
def plot_metric_tag(tag_name: str, y_label: str = None, title: str = None, outfile: str = None):
    sub = df[df['tag'] == tag_name]
    if sub.empty:
        return False
    plt.figure()
    plt.plot(sub['step'], sub['value'], label=tag_name.split('/')[-1])
    plt.xlabel('Step')
    plt.ylabel(y_label or tag_name.split('/')[-1])
    plt.title(title or tag_name)
    plt.legend()
    png = event_dir / (outfile or (tag_name.replace('/', '_') + ".png"))
    plt.savefig(png, bbox_inches="tight")
    plt.close()
    print(f"Saved {tag_name} curve to {png}")
    return True

# mPA
plot_metric_tag("Metrics/mPA", y_label="mPA", title="Validation mPA", outfile="mpa_curve.png")
# FWIoU
plot_metric_tag("Metrics/FWIoU", y_label="FWIoU", title="Validation FWIoU", outfile="fwiou_curve.png")
# Dice
plot_metric_tag("Metrics/Dice", y_label="Dice", title="Validation Dice", outfile="dice_curve.png")
# Boundary IoU
plot_metric_tag("Metrics/BoundaryIoU", y_label="BoundaryIoU", title="Validation Boundary IoU", outfile="boundary_iou_curve.png")
# Boundary F1
plot_metric_tag("Metrics/BoundaryF1", y_label="BoundaryF1", title="Validation Boundary F1", outfile="boundary_f1_curve.png")
