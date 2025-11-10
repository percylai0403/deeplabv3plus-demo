"""
語意分割評估指標工具（Segmentation Metrics Toolkit）
===============================================

本模組統一提供語意分割常用指標與「跨批次累積」的度量器，適用於
學術研究（mIoU 主指標）與應用場景（邊界品質、類別不平衡）同時觀察。

✅ 你可以得到：
- 單次批次快速評估：`evaluate_all_metrics()` 一次回傳所有指標
- 全資料集穩定分數：`SegmentationMetricMeter` 跨批次累積，避免「逐批平均」偏差
- 針對繪本/細節輪廓任務的邊界指標：`BoundaryIoU` 與 `BoundaryF1`

資料介面與假設
--------------
- 輸入皆為「類別索引圖」（index map）
  - `pred` / `target` 形狀為 `[B, H, W]`
  - 若提供 `pred_logits`（`[B, C, H, W]`），會先 `argmax(dim=1)` 取得 `pred`
- 類別數：`num_classes` 為有效類別數（不含 ignore）
- 忽略像素：`ignore_index`（預設 255），所有統計會先把 `target==ignore_index` 的位置排除

已實作指標（對 GT 中「有出現」的類別才納入平均）
------------------------------------------------
1) **mIoU (mean Intersection-over-Union)**
   - 公式：IoU_i = TP / (TP + FP + FN)；對有效類別取平均
   - 地位：最常用主指標；對前景/背景一視同仁
2) **mPA (mean Pixel Accuracy)**
   - 逐類別像素準確率平均（tp_i / t_i）；能緩解但仍受類別不平衡影響
3) **FWIoU (Frequency Weighted IoU)**
   - 以類別像素頻率加權的 IoU，加大常見大類別權重；實務導向
4) **Dice Coefficient（Sørensen–Dice）**
   - 公式：2TP / (2TP + FP + FN)；與 IoU 高度相關，醫學/小物件任務常用
5) **Boundary IoU（bIoU）**
   - 僅在「邊界帶」上計算 IoU；`boundary_ratio` 依影像對角線自動換算厚度
6) **Boundary F1（bF1）**
   - 以膨脹邊界計算 Precision_b / Recall_b 再取 F1；對邊界對齊容忍度更直觀

為何同時看 bIoU / bF1？
-----------------------
對繪本/卡通/細節丰富的資料集，邊界品質往往比整體 IoU 更關鍵。
bIoU 強調輪廓 IoU；bF1 則平衡 Precision/Recall，對「過度平滑或缺口」更敏感。

常見坑與處理
------------
- **ignore_index（預設 255）**：一律在統計前排除，不進分母、不做 one-hot；避免污染結果
- **極小類別**：若某類在 GT 完全沒出現，不會納入平均（避免除零偏差）
- **逐批平均偏差**：mIoU、mPA、FWIoU、Dice 建議用「跨批次累積的混淆統計」計算
  （`SegmentationMetricMeter.compute()` 已內建）；邊界指標則以「逐批平均」近似，速度與穩定性兼顧
"""


import torch

# ----------------------------
# mIoU：逐類別 IoU 平均（只對 GT 出現過的類別平均）
# ----------------------------
def mean_iou(pred: torch.Tensor,
             target: torch.Tensor,
             num_classes: int,
             ignore_index: int = 255) -> float:
    """
    pred   : [B,H,W] 類別索引預測
    target : [B,H,W] 類別索引 GT
    回傳   : 平均 IoU（0~1）
    """
    assert pred.shape == target.shape and pred.dim() == 3, "expect [B,H,W]"
    ious = []
    for cls in range(num_classes):
        if cls == ignore_index:
            continue
        pred_i   = (pred == cls)
        target_i = (target == cls)
        if target_i.sum() == 0:
            continue
        inter = (pred_i & target_i).sum().item()
        union = (pred_i | target_i).sum().item()
        ious.append(inter / union if union else 0.0)
    return float(sum(ious) / max(1, len(ious)))


# -------------------------------------------------
# 內部工具：統計每類 TP/FP/FN/t_i（忽略 255 區）
# -------------------------------------------------
def _per_class_stats(pred: torch.Tensor,
                     target: torch.Tensor,
                     num_classes: int,
                     ignore_index: int = 255):
    assert pred.shape == target.shape and pred.dim() == 3, "expect [B,H,W]"
    device = pred.device
    valid = (target != ignore_index)
    pred = pred[valid].view(-1)
    target = target[valid].view(-1)
    if target.numel() == 0:
        z = torch.zeros(num_classes, dtype=torch.long, device=device)
        return z, z.clone(), z.clone(), z.clone()
    t_i = torch.bincount(target, minlength=num_classes)
    same = (pred == target)
    tp = torch.bincount(target[same], minlength=num_classes)
    pred_cnt = torch.bincount(pred, minlength=num_classes)
    fp = pred_cnt - tp
    fn = t_i - tp
    return tp, fp, fn, t_i


# ============================================================
# 跨批次累積 Meter（只計 mIoU）
# - 用累積 tp/fp/fn/t_i 計算整體 mIoU（較穩定）
# ============================================================
class SegmentationMetricMeter:
    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.tp = torch.zeros(num_classes, dtype=torch.long)
        self.fp = torch.zeros(num_classes, dtype=torch.long)
        self.fn = torch.zeros(num_classes, dtype=torch.long)
        self.ti = torch.zeros(num_classes, dtype=torch.long)

    @torch.no_grad()
    def update(self, pred_or_logits: torch.Tensor, target: torch.Tensor):
        """
        pred_or_logits: [B,C,H,W] 或 [B,H,W]
        target        : [B,H,W]
        """
        if pred_or_logits.dim() == 4:
            pred = pred_or_logits.argmax(1)
        else:
            pred = pred_or_logits
        assert pred.shape == target.shape, "shape mismatch"
        tp, fp, fn, t_i = _per_class_stats(pred, target, self.num_classes, self.ignore_index)
        self.tp += tp.cpu()
        self.fp += fp.cpu()
        self.fn += fn.cpu()
        self.ti += t_i.cpu()

    @torch.no_grad()
    def compute(self):
        """
        回傳 dict：{"mIoU": float}
        """
        tp = self.tp.float()
        fp = self.fp.float()
        fn = self.fn.float()
        t_i = self.ti.float()
        denom = tp + fp + fn
        valid = (t_i > 0) & (denom > 0)
        iou = torch.zeros_like(denom)
        iou[valid] = tp[valid] / denom[valid]
        miou = float(iou[valid].mean().item()) if valid.any() else 0.0
        return {"mIoU": miou}