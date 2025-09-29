import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import os, time, math, cv2, random, re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from PIL import Image
from sklearn.model_selection import KFold
from torchmetrics.classification import Dice, JaccardIndex, MulticlassAccuracy

import timm
from timm.models.layers import DropPath

# ===== Hugging Face SegFormer 编码器（MiT-B0 预训练） =====
try:
    from transformers import SegformerModel
    _HAS_HF = True
except Exception as _e:
    _HAS_HF = False
    _HF_IMPORT_ERROR = _e

from model import load_model_and_transform, get_default_transform

# ------------------- FLOPs 依赖 -------------------
try:
    from thop import profile, clever_format
except ImportError:
    print("Warning: thop not installed. Run: pip install thop")
    profile = None

# =========================================================
# 全局配置
NUM_CLASSES = 5
CLASS_NAMES = ['Background', 'Green', 'Building', 'Road', 'Water']  # 用于按类 IoU 打印
BATCH_SIZE = 16
NUM_WORKERS = 8
KFOLD_SPLIT = 5
PATIENCE = 20
MAX_STEP = 100_000
IMG_SIZE = 224

# === 统一的可视化与日志输出位置 ===
BASE_OUT_DIR = r"C:\Users\ARRF\Desktop\XUZIQIANG\811updateViT\output"
LOG_FILE = r"C:\Users\ARRF\Desktop\XUZIQIANG\811updateViT\trainoutput.txt"
os.makedirs(BASE_OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
# =========================================================


# ======================= 损失 ========================
class FocalLoss(nn.Module):
    """多分类 Focal Loss"""
    def __init__(self, gamma=2.0, alpha=None, reduction='mean', eps=1e-7):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # None 或 Tensor[num_classes]
        self.reduction = reduction
        self.eps = eps

    def forward(self, logits, target):
        # logits: [B,C,H,W], target: [B,H,W]
        B, C, H, W = logits.shape
        log_prob = F.log_softmax(logits, dim=1)
        prob = log_prob.exp()
        target_flat = target.view(B, 1, H, W)
        log_pt = log_prob.gather(1, target_flat).squeeze(1)  # [B,H,W]
        pt = prob.gather(1, target_flat).squeeze(1).clamp(min=self.eps, max=1 - self.eps)
        focal_weight = (1 - pt) ** self.gamma
        if self.alpha is not None:
            if isinstance(self.alpha, (list, tuple, np.ndarray)):
                alpha = torch.tensor(self.alpha, device=logits.device, dtype=logits.dtype)
            else:
                alpha = self.alpha
            at = alpha.gather(0, target.view(-1)).view(B, H, W)
            focal_weight = focal_weight * at
        loss = -focal_weight * log_pt
        if self.reduction == 'mean': return loss.mean()
        if self.reduction == 'sum':  return loss.sum()
        return loss


class TverskyLoss(nn.Module):
    """多分类 Tversky Loss"""
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits, target):
        # logits: [B,C,H,W], target: [B,H,W]
        B, C, H, W = logits.shape
        probs = F.softmax(logits, dim=1)
        target_oh = F.one_hot(target, num_classes=C).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        TP = (probs * target_oh).sum(dims)
        FP = (probs * (1 - target_oh)).sum(dims)
        FN = ((1 - probs) * target_oh).sum(dims)
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        return 1.0 - tversky.mean()


class DiceLoss(torch.nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, p, t):
        C = p.shape[1]
        p = torch.softmax(p, 1)
        p_f = p.view(p.size(0), C, -1)
        t_f = t.view(t.size(0), -1)
        t_oh = torch.nn.functional.one_hot(t_f, C).permute(0, 2, 1).float()
        inter = (p_f * t_oh).sum(2)
        dice = (2 * inter + self.smooth) / (p_f.sum(2) + t_oh.sum(2) + self.smooth)
        return 1 - dice.mean()


# ======================= 数据集 ==========================
class MyDataset(torch.utils.data.Dataset):
    def __init__(self, transform):
        import pandas as pd
        df = pd.read_csv("C:/Users/ARRF/Desktop/XUZIQIANG/updateVIT/path_list.csv")
        self.imgs = df['image'].tolist()
        self.lbls = df['label'].tolist()
        self.tf = transform
        # 图像与标签同步增广：旋转显式指定插值；标签用最近邻，fill=0 避免插值污染
        self.img_aug = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(5, interpolation=InterpolationMode.BILINEAR),
            transforms.ColorJitter(0.1, 0.1, 0.1, 0.05)
        ])
        self.lbl_aug = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(5, interpolation=InterpolationMode.NEAREST, fill=0)
        ])

    def __getitem__(s, i):
        img = Image.open(s.imgs[i])
        lbl = Image.open(s.lbls[i])
        seed = np.random.randint(2 ** 31 - 1)
        random.seed(seed); torch.manual_seed(seed)
        img = s.img_aug(img)
        random.seed(seed); torch.manual_seed(seed)
        lbl = s.lbl_aug(lbl)
        return s.tf(img), torch.from_numpy(np.array(lbl)).long()

    def __len__(s): return len(s.imgs)


# ======================GreenViT + 解码头 =================
class MyModelSeg(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from torch.nn import Conv2d, ReLU, Upsample, BatchNorm2d
        self.layers = torch.nn.Sequential(
            Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            Conv2d(1024, 512, 1, bias=False), ReLU(),
            Conv2d(512, 512, 3, padding=1, bias=False), BatchNorm2d(512), ReLU(),
            Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            Conv2d(512, 256, 1, bias=False), ReLU(),
            Conv2d(256, 256, 3, padding=1, bias=False), BatchNorm2d(256), ReLU(),
            Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            Conv2d(256, 128, 1, bias=False), ReLU(),
            Conv2d(128, 128, 3, padding=1, bias=False), BatchNorm2d(128), ReLU(),
            Upsample(scale_factor=1.75, mode='bilinear', align_corners=True),
            Conv2d(128, 64, 1, bias=False), ReLU(),
            Conv2d(64, 64, 3, padding=1, bias=False), BatchNorm2d(64), ReLU(),
            Conv2d(64, NUM_CLASSES, 1, bias=False))

    def forward(self, x_tokens):
        # x_tokens: [B,S,D]，例如 ViT-L/14@224 -> S=16*16, D=1024
        B, S, D = x_tokens.size()
        P = int(math.sqrt(S))
        x = x_tokens.reshape(B, P, P, D).permute(0, 3, 1, 2)  # [B,D,P,P]
        x = self.layers(x)  # [B,C,H,W]
        return x


class ViT_Seg_Model(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = MyModelSeg()

    def forward(self, x):
        tokens = self.backbone(x)   # [B,S,D]
        logits = self.head(tokens)  # [B,C,H,W]
        return logits


# =========================================================
# ====================== Swin + 轻量解码头 =================
class FPNHead(nn.Module):
    """灵活的 FPN 头，可以处理可变数量的输入层级"""
    def __init__(self, in_channels, fpn_dim=256, num_classes=NUM_CLASSES):
        super().__init__()
        self.num_levels = len(in_channels)
        self.proj = nn.ModuleList([nn.Conv2d(c, fpn_dim, 1, bias=False) for c in in_channels])
        self.bn = nn.ModuleList([nn.BatchNorm2d(fpn_dim) for _ in in_channels])
        self.act = nn.ReLU(inplace=True)
        self.fuse = nn.Conv2d(fpn_dim * self.num_levels, fpn_dim, 3, padding=1, bias=False)
        self.out = nn.Conv2d(fpn_dim, num_classes, 1, bias=False)

    def forward(self, feats):
        size = feats[0].shape[-2:]  # 使用第一个特征的尺寸作为参考
        ups = []
        for i, f in enumerate(feats):
            x = self.proj[i](f)
            x = self.bn[i](x)
            x = self.act(x)
            x = F.interpolate(x, size=size, mode='bilinear', align_corners=True)
            ups.append(x)
        x = torch.cat(ups, dim=1)
        x = self.fuse(x)
        x = self.out(x)
        x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=True)
        return x


class SwinSegModel(nn.Module):
    def __init__(self, variant='swin_tiny_patch4_window7_224', use_pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(
            variant,
            features_only=True,
            pretrained=use_pretrained
        )
        print(f"[SwinSegModel] 使用预训练权重: {use_pretrained}")

        # 探测通道数
        with torch.no_grad():
            dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
            test_feats = self.backbone(dummy)
            actual_channels = []
            for i, f in enumerate(test_feats):
                if f.dim() == 4 and f.shape[1] == f.shape[1]:
                    actual_channels.append(f.shape[1])
                else:
                    actual_channels.append(f.shape[1])
        print(f"[SwinSegModel] Detected channels: {actual_channels}")
        self.head = FPNHead(in_channels=tuple(actual_channels), fpn_dim=256, num_classes=NUM_CLASSES)

    def forward(self, x):
        feats = self.backbone(x)
        logits = self.head(feats)
        return logits


# =========================================================
# ====================== HF SegFormer (MiT-B0) =======
class HFSegformerBackbone(nn.Module):
    """
    使用 Hugging Face 的 SegformerModel 作为 encoder（MiT-B0 预训练，ImageNet-1k）。
    输出 4 个 stage 的特征图 [B,C,H,W] 列表，供 FPNHead 使用。
    """
    def __init__(self, name_or_path="nvidia/mit-b0", requires_grad=True, local_files_only=False):
        super().__init__()
        if not _HAS_HF:
            raise ImportError(
                f"transformers 未安装或导入失败：{_HF_IMPORT_ERROR}\n"
                "请先执行：pip install -U transformers"
            )
        self.encoder = SegformerModel.from_pretrained(
            name_or_path, local_files_only=local_files_only
        )
        if not requires_grad:
            for p in self.encoder.parameters():
                p.requires_grad = False

    @staticmethod
    def _seq_to_feat(x, img_size=IMG_SIZE):
        """
        将 [B, L, C] 的序列特征 reshape 成 [B, C, H, W]。
        由于输入已被统一 resize 为 (IMG_SIZE, IMG_SIZE)，H==W，可用 sqrt(L) 求边长。
        """
        if x.dim() == 4:
            return x  # 已是 [B,C,H,W]
        B, L, C = x.shape
        P = int(math.sqrt(L))
        return x.transpose(1, 2).reshape(B, C, P, P)

    def forward(self, x):
        # HF 的 SegformerModel 接收参数名 pixel_values（也支持直接位置参数）
        out = self.encoder(pixel_values=x, output_hidden_states=True, return_dict=True)
        # hidden_states: list[stage1..stage4], 元素通常为 [B, L, C]
        feats = []
        for hs in out.hidden_states:
            feats.append(self._seq_to_feat(hs, img_size=IMG_SIZE))
        return feats  # list of 4 levels [B,C,H,W]


class SegFormerTinyHF(nn.Module):
    """
    - 编码器：MiT-B0 (ImageNet-1k 预训练) from HF
    - 解码器：FPNHead
    """
    def __init__(self, num_classes=NUM_CLASSES, encoder_name_or_path="nvidia/mit-b0", freeze_encoder=False, local_files_only=False):
        super().__init__()
        self.backbone = HFSegformerBackbone(
            name_or_path=encoder_name_or_path,
            requires_grad=(not freeze_encoder),
            local_files_only=local_files_only
        )
        # MiT-B0 的通道固定为 (32, 64, 160, 256)
        self.head = FPNHead(in_channels=(32, 64, 160, 256), fpn_dim=256, num_classes=num_classes)

    def forward(self, x):
        feats = self.backbone(x)           # list of 4 [B,C,H,W]
        logits = self.head(feats)          # [B,NUM_CLASSES,H,W]
        return logits


# =========================================================
# ====================== 工具函数 =========================
def _save_ckpt(tag, model, optim, miou):
    fn = f"best_{tag}_miou{miou:.4f}.pt"
    torch.save({"model": model.state_dict(),
                "optim": optim.state_dict()}, fn)
    print(f"   ✔ Model saved → {fn}")


def calculate_model_stats(model, input_size=(1, 3, IMG_SIZE, IMG_SIZE)):
    """
    计算模型的参数量、FLOPs 和显存峰值
    """
    model.eval()
    device = next(model.parameters()).device

    # 参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_mb = total_params * 4 / 1024 ** 2  # float32

    # FLOPs
    flops = macs = 0
    if profile is not None:
        try:
            dummy_input = torch.randn(input_size).to(device)
            with torch.no_grad():
                macs, params = profile(model, inputs=(dummy_input,), verbose=False)
                flops = 2 * macs  # MACs → FLOPs 近似
        except Exception as e:
            print(f"FLOPs calculation failed: {e}")

    # 峰值显存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        dummy_input = torch.randn(input_size).to(device)
        with torch.no_grad():
            _ = model(dummy_input)
        peak_memory_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
        torch.cuda.empty_cache()
    else:
        peak_memory_mb = 0

    model.train()
    return {
        'params_m': total_params / 1e6,
        'trainable_params_m': trainable_params / 1e6,
        'params_mb': params_mb,
        'flops_g': flops / 1e9,
        'macs_g': macs / 1e9,
        'peak_memory_mb': peak_memory_mb
    }


def _append_log_block(tag, fold, step, line1,
                      latency_ms, eval_dice,
                      area_acc_pix, area_pred, area_gt,
                      model_stats=None, per_class_iou=None):
    """
    将一次验证输出追加到 LOG_FILE；用 "tag：F{fold} step 000xxxx |" 作为唯一键
    增加模型统计信息与按类 IoU
    """
    unique_header = f"{tag}：F{fold} step {step:07d} |"

    block = [
        line1,
        f"    ─ Inference latency {latency_ms:.2f} ms ({1000 / latency_ms:.1f} FPS)",
        f"    ─ Test-Dice {eval_dice:.4f} | AreaAcc(pixel) {area_acc_pix:.2f}% | "
        f"Pred Area {area_pred:.2f} m², GT {area_gt:.2f} m²",
    ]

    if model_stats:
        block.append(f"    ─ Model Stats: Params {model_stats['params_m']:.2f}M | "
                     f"FLOPs {model_stats['flops_g']:.2f}G | "
                     f"Peak Memory {model_stats['peak_memory_mb']:.1f}MB")

    if per_class_iou is not None and len(per_class_iou) == NUM_CLASSES:
        pcs = ", ".join([f"{CLASS_NAMES[i]} {per_class_iou[i]*100:.1f}%" for i in range(NUM_CLASSES)])
        block.append(f"    ─ Per-class IoU: {pcs}")

    block.append("-" * 90)

    try:
        need_write = True
        if os.path.exists(LOG_FILE):
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                content = f.read()
                if unique_header in content:
                    need_write = False
        if need_write:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write("\n".join(block) + "\n")
    except Exception as e:
        print(f"[LogWriteError] {e}")


# =========================================================
# ===================== 验证与评估 ========================
@torch.no_grad()
def validate(model, loader,
             dice_metric, iou_metric,
             ce_loss, dice_loss, focal_loss, tversky_loss,
             pa_metric, mpa_metric, iou_percls):
    """
    返回：
      avg_dice, avg_miou, avg_pa, avg_mpa, per_class_iou(np.array[C]),
      avg_loss, avg_focal, avg_tversky
    """
    model.eval()
    dice_metric.reset(); iou_metric.reset()
    pa_metric.reset(); mpa_metric.reset(); iou_percls.reset()

    loss_meter = 0.0; focal_meter = 0.0; tversky_meter = 0.0; n = 0

    for x, y in loader:
        x, y = x.cuda(), y.cuda().long()
        logits = model(x)

        # 与训练一致的加权验证损失
        loss = (0.4 * ce_loss(logits, y) +
                0.3 * dice_loss(logits, y) +
                0.2 * focal_loss(logits, y) +
                0.1 * tversky_loss(logits, y))

        loss_meter += loss.item() * x.size(0)
        focal_meter += focal_loss(logits, y).item() * x.size(0)
        tversky_meter += tversky_loss(logits, y).item() * x.size(0)

        pred = logits.argmax(1)
        dice_metric.update(pred, y)
        iou_metric.update(pred, y)
        pa_metric.update(pred, y)
        mpa_metric.update(pred, y)
        iou_percls.update(pred, y)

        n += x.size(0)

    model.train()
    avg_dice = dice_metric.compute().item()
    avg_iou  = iou_metric.compute().item()
    avg_pa   = pa_metric.compute().item()
    avg_mpa  = mpa_metric.compute().item()
    per_cls  = iou_percls.compute().detach().cpu().numpy()  # [C]

    return (avg_dice, avg_iou, avg_pa, avg_mpa, per_cls,
            loss_meter / n, focal_meter / n, tversky_meter / n)


@torch.no_grad()
def evaluate_full_image(model, transform, step,
                        img_path, gt_path, area_file,
                        tag="model", fold=1):
    """
    滑窗整图推理 + Dice + 面积精度（像元差分式为主）
    """
    model.eval()
    dice_metric = Dice(num_classes=NUM_CLASSES, average='macro').cuda()

    img_bgr = cv2.imread(img_path)
    gt_np = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    h, w, _ = img_bgr.shape
    gt = torch.from_numpy(gt_np).cuda()
    out_map = torch.zeros((h, w), dtype=torch.long).cuda()

    torch.cuda.synchronize(); t0 = time.time()

    y = 0
    while y * IMG_SIZE < h:
        ys = min(h, y * IMG_SIZE + IMG_SIZE) - IMG_SIZE
        x = 0
        while x * IMG_SIZE < w:
            xs = min(w, x * IMG_SIZE + IMG_SIZE) - IMG_SIZE
            crop = img_bgr[ys:ys + IMG_SIZE, xs:xs + IMG_SIZE, ::-1]  # BGR→RGB
            crop_tensor = transform(Image.fromarray(crop)).unsqueeze(0).cuda()
            logits = model(crop_tensor)  # [1,C,H,W]
            pred = logits.argmax(1).squeeze(0)  # [H,W]
            out_map[ys:ys + IMG_SIZE, xs:xs + IMG_SIZE] = pred
            x += 1
        y += 1

    torch.cuda.synchronize()
    latency = (time.time() - t0) * 1000
    print(f"    ─ Inference latency {latency:.2f} ms ({1000 / latency:.1f} FPS)")

    dice_val = dice_metric(out_map, gt).item()

    # 面积（像元差分为主）
    num_pred = (out_map == 1).sum().item()
    num_gt   = (gt == 1).sum().item()
    area_acc_pix = (1 - abs(num_pred - num_gt) / max(1, num_gt)) * 100  # %
    # 绝对面积（m²）仅作为附加报告
    area_pp  = calculate_area_per_pixel(area_file)
    area_pred = num_pred * area_pp if area_pp else 0
    area_gt   = num_gt * area_pp if area_pp else 0

    # 彩图保存到指定目录
    safe_tag = re.sub(r'[^A-Za-z0-9\-_.]+', '_', str(tag))
    out_dir = os.path.join(BASE_OUT_DIR, safe_tag, f"F{fold}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{safe_tag}_F{fold}_S{step:07d}.jpg")
    color_img = np.ones((h, w, 3), np.uint8) * 255
    arr = out_map.cpu().numpy()
    color_img[arr == 1] = (0, 255, 0)
    color_img[arr == 2] = (0, 0, 0)
    color_img[arr == 3] = (131, 139, 139)
    color_img[arr == 4] = (139, 69, 19)
    cv2.imwrite(out_path, color_img)

    print(f"    ─ Test-Dice {dice_val:.4f} | AreaAcc(pixel) {area_acc_pix:.2f}% | "
          f"Pred {area_pred:.2f} m², GT {area_gt:.2f} m²")

    model.train()
    return dice_val, area_acc_pix, area_pred, area_gt, latency


def calculate_area_per_pixel(path):
    """
    兼容现有 areadata.txt：pinum=..., shiji=...
    返回单位像元面积 upa（m²/px）
    """
    try:
        pinum = shiji = None
        with open(path, 'r') as f:
            for line in f:
                if line.startswith("pinum="):
                    pinum = float(line.split("=")[1])
                elif line.startswith("shiji="):
                    shiji = float(line.split("=")[1])
        if pinum is None or shiji is None:
            return None
        return ((shiji * 1000) / pinum) ** 2
    except Exception as e:
        print(f"Area-file error: {e}")
        return None


# =========================================================
# ===================== 训练模型 ======================
def train_one_model(tag, model, transform, dataset):
    """
    tag: 区分（'GreenViT' / 'Swin-T' / 'SegFormer-B0(HF)'）
    model: forward -> logits[B,C,H,W]
    """
    model = model.cuda().train()

    # 计算并显示模型统计信息
    print(f"\n   ▶ [{tag}] Computing model statistics...")
    model_stats = calculate_model_stats(model)
    print(f"   ▶ [{tag}] Model Statistics:")
    print(f"      • Parameters: {model_stats['params_m']:.2f}M ({model_stats['params_mb']:.1f}MB)")
    print(f"      • Trainable: {model_stats['trainable_params_m']:.2f}M")
    print(f"      • FLOPs: {model_stats['flops_g']:.2f}G")
    print(f"      • MACs: {model_stats['macs_g']:.2f}G")
    print(f"      • Peak Memory: {model_stats['peak_memory_mb']:.1f}MB")

    kfold = KFold(n_splits=KFOLD_SPLIT, shuffle=True, random_state=42)

    for fold, (tr_idx, va_idx) in enumerate(kfold.split(dataset), 1):
        print(f"\n================== Fold {fold}/{KFOLD_SPLIT} ({tag}) ==================")
        tr_ds, va_ds = Subset(dataset, tr_idx), Subset(dataset, va_idx)
        tr_ld = DataLoader(tr_ds, BATCH_SIZE, True, num_workers=NUM_WORKERS, drop_last=True)
        va_ld = DataLoader(va_ds, BATCH_SIZE, False, num_workers=NUM_WORKERS, drop_last=False)

        # 按模块设置不同学习率（backbone 更小）
        back_params, head_params = [], []
        for n, p in model.named_parameters():
            (back_params if ('backbone' in n) else head_params).append(p)

        optimizer = AdamW([{"params": head_params, "lr": 1e-3},
                           {"params": back_params, "lr": 5e-6}],
                          weight_decay=1e-2)
        scheduler = CosineAnnealingLR(optimizer, T_max=20_000)

        ce_loss = torch.nn.CrossEntropyLoss().cuda()
        dice_loss = DiceLoss().cuda()
        focal_loss = FocalLoss().cuda()
        tver_loss = TverskyLoss().cuda()

        m_dice = Dice(num_classes=NUM_CLASSES, average='macro').cuda()
        m_iou  = JaccardIndex(num_classes=NUM_CLASSES, task="multiclass").cuda()
        pa     = MulticlassAccuracy(num_classes=NUM_CLASSES, average='micro').cuda()  # PA
        mpa    = MulticlassAccuracy(num_classes=NUM_CLASSES, average='macro').cuda()  # mPA
        iou_pc = JaccardIndex(num_classes=NUM_CLASSES, task="multiclass", average=None).cuda()

        best_iou = 0.0
        trigger = 0
        step = 0

        # --------------------------- 训练循环 ---------------------------
        while True:
            model.train()
            for imgs, lbls in tr_ld:
                imgs, lbls = imgs.cuda(), lbls.cuda().long()
                logits = model(imgs)
                # 训练主损失
                loss = (0.4 * ce_loss(logits, lbls) +
                        0.3 * dice_loss(logits, lbls) +
                        0.2 * focal_loss(logits, lbls) +
                        0.1 * tver_loss(logits, lbls))

                loss.backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1

                if step % 1000 == 0:
                    (d, i, pa_val, mpa_val, per_cls,
                     vloss, vfocal, vtver) = validate(
                        model, va_ld, m_dice, m_iou,
                        ce_loss, dice_loss, focal_loss, tver_loss,
                        pa, mpa, iou_pc
                    )

                    # >>> 日志首行里显式加入 F{fold} <<<
                    line1 = (f"{tag}：F{fold} step {step:07d} | "
                             f"loss {vloss:.4f} Dice {d:.4f} mIoU {i:.4f} "
                             f"PA {pa_val:.4f} mPA {mpa_val:.4f} "
                             f"Focal {vfocal:.4f} Tversky {vtver:.4f}")
                    print(line1)

                    # 输出模型统计信息
                    print(f"    ─ Model Stats: Params {model_stats['params_m']:.2f}M | "
                          f"FLOPs {model_stats['flops_g']:.2f}G | "
                          f"Peak Memory {model_stats['peak_memory_mb']:.1f}MB")

                    if i > best_iou:
                        best_iou, trigger = i, 0
                    else:
                        trigger += 1
                        if trigger >= PATIENCE:
                            print(">>> Early stopping.")
                            break

                    # 评估 & 面积（并保存彩色图像到指定目录）
                    eval_dice, area_acc_pix, area_pred, area_gt, latency = evaluate_full_image(
                        model, transform, step,
                        img_path="C:/Users/ARRF/Desktop/XUZIQIANG/updateVIT/image/5.png",
                        gt_path="C:/Users/ARRF/Desktop/XUZIQIANG/updateVIT/image/5_class.png",
                        area_file="C:/Users/ARRF/Desktop/XUZIQIANG/updateVIT/areadata.txt",
                        tag=tag, fold=fold
                    )
                    print("-" * 90)

                    # 追加写入日志（包含模型统计、像元面积精度、按类 IoU）
                    _append_log_block(tag, fold, step, line1, latency, eval_dice,
                                      area_acc_pix, area_pred, area_gt,
                                      model_stats=model_stats, per_class_iou=per_cls)

                if step >= MAX_STEP or trigger >= PATIENCE:
                    break
            if step >= MAX_STEP or trigger >= PATIENCE:
                break
        # ------------------------- 训练循环结束 --------------------------

        print(f"▲ Fold {fold} finished at step {step}. Saving final model of [{tag}] ...")
        _save_ckpt(f"{tag.replace(' ', '_')}_fold{fold}", model, optimizer, best_iou)


# =========================================================
# ========================= 主函数 ========================
def main():
    # ---- 数据与 transform ----
    # 若希望严格 ImageNet 规范化，可改为：transform = get_default_transform(IMG_SIZE)
    _, transform_vit = load_model_and_transform("ViT-L/14")
    transform = transform_vit if transform_vit is not None else get_default_transform(IMG_SIZE)
    dataset = MyDataset(transform)

    # ------------------- 模型1：GreenViT -------------------
    vit_backbone, _ = load_model_and_transform("ViT-L/14")
    ckpt_path = "C:/Users/ARRF/Desktop/XUZIQIANG/updateVIT/ViT-L-model.pt"
    if os.path.exists(ckpt_path):
        vit_backbone.load_state_dict(torch.load(ckpt_path, map_location="cpu"), strict=False)
        print(f"Loaded backbone weights: {ckpt_path}")
    else:
        print("Warning: backbone ckpt not found → scratch.")
    model_vit = ViT_Seg_Model(vit_backbone)
    train_one_model("GreenViT", model_vit, transform, dataset)

    # --------------- 模型2：Swin Transformer ---------------
    model_swin = SwinSegModel('swin_tiny_patch4_window7_224', use_pretrained=True)
    train_one_model("Swin-T", model_swin, transform, dataset)

    # --------------- 模型3：SegFormer-Tiny (HF 预训练) ------
    # 说明：使用 MiT-B0 (ImageNet-1k) 作为编码器，接同一 FPN 头；不使用分割预训练权重。
    model_segformer_hf = SegFormerTinyHF(
        num_classes=NUM_CLASSES,
        encoder_name_or_path="nvidia/mit-b0",  # 若无网络，可换成本地目录
        freeze_encoder=False,
        local_files_only=False                  # 离线时改为 True，并提前把权重下到本地
    )
    print("使用 HF SegFormer encoder (MiT-B0, ImageNet-1k) + 相同 FPN 解码头")
    train_one_model("SegFormer-B0(HF)", model_segformer_hf, transform, dataset)


# =========================================================
if __name__ == "__main__":
    main()
# =========================================================
