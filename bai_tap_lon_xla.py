"""
BÀI TẬP LỚN XỬ LÝ ẢNH - ĐỀ TÀI 1 (bản gộp 1 file)
Chuyển đổi và phân tích ảnh theo các mô hình màu RGB, CMY, CMYK và HSV.
Kết hợp phân đoạn theo ngưỡng màu trên RGB và HSV, so sánh kết quả.

Cài thư viện:   pip install opencv-python numpy matplotlib
Chạy giao diện: python bai_tap_lon_xla.py
Chạy hàng loạt (không giao diện), có thể kèm tham số:
                python bai_tap_lon_xla.py --cli --input images --output results
"""
import argparse
import csv
import os
import sys
import tkinter as tk
from glob import glob
from tkinter import filedialog, messagebox, ttk

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

# ======================================================================
# 1. CÀI ĐẶT CHUYỂN ĐỔI GIỮA CÁC MÔ HÌNH MÀU (tự cài đặt bằng NumPy)
# ======================================================================

def bgr_to_rgb_float(img_bgr):
    """BGR uint8 (OpenCV) -> RGB float [0,1]."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0


def rgb_to_cmy(rgb):
    """C = 1 - R, M = 1 - G, Y = 1 - B (giá trị chuẩn hoá [0,1])."""
    return 1.0 - rgb


def cmy_to_rgb(cmy):
    return 1.0 - cmy


def rgb_to_cmyk(rgb):
    """K = 1 - max(R,G,B);  C = (1-R-K)/(1-K) ... ; K=1 -> C=M=Y=0."""
    k = 1.0 - rgb.max(axis=2)
    denom = 1.0 - k
    safe = np.where(denom < 1e-8, 1.0, denom)
    c = (1.0 - rgb[..., 0] - k) / safe
    m = (1.0 - rgb[..., 1] - k) / safe
    y = (1.0 - rgb[..., 2] - k) / safe
    zero = denom < 1e-8
    c[zero] = m[zero] = y[zero] = 0.0
    return np.dstack([c, m, y, k])


def cmyk_to_rgb(cmyk):
    c, m, y, k = [cmyk[..., i] for i in range(4)]
    return np.dstack([(1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k)])


def rgb_to_hsv_manual(rgb):
    """RGB [0,1] -> H [0,360), S [0,1], V [0,1] (công thức chuẩn)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(axis=2), rgb.min(axis=2)
    d = mx - mn
    v = mx
    s = np.where(mx > 1e-8, d / np.where(mx > 1e-8, mx, 1), 0.0)
    h = np.zeros_like(mx)
    dd = np.where(d > 1e-8, d, 1)
    mr = (mx == r) & (d > 1e-8)
    mg = (mx == g) & (d > 1e-8) & ~mr
    mb = (mx == b) & (d > 1e-8) & ~mr & ~mg
    h[mr] = (60 * ((g - b) / dd))[mr] % 360
    h[mg] = (60 * ((b - r) / dd) + 120)[mg]
    h[mb] = (60 * ((r - g) / dd) + 240)[mb]
    return np.dstack([h, s, v])


def hsv_to_rgb_manual(hsv):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    c = v * s
    hp = (h / 60.0) % 6
    x = c * (1 - np.abs(hp % 2 - 1))
    m = v - c
    z = np.zeros_like(h)
    conds = [hp < 1, (hp >= 1) & (hp < 2), (hp >= 2) & (hp < 3),
             (hp >= 3) & (hp < 4), (hp >= 4) & (hp < 5), hp >= 5]
    r = np.select(conds, [c, x, z, z, x, c])
    g = np.select(conds, [x, c, c, x, z, z])
    b = np.select(conds, [z, z, x, c, c, x])
    return np.dstack([r + m, g + m, b + m])


# ======================================================================
# 2. HIỂN THỊ VÀ PHÂN TÍCH CÁC KÊNH MÀU
# ======================================================================

def tint(channel, kind):
    """Tô màu mực in cho kênh C/M/Y/K để dễ quan sát."""
    ch = np.clip(channel, 0, 1)
    one = np.ones_like(ch)
    if kind == "C":
        return np.dstack([1 - ch, one, one])
    if kind == "M":
        return np.dstack([one, 1 - ch, one])
    if kind == "Y":
        return np.dstack([one, one, 1 - ch])
    return np.dstack([1 - ch] * 3)  # K


def show_channels(img_bgr, name, out_dir):
    """Lưu ảnh lưới: ảnh gốc + từng kênh của RGB, CMY, CMYK, HSV."""
    rgb = bgr_to_rgb_float(img_bgr)
    cmy = rgb_to_cmy(rgb)
    cmyk = rgb_to_cmyk(rgb)
    hsv = rgb_to_hsv_manual(rgb)

    fig, ax = plt.subplots(4, 5, figsize=(17, 12))
    for a in ax.ravel():
        a.axis("off")
    ax[0, 0].imshow(rgb); ax[0, 0].set_title("Ảnh gốc")
    for i, (n, col) in enumerate(zip("RGB", ["Reds", "Greens", "Blues"])):
        ax[0, i + 1].imshow(rgb[..., i], cmap=col, vmin=0, vmax=1)
        ax[0, i + 1].set_title(f"RGB - kênh {n}")
    for i, n in enumerate("CMY"):
        ax[1, i + 1].imshow(tint(cmy[..., i], n)); ax[1, i + 1].set_title(f"CMY - kênh {n}")
    for i, n in enumerate("CMYK"):
        ax[2, i + 1].imshow(tint(cmyk[..., i], n)); ax[2, i + 1].set_title(f"CMYK - kênh {n}")
    ax[3, 1].imshow(hsv[..., 0], cmap="hsv", vmin=0, vmax=360); ax[3, 1].set_title("HSV - H (0-360°)")
    ax[3, 2].imshow(hsv[..., 1], cmap="gray", vmin=0, vmax=1); ax[3, 2].set_title("HSV - S")
    ax[3, 3].imshow(hsv[..., 2], cmap="gray", vmin=0, vmax=1); ax[3, 3].set_title("HSV - V")
    plt.suptitle(f"Các kênh màu - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{name}_channels.png"), dpi=110)
    plt.close()


def show_histograms(img_bgr, name, out_dir):
    """Histogram từng kênh của RGB và HSV."""
    rgb = bgr_to_rgb_float(img_bgr)
    hsv = rgb_to_hsv_manual(rgb)
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for i, (n, c) in enumerate(zip("RGB", ["r", "g", "b"])):
        ax[0, i].hist(rgb[..., i].ravel(), bins=64, range=(0, 1), color=c)
        ax[0, i].set_title(f"Histogram {n}")
    ax[1, 0].hist(hsv[..., 0].ravel(), bins=72, range=(0, 360), color="purple"); ax[1, 0].set_title("Histogram H")
    ax[1, 1].hist(hsv[..., 1].ravel(), bins=64, range=(0, 1), color="gray"); ax[1, 1].set_title("Histogram S")
    ax[1, 2].hist(hsv[..., 2].ravel(), bins=64, range=(0, 1), color="black"); ax[1, 2].set_title("Histogram V")
    plt.suptitle(f"Histogram các kênh - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{name}_hist.png"), dpi=100)
    plt.close()


def channel_statistics(img_bgr):
    """Trả về dict {tên kênh: (mean, std, min, max)} cho cả 4 mô hình."""
    rgb = bgr_to_rgb_float(img_bgr)
    models = {"RGB": (rgb, "RGB"), "CMY": (rgb_to_cmy(rgb), "CMY"),
              "CMYK": (rgb_to_cmyk(rgb), "CMYK"), "HSV": (rgb_to_hsv_manual(rgb), "HSV")}
    stats = {}
    for mname, (arr, labels) in models.items():
        for i, lb in enumerate(labels):
            ch = arr[..., i]
            stats[f"{mname}_{lb}"] = (ch.mean(), ch.std(), ch.min(), ch.max())
    return stats


def verify_conversions(img_bgr):
    """Kiểm tra độ chính xác: so với OpenCV và sai số khứ hồi."""
    rgb = bgr_to_rgb_float(img_bgr)
    hsv_m = rgb_to_hsv_manual(rgb)
    hsv_cv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV_FULL).astype(np.float64)  # H 0-255
    h_cv = hsv_cv[..., 0] * 360 / 255
    dh = np.abs(hsv_m[..., 0] - h_cv)
    dh = np.minimum(dh, 360 - dh)
    return {
        "HSV: sai lệch H trung bình so với OpenCV (độ)": float(dh.mean()),
        "HSV: sai lệch S+V trung bình so với OpenCV": float(
            (np.abs(hsv_m[..., 1] - hsv_cv[..., 1] / 255) + np.abs(hsv_m[..., 2] - hsv_cv[..., 2] / 255)).mean() / 2),
        "RGB->CMY->RGB: sai số lớn nhất": float(np.abs(cmy_to_rgb(rgb_to_cmy(rgb)) - rgb).max()),
        "RGB->CMYK->RGB: sai số lớn nhất": float(np.abs(cmyk_to_rgb(rgb_to_cmyk(rgb)) - rgb).max()),
        "RGB->HSV->RGB: sai số lớn nhất": float(np.abs(hsv_to_rgb_manual(hsv_m) - rgb).max()),
    }


# ======================================================================
# 3. PHÂN ĐOẠN THEO NGƯỠNG MÀU TRÊN RGB, HSV VÀ KẾT HỢP
# ======================================================================
# Ngưỡng HSV theo thang OpenCV: H 0-179, S 0-255, V 0-255
HSV_RANGES = {
    "red":    [((0, 100, 50), (10, 255, 255)), ((170, 100, 50), (179, 255, 255))],
    "yellow": [((20, 100, 50), (35, 255, 255))],
    "green":  [((36, 80, 40), (85, 255, 255))],
    "blue":   [((95, 100, 40), (130, 255, 255))],
}


def segment_rgb(img_bgr, color):
    """Ngưỡng trên không gian RGB (luật so sánh giữa các kênh)."""
    b, g, r = [c.astype(np.int16) for c in cv2.split(img_bgr)]
    if color == "red":
        m = (r > 100) & (r - g > 60) & (r - b > 60)
    elif color == "green":
        m = (g > 80) & (g - r > 30) & (g - b > 30)
    elif color == "blue":
        m = (b > 80) & (b - r > 40) & (b - g > 30)
    elif color == "yellow":
        m = (r > 120) & (g > 120) & (np.abs(r - g) < 60) & (b < 0.6 * np.minimum(r, g))
    else:
        raise ValueError(color)
    return (m * 255).astype(np.uint8)


def segment_hsv(img_bgr, color):
    """Ngưỡng trên không gian HSV bằng cv2.inRange."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HSV_RANGES[color]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    return mask


def clean_mask(mask, k=5):
    """Hậu xử lý hình thái học: mở (bỏ nhiễu) rồi đóng (lấp lỗ)."""
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)


def segment_all(img_bgr, color):
    """Trả về dict 4 phương pháp: RGB, HSV, RGB∩HSV (AND), RGB∪HSV (OR)."""
    m_rgb = clean_mask(segment_rgb(img_bgr, color))
    m_hsv = clean_mask(segment_hsv(img_bgr, color))
    return {
        "RGB": m_rgb,
        "HSV": m_hsv,
        "RGB AND HSV": cv2.bitwise_and(m_rgb, m_hsv),
        "RGB OR HSV": cv2.bitwise_or(m_rgb, m_hsv),
    }


# ======================================================================
# 4. ĐÁNH GIÁ VÀ SO SÁNH
# ======================================================================

def metrics(pred, gt):
    p, g = pred > 0, gt > 0
    tp = np.logical_and(p, g).sum()
    fp = np.logical_and(p, ~g).sum()
    fn = np.logical_and(~p, g).sum()
    eps = 1e-9
    prec, rec = tp / (tp + fp + eps), tp / (tp + fn + eps)
    return {"IoU": tp / (tp + fp + fn + eps), "Dice": 2 * tp / (2 * tp + fp + fn + eps),
            "Precision": prec, "Recall": rec, "F1": 2 * prec * rec / (prec + rec + eps)}


def mask_iou(a, b):
    a, b = a > 0, b > 0
    return np.logical_and(a, b).sum() / (np.logical_or(a, b).sum() + 1e-9)


def save_segmentation_figure(img_bgr, masks, color, name, out_dir, gt=None):
    n = len(masks) + 1 + (gt is not None)
    fig, ax = plt.subplots(2, n, figsize=(3.2 * n, 6.4))
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    col = 0
    ax[0, col].imshow(rgb); ax[0, col].set_title("Ảnh gốc"); ax[1, col].axis("off")
    if gt is not None:
        col += 1
        ax[0, col].imshow(gt, cmap="gray"); ax[0, col].set_title("Ground truth")
        ax[1, col].imshow(cv2.bitwise_and(rgb, rgb, mask=gt)); ax[1, col].set_title("Vùng GT")
    for (mname, m) in masks.items():
        col += 1
        ax[0, col].imshow(m, cmap="gray")
        ttl = mname
        if gt is not None:
            ttl += f"\nIoU={metrics(m, gt)['IoU']:.3f}"
        ax[0, col].set_title(ttl)
        ax[1, col].imshow(cv2.bitwise_and(rgb, rgb, mask=m))
    for a in ax.ravel():
        a.axis("off")
    plt.suptitle(f"Phân đoạn màu '{color}' - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{name}_seg_{color}.png"), dpi=100)
    plt.close()


def plot_summary(rows, colors, out_dir):
    """Biểu đồ cột: IoU trung bình theo từng màu và phương pháp."""
    methods = ["RGB", "HSV", "RGB AND HSV", "RGB OR HSV"]
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.2
    for j, m in enumerate(methods):
        vals = []
        for c in colors:
            v = [r["IoU"] for r in rows if r["color"] == c and r["method"] == m]
            vals.append(np.mean(v) if v else 0)
        ax.bar(np.arange(len(colors)) + j * w, vals, w, label=m)
    ax.set_xticks(np.arange(len(colors)) + 1.5 * w)
    ax.set_xticklabels(colors)
    ax.set_ylabel("IoU trung bình")
    ax.set_ylim(0, 1.05)
    ax.set_title("So sánh chất lượng phân đoạn trên cùng tập ảnh")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "summary_iou.png"), dpi=110)
    plt.close()


# ======================================================================
# 5. TẠO TẬP ẢNH MẪU (có ground truth) KHI CHƯA CÓ ẢNH
# ======================================================================

def generate_samples(folder, n=6, seed=0):
    """Ảnh tổng hợp: nền xám, các hình đỏ/xanh lá/xanh dương/vàng,
    chiếu sáng không đều (bóng tối) + nhiễu -> thể hiện ưu thế của HSV."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(folder, "gt"), exist_ok=True)
    base = {"red": (40, 40, 220), "green": (50, 190, 60), "blue": (210, 70, 40), "yellow": (40, 220, 230)}
    H = W = 320
    for i in range(n):
        img = np.full((H, W, 3), rng.integers(110, 170), np.uint8).astype(np.float64)
        gts = {c: np.zeros((H, W), np.uint8) for c in base}
        for c, bgr in base.items():
            for _ in range(2):
                cx, cy = int(rng.integers(40, W - 40)), int(rng.integers(40, H - 40))
                s = int(rng.integers(22, 40))
                layer = np.zeros((H, W), np.uint8)
                if rng.random() < 0.5:
                    cv2.circle(layer, (cx, cy), s, 255, -1)
                else:
                    cv2.rectangle(layer, (cx - s, cy - s), (cx + s, cy + s), 255, -1)
                img[layer > 0] = bgr
                for k in gts:  # vật sau đè lên vật trước
                    gts[k][layer > 0] = 0
                gts[c][layer > 0] = 255
        # chiếu sáng không đều: dải sáng ngang + vùng bóng tối
        grad = np.tile(np.linspace(1.15, 0.35, W), (H, 1))
        img *= grad[..., None]
        img += rng.normal(0, 6 + 2 * i, img.shape)  # nhiễu tăng dần theo ảnh
        img = np.clip(img, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(folder, f"sample_{i + 1:02d}.png"), img)
        for c, g in gts.items():
            cv2.imwrite(os.path.join(folder, "gt", f"sample_{i + 1:02d}_{c}.png"), g)


# ======================================================================
# 5b. TIỀN XỬ LÝ ẢNH (thực hiện TRƯỚC khi chuyển đổi mô hình màu)
# ======================================================================

def preprocess(img_bgr, denoise="none", ksize=5, clahe=False, clip=2.0):
    """Tiền xử lý: (1) lọc nhiễu Gaussian/Median; (2) CLAHE trên kênh V (cân bằng sáng cục bộ).
    denoise: 'none' | 'gaussian' | 'median';  ksize: kích thước nhân lọc (số lẻ >= 3)."""
    out = img_bgr.copy()
    k = max(3, int(ksize))
    k = k if k % 2 == 1 else k + 1
    if denoise == "gaussian":
        out = cv2.GaussianBlur(out, (k, k), 0)
    elif denoise == "median":
        out = cv2.medianBlur(out, k)
    if clahe:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        eq = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8))
        hsv[..., 2] = eq.apply(hsv[..., 2])
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return out


# ======================================================================
# 6. CHẾ ĐỘ DÒNG LỆNH (chạy hàng loạt, không giao diện)
# ======================================================================

def cli_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="images", help="thư mục ảnh đầu vào")
    ap.add_argument("--output", default="results", help="thư mục kết quả")
    ap.add_argument("--colors", nargs="+", default=["red", "green", "blue", "yellow"],
                    choices=list(HSV_RANGES.keys()))
    ap.add_argument("--denoise", default="none", choices=["none", "gaussian", "median"], help="lọc nhiễu trước khi xử lý")
    ap.add_argument("--ksize", type=int, default=5, help="kích thước nhân lọc nhiễu")
    ap.add_argument("--clahe", action="store_true", help="bật CLAHE trên kênh V")
    args = ap.parse_args()

    os.makedirs(args.input, exist_ok=True)
    os.makedirs(args.output, exist_ok=True)
    files = sorted(sum([glob(os.path.join(args.input, e)) for e in ("*.png", "*.jpg", "*.jpeg", "*.bmp")], []))
    if not files:
        print("[!] Chưa có ảnh -> tự sinh tập ảnh mẫu có ground truth trong", args.input)
        generate_samples(args.input)
        files = sorted(glob(os.path.join(args.input, "*.png")))

    rows, stat_rows = [], []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f)
        if img is None:
            continue
        img = preprocess(img, args.denoise, args.ksize, args.clahe)
        print(f"\n=== Xử lý {name} ({img.shape[1]}x{img.shape[0]}) ===")

        # --- Mục 1+2: chuyển đổi, hiển thị, phân tích kênh ---
        show_channels(img, name, args.output)
        show_histograms(img, name, args.output)
        for k, (mean, std, mn, mx) in channel_statistics(img).items():
            stat_rows.append({"image": name, "channel": k, "mean": mean, "std": std, "min": mn, "max": mx})
        for k, v in verify_conversions(img).items():
            print(f"  {k}: {v:.6f}")

        # --- Mục 3: phân đoạn + so sánh ---
        for color in args.colors:
            masks = segment_all(img, color)
            gt_path = os.path.join(args.input, "gt", f"{name}_{color}.png")
            gt = cv2.imread(gt_path, 0) if os.path.exists(gt_path) else None
            save_segmentation_figure(img, masks, color, name, args.output, gt)
            for mname, m in masks.items():
                row = {"image": name, "color": color, "method": mname,
                       "area_ratio": float((m > 0).mean()),
                       "IoU_vs_RGB": mask_iou(m, masks["RGB"]), "IoU_vs_HSV": mask_iou(m, masks["HSV"])}
                if gt is not None:
                    row.update(metrics(m, gt))
                rows.append(row)

    # --- Ghi kết quả ---
    with open(os.path.join(args.output, "channel_stats.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stat_rows[0].keys()))
        w.writeheader(); w.writerows(stat_rows)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("image", "color", "method"), k))
    with open(os.path.join(args.output, "segmentation_results.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)

    if any("IoU" in r for r in rows):
        plot_summary([r for r in rows if "IoU" in r], args.colors, args.output)
        print("\n=== BẢNG TỔNG HỢP (trung bình trên toàn bộ ảnh) ===")
        print(f"{'Màu':8s}{'Phương pháp':14s}{'IoU':>7s}{'Dice':>7s}{'Prec':>7s}{'Recall':>8s}")
        for c in args.colors:
            for m in ["RGB", "HSV", "RGB AND HSV", "RGB OR HSV"]:
                sel = [r for r in rows if r["color"] == c and r["method"] == m and "IoU" in r]
                if sel:
                    avg = lambda k: np.mean([r[k] for r in sel])
                    print(f"{c:8s}{m:14s}{avg('IoU'):7.3f}{avg('Dice'):7.3f}{avg('Precision'):7.3f}{avg('Recall'):8.3f}")
    print(f"\nHoàn tất. Kết quả lưu trong thư mục: {args.output}/")



# ======================================================================
# 7. ỨNG DỤNG GIAO DIỆN (Tkinter)
# ======================================================================

MAX_SIDE = 700  # thu nhỏ ảnh lớn để xử lý nhanh

# Ngưỡng mẫu: rgb=(Rmin,Rmax,Gmin,Gmax,Bmin,Bmax)  hsv=(Hmin,Hmax,Smin,Smax,Vmin,Vmax) (thang OpenCV H 0-179)
# Hmin > Hmax nghĩa là khoảng H vòng qua 0 (màu đỏ)
PRESETS = {
    "Đỏ":         dict(rgb=(100, 255, 0, 100, 0, 100), hsv=(170, 10, 100, 255, 50, 255)),
    "Xanh lá":    dict(rgb=(0, 110, 80, 255, 0, 110),  hsv=(36, 85, 80, 255, 40, 255)),
    "Xanh dương": dict(rgb=(0, 100, 0, 110, 80, 255),  hsv=(95, 130, 100, 255, 40, 255)),
    "Vàng":       dict(rgb=(120, 255, 120, 255, 0, 100), hsv=(20, 35, 100, 255, 50, 255)),
    "Tùy chỉnh":  dict(rgb=(0, 255, 0, 255, 0, 255),   hsv=(0, 179, 0, 255, 0, 255)),
}
RGB_NAMES = ["R min", "R max", "G min", "G max", "B min", "B max"]
HSV_NAMES = ["H min", "H max", "S min", "S max", "V min", "V max"]
MODELS = ["RGB", "CMY", "CMYK", "HSV"]


# ---------------------------------------------------------------- xử lý
def imread_unicode(path):
    """Đọc ảnh an toàn với đường dẫn có dấu tiếng Việt trên Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_resized(path):
    img = imread_unicode(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def seg_rgb_range(img, v):
    rmin, rmax, gmin, gmax, bmin, bmax = v
    return cv2.inRange(img, (bmin, gmin, rmin), (bmax, gmax, rmax))  # ảnh OpenCV là BGR


def seg_hsv_range(img, v):
    hmin, hmax, smin, smax, vmin, vmax = v
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if hmin <= hmax:
        return cv2.inRange(hsv, (hmin, smin, vmin), (hmax, smax, vmax))
    m1 = cv2.inRange(hsv, (hmin, smin, vmin), (179, smax, vmax))
    m2 = cv2.inRange(hsv, (0, smin, vmin), (hmax, smax, vmax))
    return cv2.bitwise_or(m1, m2)


def segment(img, rgb_v, hsv_v, k):
    m_rgb, m_hsv = seg_rgb_range(img, rgb_v), seg_hsv_range(img, hsv_v)
    if k >= 3:
        k = k if k % 2 else k + 1
        m_rgb, m_hsv = clean_mask(m_rgb, k), clean_mask(m_hsv, k)
    return {"RGB": m_rgb, "HSV": m_hsv,
            "RGB AND HSV": cv2.bitwise_and(m_rgb, m_hsv),
            "RGB OR HSV": cv2.bitwise_or(m_rgb, m_hsv)}


def model_items(m, rgb, cmy, cmyk, hsv):
    """Danh sách (tiêu đề, mảng, tham số imshow) cho các kênh của mô hình m."""
    if m == "RGB":
        return [(n, rgb[..., i], dict(cmap=c, vmin=0, vmax=1))
                for i, (n, c) in enumerate(zip("RGB", ["Reds", "Greens", "Blues"]))]
    if m == "CMY":
        return [(n, tint(cmy[..., i], n), {}) for i, n in enumerate("CMY")]
    if m == "CMYK":
        return [(n, tint(cmyk[..., i], n), {}) for i, n in enumerate("CMYK")]
    return [("H (0-360°)", hsv[..., 0], dict(cmap="hsv", vmin=0, vmax=360)),
            ("S", hsv[..., 1], dict(cmap="gray", vmin=0, vmax=1)),
            ("V", hsv[..., 2], dict(cmap="gray", vmin=0, vmax=1))]


# ---------------------------------------------------------------- giao diện
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Phân tích ảnh theo mô hình màu RGB - CMY - CMYK - HSV")
        self.geometry("1320x820")
        self.img_orig = None  # ảnh gốc đã mở
        self.img = None       # ảnh sau tiền xử lý (dùng cho mọi tab)
        self.path = None
        self.gt = None
        self.masks = None
        self._job = None
        self._loading = False
        self.batch_rows = []

        top = ttk.Frame(self, padding=4)
        top.pack(fill="x")
        ttk.Button(top, text="📂 Mở ảnh...", command=self.open_image).pack(side="left")
        ttk.Button(top, text="💾 Xuất kết quả...", command=self.export_all).pack(side="left", padx=6)
        self.lbl_path = ttk.Label(top, text="Chưa mở ảnh nào")
        self.lbl_path.pack(side="left", padx=10)

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        self.build_tab_pre()
        self.build_tab_channels()
        self.build_tab_stats()
        self.build_tab_seg()
        self.build_tab_batch()

    # ---------- tiện ích
    def make_canvas(self, parent):
        fig = Figure(figsize=(8, 5), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        tb = NavigationToolbar2Tk(canvas, parent, pack_toolbar=False)
        tb.pack(side="bottom", fill="x")
        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        return fig, canvas

    def need_image(self):
        if self.img is None:
            messagebox.showinfo("Thông báo", "Hãy mở một ảnh trước (nút 'Mở ảnh...').")
            return False
        return True

    def open_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh", filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("Tất cả", "*.*")])
        if not path:
            return
        img = load_resized(path)
        if img is None:
            messagebox.showerror("Lỗi", "Không đọc được file ảnh.")
            return
        self.img_orig, self.path, self.gt = img, path, None
        self.lbl_path.config(text=f"{os.path.basename(path)}  ({img.shape[1]}x{img.shape[0]})")
        self.update_pipeline()

    # ---------- Tab 1: tiền xử lý
    def build_tab_pre(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="1. Tiền xử lý")
        left = ttk.Frame(tab, padding=8)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Lọc nhiễu:", font=("", 10, "bold")).pack(anchor="w")
        self.cb_dn = ttk.Combobox(left, values=["Không", "Gaussian", "Median"], state="readonly", width=12)
        self.cb_dn.set("Không")
        self.cb_dn.pack(anchor="w", pady=2)
        self.cb_dn.bind("<<ComboboxSelected>>", lambda e: self.on_pre_change())
        ttk.Label(left, text="Kích thước nhân (3-15):").pack(anchor="w", pady=(8, 0))
        self.var_ks = tk.IntVar(value=5)
        tk.Scale(left, from_=3, to=15, orient="horizontal", variable=self.var_ks, length=190,
                 command=lambda _v: self.on_pre_change()).pack(anchor="w")
        ttk.Separator(left).pack(fill="x", pady=10)
        self.var_clahe = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="CLAHE trên kênh V\n(cân bằng sáng cục bộ)", variable=self.var_clahe,
                        command=self.on_pre_change).pack(anchor="w")
        ttk.Label(left, text="Clip limit (1-8):").pack(anchor="w", pady=(8, 0))
        self.var_clip = tk.DoubleVar(value=2.0)
        tk.Scale(left, from_=1, to=8, resolution=0.5, orient="horizontal", variable=self.var_clip, length=190,
                 command=lambda _v: self.on_pre_change()).pack(anchor="w")
        ttk.Label(left, wraplength=200, foreground="#555", text=(
            "\nẢnh sau tiền xử lý được dùng cho TẤT CẢ các tab phía sau "
            "(chuyển đổi màu, thống kê, phân đoạn, tập ảnh).")).pack(anchor="w")
        self.fig_pre, self.cv_pre = self.make_canvas(tab)
        self._pre_job = None

    def pre_params(self):
        dn = {"Không": "none", "Gaussian": "gaussian", "Median": "median"}[self.cb_dn.get()]
        return dict(denoise=dn, ksize=self.var_ks.get(), clahe=self.var_clahe.get(), clip=self.var_clip.get())

    def pre_active(self):
        p = self.pre_params()
        return p["denoise"] != "none" or p["clahe"]

    def on_pre_change(self):
        if self._pre_job:
            self.after_cancel(self._pre_job)
        self._pre_job = self.after(150, self.update_pipeline)

    def update_pipeline(self):
        """Tiền xử lý rồi cập nhật toàn bộ các tab."""
        self._pre_job = None
        if self.img_orig is None:
            return
        self.img = preprocess(self.img_orig, **self.pre_params())
        self.draw_pre()
        self.draw_channels()
        self.draw_stats()
        self.run_seg()

    def draw_pre(self):
        a, b = cv2.cvtColor(self.img_orig, cv2.COLOR_BGR2RGB), cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        self.fig_pre.clear()
        ax = self.fig_pre.subplots(1, 3)
        ax[0].imshow(a); ax[0].set_title("Ảnh gốc"); ax[0].axis("off")
        ax[1].imshow(b); ax[1].set_title("Sau tiền xử lý" if self.pre_active() else "Chưa áp dụng tiền xử lý")
        ax[1].axis("off")
        v0 = cv2.cvtColor(self.img_orig, cv2.COLOR_BGR2HSV)[..., 2].ravel()
        v1 = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)[..., 2].ravel()
        ax[2].hist(v0, bins=64, range=(0, 255), alpha=0.6, label="V gốc")
        ax[2].hist(v1, bins=64, range=(0, 255), alpha=0.6, label="V sau xử lý")
        ax[2].set_title("Histogram kênh V (độ sáng)"); ax[2].legend()
        ax[2].set_xlabel(f"Nhiễu ước lượng (std chênh lệch): "
                         f"{float(np.std(self.img_orig.astype(np.float32) - self.img.astype(np.float32))):.2f}")
        self.fig_pre.tight_layout()
        self.cv_pre.draw()

    # ---------- Tab 1: chuyển đổi và hiển thị kênh
    def build_tab_channels(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="2. Chuyển đổi & kênh màu")
        bar = ttk.Frame(tab, padding=4)
        bar.pack(fill="x")
        ttk.Label(bar, text="Mô hình màu:").pack(side="left")
        self.cb_model = ttk.Combobox(bar, values=["Tất cả"] + MODELS, state="readonly", width=10)
        self.cb_model.set("Tất cả")
        self.cb_model.pack(side="left", padx=4)
        self.cb_model.bind("<<ComboboxSelected>>", lambda e: self.draw_channels())
        self.lbl_pixel = ttk.Label(bar, text="👆 Nhấp chuột vào ảnh gốc để xem giá trị điểm ảnh ở cả 4 mô hình màu")
        self.lbl_pixel.pack(side="left", padx=14)
        self.fig_ch, self.cv_ch = self.make_canvas(tab)
        self.cv_ch.mpl_connect("button_press_event", self.on_click)
        self.orig_ax = None

    def draw_channels(self):
        if self.img is None:
            return
        rgb = bgr_to_rgb_float(self.img)
        cmy, cmyk, hsv = rgb_to_cmy(rgb), rgb_to_cmyk(rgb), rgb_to_hsv_manual(rgb)
        sel = self.cb_model.get()
        models = MODELS if sel == "Tất cả" else [sel]
        self.fig_ch.clear()
        axes = self.fig_ch.subplots(len(models), 5, squeeze=False)
        for a in axes.ravel():
            a.axis("off")
        axes[0, 0].imshow(rgb)
        axes[0, 0].set_title("Ảnh đầu vào (nhấp để đo)", fontsize=9)
        self.orig_ax = axes[0, 0]
        for r, m in enumerate(models):
            for c, (t, arr, kw) in enumerate(model_items(m, rgb, cmy, cmyk, hsv)):
                axes[r, c + 1].imshow(arr, **kw)
                axes[r, c + 1].set_title(f"{m} - {t}", fontsize=9)
        self.fig_ch.tight_layout()
        self.cv_ch.draw()

    def on_click(self, ev):
        if self.img is None or ev.inaxes is not self.orig_ax or ev.xdata is None:
            return
        x, y = int(round(ev.xdata)), int(round(ev.ydata))
        h, w = self.img.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        b, g, r = [int(v) for v in self.img[y, x]]
        rgb = np.array([[[r, g, b]]], np.float64) / 255
        cmy = rgb_to_cmy(rgb)[0, 0]
        cmyk = rgb_to_cmyk(rgb)[0, 0]
        hsv = rgb_to_hsv_manual(rgb)[0, 0]
        self.lbl_pixel.config(text=(
            f"({x},{y})  RGB=({r},{g},{b})  CMY=({cmy[0]:.2f},{cmy[1]:.2f},{cmy[2]:.2f})  "
            f"CMYK=({cmyk[0]:.2f},{cmyk[1]:.2f},{cmyk[2]:.2f},{cmyk[3]:.2f})  "
            f"HSV=({hsv[0]:.0f}°,{hsv[1]:.2f},{hsv[2]:.2f})"))

    # ---------- Tab 2: histogram, thống kê, kiểm chứng
    def build_tab_stats(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="3. Histogram & thống kê")
        bar = ttk.Frame(tab, padding=4)
        bar.pack(fill="x")
        ttk.Label(bar, text="Mô hình màu:").pack(side="left")
        self.cb_stat = ttk.Combobox(bar, values=MODELS, state="readonly", width=8)
        self.cb_stat.set("RGB")
        self.cb_stat.pack(side="left", padx=4)
        self.cb_stat.bind("<<ComboboxSelected>>", lambda e: self.draw_stats())
        bottom = ttk.Frame(tab)
        bottom.pack(side="bottom", fill="x")
        self.tree_stat = ttk.Treeview(bottom, columns=("k", "mean", "std", "min", "max"), show="headings", height=5)
        for c, t in zip(("k", "mean", "std", "min", "max"), ("Kênh", "Trung bình", "Độ lệch chuẩn", "Min", "Max")):
            self.tree_stat.heading(c, text=t)
            self.tree_stat.column(c, width=120, anchor="center")
        self.tree_stat.pack(side="left", padx=4, pady=4)
        self.txt_verify = tk.Text(bottom, height=7, width=75)
        self.txt_verify.pack(side="left", fill="x", expand=True, padx=4, pady=4)
        self.fig_hi, self.cv_hi = self.make_canvas(tab)

    def draw_stats(self):
        if self.img is None:
            return
        m = self.cb_stat.get()
        rgb = bgr_to_rgb_float(self.img)
        arr = {"RGB": rgb, "CMY": rgb_to_cmy(rgb), "CMYK": rgb_to_cmyk(rgb),
               "HSV": rgb_to_hsv_manual(rgb)}[m]
        labels = list(m)
        colors = {"R": "r", "G": "g", "B": "b", "C": "c", "M": "m", "Y": "gold", "K": "k", "H": "purple",
                  "S": "gray", "V": "black"}
        self.fig_hi.clear()
        axes = self.fig_hi.subplots(1, len(labels), squeeze=False)[0]
        for i, lb in enumerate(labels):
            rng = (0, 360) if (m == "HSV" and lb == "H") else (0, 1)
            axes[i].hist(arr[..., i].ravel(), bins=64, range=rng, color=colors[lb])
            axes[i].set_title(f"Histogram {m} - {lb}", fontsize=10)
        self.fig_hi.tight_layout()
        self.cv_hi.draw()

        self.tree_stat.delete(*self.tree_stat.get_children())
        for k, (mean, std, mn, mx) in channel_statistics(self.img).items():
            if k.startswith(m + "_"):
                self.tree_stat.insert("", "end", values=(k, f"{mean:.4f}", f"{std:.4f}", f"{mn:.4f}", f"{mx:.4f}"))
        self.txt_verify.delete("1.0", "end")
        self.txt_verify.insert("end", "Kiểm chứng độ chính xác phép chuyển đổi:\n")
        for k, v in verify_conversions(self.img).items():
            self.txt_verify.insert("end", f"  • {k}: {v:.6f}\n")
        self.txt_verify.insert("end", "(H: độ 0-360; các kênh khác: 0-1)")

    # ---------- Tab 3: phân đoạn
    def build_tab_seg(self):
        tab = ttk.Frame(self.nb)
        self.nb.add(tab, text="4. Phân đoạn theo ngưỡng")
        left = ttk.Frame(tab, padding=6)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Màu mục tiêu (ngưỡng mẫu):").pack(anchor="w")
        self.cb_preset = ttk.Combobox(left, values=list(PRESETS), state="readonly", width=14)
        self.cb_preset.set("Đỏ")
        self.cb_preset.pack(anchor="w", pady=2)
        self.cb_preset.bind("<<ComboboxSelected>>", lambda e: self.apply_preset())

        self.vars = {}
        ttk.Label(left, text="Ngưỡng RGB (0-255)", font=("", 10, "bold")).pack(anchor="w", pady=(8, 0))
        for n in RGB_NAMES:
            self.add_slider(left, n, 0, 255)
        ttk.Label(left, text="Ngưỡng HSV (H 0-179, S/V 0-255)", font=("", 10, "bold")).pack(anchor="w", pady=(8, 0))
        for n in HSV_NAMES:
            self.add_slider(left, n, 0, 179 if n.startswith("H") else 255)
        ttk.Label(left, text="Morphology (0 = tắt, kích thước nhân)", font=("", 10, "bold")).pack(anchor="w", pady=(8, 0))
        self.add_slider(left, "Nhân", 0, 15)
        self.vars["Nhân"].set(5)
        ttk.Button(left, text="Nạp mặt nạ chuẩn (GT)...", command=self.load_gt).pack(anchor="w", pady=(10, 2))
        ttk.Button(left, text="Xoá GT", command=self.clear_gt).pack(anchor="w")

        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True)
        self.txt_seg = tk.Text(right, height=11)
        self.txt_seg.pack(side="bottom", fill="x", padx=4, pady=4)
        self.fig_seg, self.cv_seg = self.make_canvas(right)
        self.apply_preset()

    def add_slider(self, parent, name, lo, hi):
        var = tk.IntVar(value=lo)
        self.vars[name] = var
        row = ttk.Frame(parent)
        row.pack(fill="x")
        ttk.Label(row, text=name, width=6).pack(side="left")
        tk.Scale(row, from_=lo, to=hi, orient="horizontal", variable=var, length=190,
                 command=lambda _v: self.on_slider()).pack(side="left")

    def apply_preset(self):
        p = PRESETS[self.cb_preset.get()]
        self._loading = True
        for n, v in zip(RGB_NAMES, p["rgb"]):
            self.vars[n].set(v)
        for n, v in zip(HSV_NAMES, p["hsv"]):
            self.vars[n].set(v)
        self._loading = False
        self.run_seg()

    def on_slider(self):
        if self._loading:
            return
        self.cb_preset.set("Tùy chỉnh")
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(120, self.run_seg)

    def thresholds(self):
        return (tuple(self.vars[n].get() for n in RGB_NAMES),
                tuple(self.vars[n].get() for n in HSV_NAMES),
                self.vars["Nhân"].get())

    def load_gt(self):
        if not self.need_image():
            return
        p = filedialog.askopenfilename(title="Chọn mặt nạ chuẩn (trắng = đối tượng)",
                                       filetypes=[("Ảnh", "*.png *.jpg *.bmp"), ("Tất cả", "*.*")])
        if not p:
            return
        g = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            messagebox.showerror("Lỗi", "Không đọc được mặt nạ.")
            return
        g = cv2.resize(g, (self.img.shape[1], self.img.shape[0]), interpolation=cv2.INTER_NEAREST)
        self.gt = ((g > 127) * 255).astype(np.uint8)
        self.run_seg()

    def clear_gt(self):
        self.gt = None
        self.run_seg()

    def run_seg(self):
        self._job = None
        if self.img is None:
            return
        rgb_v, hsv_v, k = self.thresholds()
        self.masks = segment(self.img, rgb_v, hsv_v, k)
        rgb_img = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        self.fig_seg.clear()
        ax = self.fig_seg.subplots(2, 5, squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        ax[0, 0].imshow(rgb_img)
        ax[0, 0].set_title("Ảnh đầu vào", fontsize=9)
        if self.gt is not None:
            ax[1, 0].imshow(cv2.bitwise_and(rgb_img, rgb_img, mask=self.gt))
            ax[1, 0].set_title("Vùng ground truth", fontsize=9)

        self.txt_seg.delete("1.0", "end")
        hdr = f"{'Phương pháp':14s}{'Diện tích %':>12s}{'IoU vs RGB':>12s}{'IoU vs HSV':>12s}"
        if self.gt is not None:
            hdr += f"{'IoU(GT)':>9s}{'Dice':>7s}{'Prec':>7s}{'Recall':>8s}"
        self.txt_seg.insert("end", hdr + "\n")
        for c, (name, m) in enumerate(self.masks.items(), start=1):
            area = (m > 0).mean() * 100
            title = f"{name}\n{area:.1f}% diện tích"
            line = f"{name:14s}{area:12.2f}{mask_iou(m, self.masks['RGB']):12.3f}" \
                   f"{mask_iou(m, self.masks['HSV']):12.3f}"
            if self.gt is not None:
                mt = metrics(m, self.gt)
                title += f"\nIoU={mt['IoU']:.3f}"
                line += f"{mt['IoU']:9.3f}{mt['Dice']:7.3f}{mt['Precision']:7.3f}{mt['Recall']:8.3f}"
            ax[0, c].imshow(m, cmap="gray", vmin=0, vmax=255)
            ax[0, c].set_title(title, fontsize=9)
            ax[1, c].imshow(cv2.bitwise_and(rgb_img, rgb_img, mask=m))
            self.txt_seg.insert("end", line + "\n")
        if self.pre_active():
            m0 = segment(self.img_orig, rgb_v, hsv_v, k)
            self.txt_seg.insert("end", "--- Đối chiếu: KHÔNG tiền xử lý (ảnh gốc) ---\n")
            for name, m in m0.items():
                line = f"{name:14s}{(m > 0).mean() * 100:12.2f}"
                if self.gt is not None:
                    mt = metrics(m, self.gt)
                    line += f"   IoU(GT)={mt['IoU']:.3f}  Dice={mt['Dice']:.3f}"
                self.txt_seg.insert("end", line + "\n")
        self.fig_seg.tight_layout()
        self.cv_seg.draw()

    # ---------- Tab 4: so sánh trên tập ảnh
    def build_tab_batch(self):
        outer = ttk.Frame(self.nb)
        self.nb.add(outer, text="5. So sánh trên tập ảnh")
        sub = ttk.Notebook(outer)
        sub.pack(fill="both", expand=True)
        tab = ttk.Frame(sub)
        sub.add(tab, text="So sánh 4 phương pháp")
        bar = ttk.Frame(tab, padding=6)
        bar.pack(fill="x")
        ttk.Button(bar, text="Chọn tập ảnh và chạy...", command=self.run_batch).pack(side="left")
        ttk.Button(bar, text="Xuất CSV", command=self.export_batch).pack(side="left", padx=6)
        ttk.Label(bar, text="(dùng đúng ngưỡng ở tab 4 và tiền xử lý ở tab 1, áp dụng cho mọi ảnh)").pack(side="left", padx=8)
        cols = ("img", "rgb", "hsv", "and", "or", "iou")
        self.tree_b = ttk.Treeview(tab, columns=cols, show="headings")
        for c, t, w in zip(cols, ("Ảnh", "Diện tích RGB %", "Diện tích HSV %", "Diện tích AND %",
                                  "Diện tích OR %", "IoU(RGB, HSV)"), (260, 130, 130, 130, 130, 130)):
            self.tree_b.heading(c, text=t)
            self.tree_b.column(c, width=w, anchor="center")
        self.tree_b.pack(fill="both", expand=True, padx=6)
        self.fig_b, self.cv_b = self.make_canvas(tab)
        self.build_sweep(sub)

    def run_batch(self):
        paths = filedialog.askopenfilenames(
            title="Chọn nhiều ảnh", filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.tif"), ("Tất cả", "*.*")])
        if not paths:
            return
        rgb_v, hsv_v, k = self.thresholds()
        self.batch_rows = []
        self.tree_b.delete(*self.tree_b.get_children())
        for p in paths:
            img = load_resized(p)
            if img is None:
                continue
            img = preprocess(img, **self.pre_params())
            ms = segment(img, rgb_v, hsv_v, k)
            row = [os.path.basename(p)] + [(m > 0).mean() * 100 for m in ms.values()] + \
                  [mask_iou(ms["RGB"], ms["HSV"])]
            self.batch_rows.append(row)
            self.tree_b.insert("", "end", values=[row[0]] + [f"{v:.2f}" if i < 4 else f"{v:.3f}"
                                                              for i, v in enumerate(row[1:])])
        if not self.batch_rows:
            return
        mean = np.mean(np.array([r[1:] for r in self.batch_rows]), axis=0)
        self.tree_b.insert("", "end", values=["TRUNG BÌNH"] + [f"{v:.2f}" if i < 4 else f"{v:.3f}"
                                                               for i, v in enumerate(mean)])
        self.fig_b.clear()
        a = self.fig_b.subplots(1, 1)
        names = [r[0] for r in self.batch_rows]
        x = np.arange(len(names))
        for j, lb in enumerate(["RGB", "HSV", "RGB AND HSV", "RGB OR HSV"]):
            a.bar(x + j * 0.2, [r[1 + j] for r in self.batch_rows], 0.2, label=lb)
        a.set_xticks(x + 0.3)
        a.set_xticklabels(names, rotation=20, fontsize=8)
        a.set_ylabel("Diện tích phân đoạn (%)")
        a.set_title("So sánh diện tích vùng được phân đoạn của 4 phương pháp trên tập ảnh")
        a.legend()
        self.fig_b.tight_layout()
        self.cv_b.draw()

    def export_batch(self):
        if not self.batch_rows:
            messagebox.showinfo("Thông báo", "Chưa có kết quả. Hãy chạy tập ảnh trước.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not p:
            return
        with open(p, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "area_RGB_%", "area_HSV_%", "area_AND_%", "area_OR_%", "IoU_RGB_HSV"])
            w.writerows(self.batch_rows)

    # ---------- Tab 5b: quét ngưỡng trên từng ảnh, tìm ngưỡng chuẩn nhất
    def build_sweep(self, sub):
        page = ttk.Frame(sub)
        sub.add(page, text="Quét ngưỡng (ví dụ 50-100)")
        bar = ttk.Frame(page, padding=6)
        bar.pack(fill="x")
        ttk.Label(bar, text="Tham số quét:").pack(side="left")
        self.cb_sw = ttk.Combobox(bar, values=RGB_NAMES + HSV_NAMES, state="readonly", width=7)
        self.cb_sw.set("S min")
        self.cb_sw.pack(side="left", padx=4)
        self.sw_vars = {}
        for lb, dv in (("Từ", 50), ("Đến", 100), ("Bước", 10)):
            ttk.Label(bar, text=lb).pack(side="left", padx=(8, 2))
            var = tk.IntVar(value=dv)
            self.sw_vars[lb] = var
            tk.Spinbox(bar, from_=0, to=255, width=5, textvariable=var).pack(side="left")
        ttk.Button(bar, text="Quét ngưỡng trên tập ảnh...", command=self.run_sweep).pack(side="left", padx=10)
        ttk.Button(bar, text="Xuất CSV", command=self.export_sweep).pack(side="left")
        ttk.Label(page, wraplength=1200, foreground="#555", text=(
            "Giữ nguyên các ngưỡng khác ở tab 4, chỉ thay đổi tham số được chọn. Ngưỡng chuẩn nhất: nếu ảnh có mặt nạ chuẩn "
            "(images/gt/<tên ảnh>_<màu>.png) thì chọn ngưỡng có IoU cao nhất; nếu không thì chọn ngưỡng mà diện tích "
            "phân đoạn ổn định nhất (ít thay đổi nhất khi ngưỡng dịch chuyển).")).pack(fill="x", padx=8)
        self.lbl_best = ttk.Label(page, text="", font=("", 11, "bold"), foreground="#B5451B", wraplength=1200)
        self.lbl_best.pack(fill="x", padx=8, pady=4)
        self.tree_sw = ttk.Treeview(page, show="headings", height=6)
        self.tree_sw.pack(fill="x", padx=8)
        self.tree_sw.tag_configure("best", background="#FFE0B2")
        self.tree_swi = ttk.Treeview(page, show="headings", height=6)
        self.tree_swi.pack(fill="x", padx=8, pady=4)
        self.fig_sw, self.cv_sw = self.make_canvas(page)
        self.sweep_rows = []

    def find_gt(self, path, shape):
        """Tìm mặt nạ chuẩn của ảnh theo màu mẫu đang chọn: <thư mục>/gt/<tên>_<màu>.png."""
        col = {"Đỏ": "red", "Xanh lá": "green", "Xanh dương": "blue", "Vàng": "yellow"}.get(self.cb_preset.get())
        if col is None:
            return None
        d, name = os.path.dirname(path), os.path.splitext(os.path.basename(path))[0]
        for c in (os.path.join(d, "gt", f"{name}_{col}.png"), os.path.join(d, f"{name}_gt.png")):
            if os.path.exists(c):
                g = cv2.imdecode(np.fromfile(c, np.uint8), cv2.IMREAD_GRAYSCALE)
                if g is not None:
                    g = cv2.resize(g, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
                    return ((g > 127) * 255).astype(np.uint8)
        return None

    @staticmethod
    def pick_best(values, areas, ious=None):
        """Chọn chỉ số ngưỡng chuẩn nhất; nếu nhiều ngưỡng ngang nhau thì lấy ngưỡng ở giữa vùng đó (bền vững hơn).
        Có IoU: IoU lớn nhất. Không có: diện tích ổn định nhất (|dA/dt| nhỏ nhất)."""
        if ious is not None:
            iou = np.asarray(ious, float)
            cand = np.where(iou >= iou.max() - 0.002)[0]
            return int(cand[len(cand) // 2]), "IoU cao nhất"
        a = np.asarray(areas, float)
        if len(a) < 3:
            return len(a) // 2, "diện tích ổn định nhất"
        g = np.abs(np.gradient(a, np.asarray(values, float)))
        ok = a > 0.05  # bỏ các ngưỡng làm mất gần hết vùng phân đoạn
        if ok.any():
            g = np.where(ok, g, np.inf)
        fin = g[np.isfinite(g)]
        cand = np.where(g <= fin.min() + 0.1 * (fin.max() - fin.min()) + 1e-9)[0]
        return int(cand[len(cand) // 2]), "diện tích ổn định nhất"

    def run_sweep(self):
        paths = filedialog.askopenfilenames(
            title="Chọn tập ảnh để quét ngưỡng", filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.tif"), ("Tất cả", "*.*")])
        if not paths:
            return
        lo, hi, st = (self.sw_vars[k].get() for k in ("Từ", "Đến", "Bước"))
        if st <= 0 or lo > hi:
            messagebox.showerror("Lỗi", "Cần Từ <= Đến và Bước > 0.")
            return
        values = list(range(lo, hi + 1, st))
        param = self.cb_sw.get()
        rgb_v, hsv_v, k = self.thresholds()
        is_rgb = param in RGB_NAMES
        group = "RGB" if is_rgb else "HSV"
        methods = ["RGB", "HSV", "RGB AND HSV", "RGB OR HSV"]
        data = []  # mỗi ảnh: dict(name, areas[t][method], iou[t] hoặc None)
        for p in paths:
            img = load_resized(p)
            if img is None:
                continue
            img = preprocess(img, **self.pre_params())
            gt = self.find_gt(p, img.shape)
            areas, ious = [], []
            for t in values:
                rv, hv = list(rgb_v), list(hsv_v)
                (rv if is_rgb else hv)[(RGB_NAMES if is_rgb else HSV_NAMES).index(param)] = t
                ms = segment(img, tuple(rv), tuple(hv), k)
                areas.append({m: (ms[m] > 0).mean() * 100 for m in methods})
                ious.append(metrics(ms[group], gt)["IoU"] if gt is not None else None)
            data.append(dict(name=os.path.basename(p), areas=areas, iou=ious if gt is not None else None))
        if not data:
            return
        all_gt = all(d["iou"] is not None for d in data)
        mean_area = {m: [np.mean([d["areas"][j][m] for d in data]) for j in range(len(values))] for m in methods}
        mean_iou = [np.mean([d["iou"][j] for d in data]) for j in range(len(values))] if all_gt else None
        bi, crit = self.pick_best(values, mean_area[group], mean_iou)

        # bảng tổng hợp theo ngưỡng
        cols = ["t", "RGB", "HSV", "AND", "OR"] + (["iou"] if all_gt else [])
        self.tree_sw["columns"] = cols
        heads = [f"{param}", "RGB (% diện tích)", "HSV (%)", "RGB AND HSV (%)", "RGB OR HSV (%)"] + \
                ([f"IoU {group} (GT)"] if all_gt else [])
        for c, h in zip(cols, heads):
            self.tree_sw.heading(c, text=h)
            self.tree_sw.column(c, width=150, anchor="center")
        self.tree_sw.delete(*self.tree_sw.get_children())
        self.sweep_rows = []
        for j, t in enumerate(values):
            vals = [t] + [f"{mean_area[m][j]:.2f}" for m in methods] + ([f"{mean_iou[j]:.3f}"] if all_gt else [])
            self.tree_sw.insert("", "end", values=vals, tags=("best",) if j == bi else ())
        # bảng từng ảnh
        icols = ["img"] + [f"t{t}" for t in values] + ["best", "area"]
        self.tree_swi["columns"] = icols
        for c, h in zip(icols, ["Ảnh"] + [f"{param}={t} (%)" for t in values] + ["Ngưỡng chuẩn", "% tại ngưỡng chuẩn"]):
            self.tree_swi.heading(c, text=h)
            self.tree_swi.column(c, width=130 if c != "img" else 210, anchor="center")
        self.tree_swi.delete(*self.tree_swi.get_children())
        for d in data:
            pa = [a[group] for a in d["areas"]]
            b, _ = self.pick_best(values, pa, d["iou"])
            self.tree_swi.insert("", "end", values=[d["name"]] + [f"{v:.2f}" for v in pa] +
                                 [values[b], f"{pa[b]:.2f}"])
            for j, t in enumerate(values):
                row = dict(image=d["name"], param=param, threshold=t, best_for_image=int(j == b))
                row.update({f"area_{m}_%": round(d["areas"][j][m], 4) for m in methods})
                if d["iou"] is not None:
                    row["IoU"] = round(d["iou"][j], 4)
                self.sweep_rows.append(row)
        self.lbl_best.config(text=(
            f"Ngưỡng chuẩn nhất cho {param} (phương pháp {group}, tiêu chí: {crit}) = {values[bi]}  →  "
            f"diện tích phân đoạn trung bình {mean_area[group][bi]:.2f}% "
            f"(RGB {mean_area['RGB'][bi]:.2f}%, HSV {mean_area['HSV'][bi]:.2f}%, AND {mean_area['RGB AND HSV'][bi]:.2f}%, "
            f"OR {mean_area['RGB OR HSV'][bi]:.2f}%)."))
        # biểu đồ
        self.fig_sw.clear()
        ax = self.fig_sw.subplots(1, 2)
        for d in data:
            ax[0].plot(values, [a[group] for a in d["areas"]], alpha=0.45, marker=".", label=d["name"])
        ax[0].plot(values, mean_area[group], "k-", lw=2.5, label="Trung bình")
        ax[0].axvline(values[bi], color="#E76F51", ls="--", label=f"Chuẩn nhất = {values[bi]}")
        ax[0].set_title(f"Diện tích {group} (%) theo {param}, từng ảnh")
        ax[0].set_xlabel(param); ax[0].set_ylabel("% diện tích"); ax[0].legend(fontsize=7)
        for m in methods:
            ax[1].plot(values, mean_area[m], marker="o", label=m)
        ax[1].axvline(values[bi], color="#E76F51", ls="--")
        ax[1].set_title("So sánh 4 phương pháp (trung bình tập ảnh)")
        ax[1].set_xlabel(param); ax[1].legend(fontsize=8)
        self.fig_sw.tight_layout()
        self.cv_sw.draw()

    def export_sweep(self):
        if not self.sweep_rows:
            messagebox.showinfo("Thông báo", "Chưa có kết quả quét ngưỡng.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not p:
            return
        keys = []
        for r in self.sweep_rows:
            keys += [k for k in r if k not in keys]
        with open(p, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(self.sweep_rows)

    # ---------- xuất kết quả
    def export_all(self):
        if not self.need_image():
            return
        d = filedialog.askdirectory(title="Chọn thư mục lưu kết quả")
        if not d:
            return
        name = os.path.splitext(os.path.basename(self.path))[0]
        show_channels(self.img, name, d)
        cv2.imencode(".png", self.img)[1].tofile(os.path.join(d, f"{name}_tien_xu_ly.png"))
        show_histograms(self.img, name, d)
        self.fig_seg.savefig(os.path.join(d, f"{name}_phan_doan.png"), dpi=110)
        for k, m in self.masks.items():
            cv2.imencode(".png", m)[1].tofile(os.path.join(d, f"{name}_mask_{k.replace(' ', '_')}.png"))
        with open(os.path.join(d, f"{name}_thong_ke.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["kenh", "mean", "std", "min", "max"])
            for k, v in channel_statistics(self.img).items():
                w.writerow([k] + [f"{x:.6f}" for x in v])
        rgb_v, hsv_v, k = self.thresholds()
        with open(os.path.join(d, f"{name}_nguong.txt"), "w", encoding="utf-8") as fh:
            fh.write(f"RGB {dict(zip(RGB_NAMES, rgb_v))}\nHSV {dict(zip(HSV_NAMES, hsv_v))}\nMorphology kernel: {k}\nTien xu ly: {self.pre_params()}\n")
        messagebox.showinfo("Hoàn tất", f"Đã lưu kết quả vào:\n{d}")



if __name__ == "__main__":
    if "--cli" in sys.argv:
        sys.argv.remove("--cli")
        cli_main()
    else:
        App().mainloop()