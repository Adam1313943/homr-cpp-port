"""
seg 比對用：以 Python homr 產生中間結果（JPEG 解碼、autocrop、PIL resize、segnet fp16 logits）。
用法：vendor/homr/.venv/bin/python tests/seg/py_ref.py <輸出目錄> [樣本...]
"""
import os
import sys

import cv2
import numpy as np

# 工作區（含 vendor/homr、models、golden、tools）：環境變數 HOMR_WORKSPACE，預設為本 repo 根目錄
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.environ.get("HOMR_WORKSPACE", REPO)
sys.path.insert(0, os.path.join(ROOT, "vendor", "homr"))

from homr import color_adjust  # noqa: E402
from homr.autocrop import autocrop_with_offset  # noqa: E402
from homr.resize import resize_image  # noqa: E402
import onnxruntime as ort  # noqa: E402
from homr.segmentation.inference_segnet import extract_patch  # noqa: E402

out_root = sys.argv[1]
samples = sys.argv[2:] or ["tabi", "chorale", "melody"]
sess = ort.InferenceSession(os.path.join(ROOT, "models", "segnet_fp16.onnx"))
for s in samples:
    od = os.path.join(out_root, s)
    os.makedirs(od, exist_ok=True)
    img = cv2.imread(os.path.join(ROOT, "golden", s, "00_input.jpg"))
    cv2.imwrite(os.path.join(od, "py_decoded.png"), img)
    crop, tl = autocrop_with_offset(img)
    print(s, "crop top_left", tl, crop.shape)
    cv2.imwrite(os.path.join(od, "py_autocrop.png"), crop)
    res = resize_image(crop)
    cv2.imwrite(os.path.join(od, "py_resized.png"), res)
    pre = color_adjust.apply_clahe(res)
    # 與 inference() 相同的切塊與 batch（batch_size=8, step=320, win=320），存 fp16 logits
    image = np.transpose(cv2.cvtColor(pre, cv2.COLOR_GRAY2BGR), (2, 0, 1)).astype(np.float32)
    c, h, w = image.shape
    outs, batch = [], []
    for y_loop in range(0, max(h, 320), 320):
        y = min(y_loop, h - 320)
        for x_loop in range(0, max(w, 320), 320):
            x = min(x_loop, w - 320)
            batch.append(extract_patch(image, y, x, 320))
            if len(batch) == 8:
                outs.append(sess.run(None, {"input": np.stack(batch).astype(np.float16)})[0])
                batch.clear()
    if batch:
        outs.append(sess.run(None, {"input": np.stack(batch).astype(np.float16)})[0])
    logits = np.concatenate(outs, axis=0)
    logits.tofile(os.path.join(od, "py_logits.f16"))
    print(s, "logits", logits.shape, logits.dtype)

# ---- 合成樣本：把樂譜放在有色「桌面」上（含旋轉、陰影），測 autocrop 真正裁切的路徑 ----
rng = np.random.default_rng(1234)
base = cv2.imread(os.path.join(ROOT, "golden", "tabi", "00_input.jpg"))
synth = [
    # (畫布寬, 畫布高, 桌面 BGR, 旋轉角度, 縮放)
    (1900, 2000, (40, 70, 120), 0.0, 1.0),
    (2000, 2100, (90, 60, 30), 4.0, 1.0),
    (1400, 1450, (30, 30, 30), -3.0, 0.75),
    (1000, 1050, (60, 110, 160), 7.0, 0.5),
]
for i, (cw, ch, color, angle, scale) in enumerate(synth):
    od = os.path.join(out_root, f"synth_{i}")
    os.makedirs(od, exist_ok=True)
    canvas = np.zeros((ch, cw, 3), np.uint8)
    canvas[:] = color
    canvas = (canvas.astype(np.int16) + rng.integers(-40, 41, canvas.shape)).clip(0, 255).astype(np.uint8)
    page = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ph, pw = page.shape[:2]
    full = np.zeros_like(canvas)
    off_x, off_y = (cw - pw) // 2, (ch - ph) // 2
    full[off_y : off_y + ph, off_x : off_x + pw] = page
    mask = np.zeros((ch, cw), np.uint8)
    mask[off_y : off_y + ph, off_x : off_x + pw] = 255
    full = cv2.warpAffine(full, cv2.getRotationMatrix2D((cw / 2, ch / 2), angle, 1.0), (cw, ch))
    mask = cv2.warpAffine(mask, cv2.getRotationMatrix2D((cw / 2, ch / 2), angle, 1.0), (cw, ch))
    img = np.where(mask[..., None] > 127, full, canvas)
    # 漸層陰影
    shade = np.linspace(1.0, 0.75, cw, dtype=np.float32)[None, :, None]
    img = (img.astype(np.float32) * shade).astype(np.uint8)
    cv2.imwrite(os.path.join(od, "input.png"), img)
    crop, tl = autocrop_with_offset(img)
    cv2.imwrite(os.path.join(od, "py_autocrop.png"), crop)
    res = resize_image(crop)
    cv2.imwrite(os.path.join(od, "py_resized.png"), res)
    cv2.imwrite(os.path.join(od, "py_clahe.png"), color_adjust.apply_clahe(res))
    with open(os.path.join(od, "offset.txt"), "w") as f:
        f.write(f"{tl[0]} {tl[1]}\n")
    print(f"synth_{i}", img.shape, "crop", crop.shape, "top_left", tl)

# ---- 雜訊過濾：在 staff mask 上加入高雜訊區塊，測 create_noise_grid 實際產生遮罩的路徑 ----
from homr.debug import Debug  # noqa: E402
from homr.noise_filtering import create_noise_grid  # noqa: E402

staff = (cv2.imread(os.path.join(ROOT, "golden", "tabi", "02_raw_staff.png"), 0) > 0).astype(np.uint8)
for i, (y0, y1, x0, x1, p) in enumerate([(200, 700, 300, 900, 0.5), (1000, 1500, 0, 1920, 0.3), (0, 300, 0, 300, 0.15)]):
    od = os.path.join(out_root, f"noise_{i}")
    os.makedirs(od, exist_ok=True)
    s = staff.copy()
    s[y0:y1, x0:x1] = (rng.random((y1 - y0, x1 - x0)) < p).astype(np.uint8)
    cv2.imwrite(os.path.join(od, "staff.png"), s * 255)
    mask = create_noise_grid(255 * s, Debug(np.zeros((10, 10, 3), np.uint8), "x.jpg", False))
    if mask is None:
        mask = np.zeros((1, 1), np.uint8)  # 代表 None
    cv2.imwrite(os.path.join(od, "py_mask.png"), mask)
    print(f"noise_{i}", "mask None" if mask.shape == (1, 1) else f"masked px {np.count_nonzero(mask == 0)}")
