"""
以 homr 1.0.0（617 權重）重跑 Staff2Score.predict，關閉 ORT 的 KleidiAI 核心（與 C++ 的 ORT 靜態庫一致），
輸出 09_tokens_NN.json 到另一個資料夾，供 tok_v1_compare --tokens-dir 比對 transformer。
golden_v1 產生時沒有關 KleidiAI，decoder 的浮點差異會讓 attention 座標差到數個像素、偶爾分岔出不同 token。

用法：HOMR_DISABLE_KLEIDIAI=1 vendor/homr/.venv1/bin/python tests/tok/v1/py_tokens_nokai.py <golden 樣本資料夾> <輸出資料夾>
"""

import glob
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

if os.environ.get("HOMR_DISABLE_KLEIDIAI") == "1":
    _OrigSession = ort.InferenceSession

    def _session(path, sess_options=None, *a, **kw):
        so = sess_options or ort.SessionOptions()
        so.add_session_config_entry("mlas.disable_kleidiai", "1")
        return _OrigSession(path, so, *a, **kw)

    ort.InferenceSession = _session

import homr.onnx_providers as onnx_providers  # noqa: E402

onnx_providers.coreml_available = lambda: False
onnx_providers.cuda_available = lambda: False
onnx_providers.rocm_available = lambda: False

from homr.transformer.configs import Config  # noqa: E402
from homr.transformer.staff2score import Staff2Score  # noqa: E402


def tokens_json(symbols) -> list:
    return [
        {
            "rhythm": s.rhythm,
            "pitch": s.pitch,
            "lift": s.lift,
            "articulation": s.articulation,
            "slur": s.slur,
            "position": s.position,
            "coordinates": None
            if s.coordinates is None
            else [float(v) for v in np.asarray(s.coordinates, dtype=np.float64).reshape(-1)],
            "image_coordinates": None,
        }
        for s in symbols
    ]


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    config = Config()
    config.use_gpu_inference = False
    model = Staff2Score(config)
    for png in sorted(glob.glob(os.path.join(src, "08_staff_??.png"))):
        nn = os.path.basename(png)[len("08_staff_") : len("08_staff_") + 2]
        image = cv2.imread(png, cv2.IMREAD_UNCHANGED)
        with open(os.path.join(dst, f"09_tokens_{nn}.json"), "w") as f:
            json.dump(tokens_json(model.predict(image)), f, indent=1)


if __name__ == "__main__":
    main()
