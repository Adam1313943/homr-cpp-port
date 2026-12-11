"""
產生 staff_relations 水平拼接（join_pieces_with_model）的合成測資：golden 的樣本都沒有水平配對，
所以把 05_single_staffs 中的部分譜表從中間切成兩段（中間留空隙），再用 Python homr 1.0.0 跑一次。

用法（OpenCV 版本須與 C++ 相同才會位元一致，用 4.14 的 .venv）：
  vendor/homr/.venv/bin/python tests/geom/make_pieces_case.py golden_v1/tabi <輸出資料夾>
輸出：input_staffs.json、pieces.json（pairs/features/probabilities）、crops.npy、joined.json
"""

import json
import os
import sys

import cv2
import numpy as np

from homr import staff_relations as sr
from homr.model import InputPredictions, Staff, StaffPoint


def mask(path: str) -> np.ndarray:
    return (cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)


def staff_from_json(d: dict) -> Staff:
    return Staff([StaffPoint(p["x"], p["y"], p["angle"]) for p in d["grid"]])


def staff_json(s: Staff) -> dict:
    return {
        "min_x": float(s.min_x),
        "max_x": float(s.max_x),
        "min_y": float(s.min_y),
        "max_y": float(s.max_y),
        "average_unit_size": float(s.average_unit_size),
        "grid": [{"x": float(p.x), "y": [float(v) for v in p.y], "angle": float(p.angle)} for p in s.grid],
    }


def main() -> None:
    golden, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    g = lambda name: os.path.join(golden, name)  # noqa: E731
    preds = InputPredictions(
        original=cv2.imread(g("01_original_resized.png")),
        preprocessed=cv2.imread(g("01_preprocessed.png"), cv2.IMREAD_GRAYSCALE),
        notehead=mask(g("03_filtered_notehead.png")),
        symbols=mask(g("03_filtered_symbols.png")),
        staff=mask(g("04_staff_stronger.png")),
        clefs_keys=mask(g("03_filtered_clefs_keys.png")),
        stems_rest=mask(g("03_filtered_stems_rest.png")),
    )
    staffs = [staff_from_json(d) for d in json.load(open(g("05_single_staffs.json")))]
    # 切開：第 0 個留 3 unit 空隙、第 2 個留 12 unit 空隙、最後一個切三段
    result = []
    for k, s in enumerate(staffs):
        cuts = {0: [(0.5, 3)], 2: [(0.4, 12)], len(staffs) - 1: [(0.3, 2), (0.7, 6)]}.get(k)
        if not cuts:
            result.append(s)
            continue
        pieces = []
        start = s.min_x
        for frac, gap in cuts:
            mid = s.min_x + frac * (s.max_x - s.min_x)
            half = gap * s.average_unit_size / 2
            pieces.append([p for p in s.grid if start <= p.x < mid - half])
            start = mid + half
        pieces.append([p for p in s.grid if p.x >= start])
        result.extend(Staff(p) for p in pieces if len(p) > 0)
    staffs = result
    json.dump([staff_json(s) for s in staffs], open(os.path.join(out, "input_staffs.json"), "w"))

    pairs = sr.horizontal_pairs(staffs)
    unit = float(np.median([s.average_unit_size for s in staffs]))
    page, scale = sr.page_channels(preds, unit)
    crops, feats = sr.horizontal_inputs(page, scale, staffs, pairs)
    probs = sr.get_model(sr.horizontal_model_path).predict(crops, feats)
    joined = sr.join_staff_pieces(staffs, pairs, probs)
    np.save(os.path.join(out, "crops.npy"), crops)
    json.dump(
        {
            "pairs": [list(map(int, p)) for p in pairs],
            "features": feats.tolist(),
            "probabilities": np.asarray(probs).tolist(),
        },
        open(os.path.join(out, "pieces.json"), "w"),
    )
    json.dump([staff_json(s) for s in joined], open(os.path.join(out, "joined.json"), "w"))
    print(len(staffs), "staffs,", len(pairs), "pairs,", len(joined), "joined")


if __name__ == "__main__":
    main()
