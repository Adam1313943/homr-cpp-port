"""
T2／T3 的合成測資（golden 的四張圖都沒有多小節休止、也沒有「隱藏聲部」的版面，這些路徑要另外測）。
以 homr 1.0.0 的 Python 參考實作產生期望值，寫到 <輸出資料夾>/variants.json（加上 crop png），
由 tok_v1_compare --variants <輸出資料夾>/variants.json 比對。

- number：把 09a tokens 的某些小節改成全休止／rest_2m、拿掉 BarLine 等，跑 read_numbers
- crop：隨機 x／top／unit 的 crop_at（驗證 C++ 重寫的 OpenCV 5 浮點 warpAffine）
- voices：用假的 MultiStaff 版面跑 parse_staffs 的聲部組裝（_leading_signs、_measure_rests_like(clefs)）

用法：HOMR_DISABLE_KLEIDIAI=1 vendor/homr/.venv1/bin/python tests/tok/v1/number_variants.py <輸出資料夾> <golden 樣本資料夾>...
"""

import copy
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

from homr import number_recognition as nr  # noqa: E402
from homr import staff_parsing  # noqa: E402
from homr.transformer.vocabulary import EncodedSymbol  # noqa: E402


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
        }
        for s in symbols
    ]


def tokens_from_json(j) -> list[EncodedSymbol]:
    result = []
    for e in j:
        s = EncodedSymbol(e["rhythm"], e["pitch"], e["lift"], e["articulation"], e["slur"], e["position"])
        if e.get("coordinates") is not None:
            s.coordinates = np.array(e["coordinates"], dtype=np.float64)
        result.append(s)
    return result


class FakeBarLine:
    def __init__(self, center):
        self.center = center


class FakeStaff:
    def __init__(self, j):
        class P:
            def __init__(self, y):
                self.y = y

        self.grid = [P(p["y"]) for p in j["grid"]]
        self.is_grandstaff = j["is_grandstaff"]
        self.symbols = [FakeBarLine(s["center"]) for s in j["symbols"] if s["type"] == "BarLine"]


# isinstance(s, BarLine) 改成認 FakeBarLine
nr.BarLine = FakeBarLine


def run_read_numbers(out_dir, name, image_path, staff_path, symbols):
    gray = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    staff = FakeStaff(json.load(open(staff_path)))
    entry = {
        "name": name,
        "image": image_path,
        "staff": staff_path,
        "input": tokens_json(symbols),
        "png_prefix": os.path.join(out_dir, name),
        "calls": [],
    }
    lines = nr.staff_lines(staff, gray.shape[0])
    entry["staff_lines"] = {"top": lines.top, "unit": lines.unit}
    measures = nr._measures(symbols)
    swb = nr._starts_with_barline(symbols)
    barlines = [s.center[0] for s in staff.symbols]
    intervals, matches = nr.measure_intervals(gray, lines, barlines, len(measures), swb)
    entry["starts_with_barline"] = swb
    entry["intervals"] = [list(map(float, i)) for i in intervals]
    entry["matches_measures"] = matches

    orig_read = nr.NumberReader.read

    def read_hook(self, crops):
        r = orig_read(self, crops)
        kind = "time_signatures" if len(entry["calls"]) == 0 else "rests"
        for k, c in enumerate(crops):
            cv2.imwrite(f"{entry['png_prefix']}_{kind}_{k:02d}.png", c)
        entry["calls"].append(
            {
                "kind": kind,
                "count": len(crops),
                "readings": [
                    {
                        "numerator": x.numerator,
                        "denominator": x.denominator,
                        "count": x.count,
                        "probability_time_signature": float(x.probability_time_signature),
                        "probability_count": float(x.probability_count),
                    }
                    for x in r
                ],
            }
        )
        return r

    nr.NumberReader.read = read_hook
    try:
        out = nr.read_numbers(gray, symbols, staff)
    finally:
        nr.NumberReader.read = orig_read
    entry["tokens"] = tokens_json(out)
    return entry


def rest_like(symbol, rhythm):
    s = copy.copy(symbol)
    s.rhythm = rhythm
    s.pitch = s.lift = s.articulation = s.slur = "_"
    return s


def number_variants(out_dir, sample_dir, entries):
    sample = os.path.basename(sample_dir.rstrip("/"))
    i = 0
    while os.path.exists(os.path.join(sample_dir, f"08_staff_{i:02d}.png")):
        image = os.path.join(sample_dir, f"08_staff_{i:02d}.png")
        staff_path = os.path.join(sample_dir, f"08_staff_{i:02d}_transformed.json")
        staff_json = json.load(open(staff_path))
        base = json.load(open(os.path.join(sample_dir, f"09a_tromr_{i:02d}.json")))
        i += 1
        if staff_json["is_grandstaff"]:
            continue
        measures = nr._measures(tokens_from_json(base))
        # 沒有 BarLine 的 staff（matches_measures 多半為 False，靠休止符位置找小節）
        nobar_path = os.path.join(out_dir, f"{sample}_{i - 1:02d}_nobars.json")
        nobar = dict(staff_json)
        nobar["symbols"] = [s for s in staff_json["symbols"] if s["type"] != "BarLine"]
        json.dump(nobar, open(nobar_path, "w"))
        variants = {}
        for k in range(min(2, len(measures))):
            # 小節 k 的所有音符改成 rest_4（全是休止符，最長的那個被當成整小節休止）
            syms = tokens_from_json(base)
            for j in measures[k]:
                if nr._is_timed(syms[j]):
                    syms[j] = rest_like(syms[j], "rest_4")
            variants[f"allrest_m{k}"] = syms
            # 小節 k 第一個音符改成 rest_2m，其餘改 rest_8（其餘休止符會被丟掉）
            syms = tokens_from_json(base)
            first = True
            for j in measures[k]:
                if nr._is_timed(syms[j]):
                    syms[j] = rest_like(syms[j], "rest_2m" if first else "rest_8")
                    first = False
            variants[f"multirest_m{k}"] = syms
        # 每個小節都改成休止符（一次讀多個 crop）
        syms = tokens_from_json(base)
        for m in measures:
            for j in m:
                if nr._is_timed(syms[j]):
                    syms[j] = rest_like(syms[j], "rest_2")
        variants["allrests"] = syms
        for vname, syms in variants.items():
            for staff_kind, sp in (("bars", staff_path), ("nobars", nobar_path)):
                name = f"{sample}_{i - 1:02d}_{vname}_{staff_kind}"
                entries.append(run_read_numbers(out_dir, name, image, sp, copy.deepcopy(syms)))


def crop_tests(out_dir, sample_dirs, entries, count=400):
    rng = np.random.default_rng(1)
    images = []
    for d in sample_dirs:
        k = 0
        while os.path.exists(os.path.join(d, f"08_staff_{k:02d}.png")):
            images.append(os.path.join(d, f"08_staff_{k:02d}.png"))
            k += 1
    for t in range(count):
        path = images[t % len(images)]
        gray = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        unit = float(rng.uniform(3, 40))
        top = float(rng.uniform(40, 180))
        x = float(rng.uniform(-30, gray.shape[1] + 30))
        crop = nr.crop_at(gray, x, nr.StaffLines(top, unit))
        png = os.path.join(out_dir, f"crop_{t:04d}.png")
        cv2.imwrite(png, crop)
        entries.append({"kind": "crop", "name": f"crop_{t:04d}", "image": path, "x": x, "top": top, "unit": unit, "png": png,
                        "opencv": cv2.__version__})


# ---------------------------------------------------------------- voices
class VStaff:
    def __init__(self, is_grandstaff, empty=False):
        self.is_grandstaff = is_grandstaff
        self.empty = empty


class VMulti:
    def __init__(self, staffs):
        self.staffs = staffs

    def break_apart(self):
        return [VMulti([s]) for s in self.staffs]


def voice_tests(sample_dirs, entries):
    single, grand = [], []
    for d in sample_dirs:
        k = 0
        while os.path.exists(os.path.join(d, f"09b_numbers_{k:02d}.json")):
            t = json.load(open(os.path.join(d, f"09b_numbers_{k:02d}.json")))["tokens"]
            g = json.load(open(os.path.join(d, f"08_staff_{k:02d}_transformed.json")))["is_grandstaff"]
            (grand if g else single).append(t)
            k += 1
    T, F = True, False
    layouts = {
        "hidden_first_voice_later_system": [[F, F], [F], [F, F]],
        "hidden_in_first_system": [[F], [T, F], [T, F]],
        "grand_hidden": [[F, T], [F], [F, T]],
        "three_staffs": [[F, T, F], [T, F], [F, T, F]],
        "ambiguous_breaks_apart": [[F, F, F], [F, F]],
        "hidden_voice_empty": [[T, F], [F], [T, F]],
    }
    for name, layout in layouts.items():
        staffs = []
        for r, row in enumerate(layout):
            staffs.append(VMulti([VStaff(g, empty=(name == "hidden_voice_empty" and g)) for g in row]))
        calls = []

        def fake_parse(debug, i, staff, image, regions, config, page_to_input_image=None):
            pool = grand if staff.is_grandstaff else single
            tokens = [] if staff.empty else pool[(len(calls) * 3 + 1) % len(pool)]
            calls.append({"is_grandstaff": staff.is_grandstaff, "tokens": tokens})
            return tokens_from_json(tokens)

        orig_parse, orig_regions = staff_parsing.parse_staff_image, staff_parsing.StaffRegions
        staff_parsing.parse_staff_image = fake_parse
        staff_parsing.StaffRegions = lambda s: None
        try:
            voices = staff_parsing.parse_staffs(None, staffs, None, None)
        finally:
            staff_parsing.parse_staff_image = orig_parse
            staff_parsing.StaffRegions = orig_regions
        entries.append(
            {
                "kind": "voices",
                "name": "voices_" + name,
                "layouts": layout,
                "calls": calls,
                "voices": [tokens_json(v) for v in voices],
            }
        )


def main() -> None:
    out_dir = sys.argv[1]
    sample_dirs = sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    entries: list = []
    for d in sample_dirs:
        number_variants(out_dir, d, entries)
    crop_tests(out_dir, sample_dirs, entries)
    voice_tests(sample_dirs, entries)
    json.dump(entries, open(os.path.join(out_dir, "variants.json"), "w"), indent=1)
    print(len(entries), "entries")


if __name__ == "__main__":
    main()
