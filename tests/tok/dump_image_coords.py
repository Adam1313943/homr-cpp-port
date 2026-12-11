"""
tok 模組測試輔助：重跑 golden 流程（同 tools/golden_dump.py 設定），額外把 parse_staffs 回傳的
每個 symbol 的 image_coordinates 存下來（10_voices.json 沒有這個欄位，但 11_result.musicxml 的
<!-- imgpos --> 註解需要它）。輸出到 tests/tok/data/<樣本>_image_coords.json，
並檢查重跑產生的 MusicXML 與 golden 完全相同。

用法：vendor/homr/.venv/bin/python tests/tok/dump_image_coords.py <樣本名> [golden|golden_nokai]
golden_nokai 時請同時設環境變數 HOMR_DISABLE_KLEIDIAI=1（關閉 KleidiAI，與 C++ ORT 一致）。
"""
import json
import os
import sys
import tempfile

# 工作區（含 vendor/homr、models、golden、tools）：環境變數 HOMR_WORKSPACE，預設為本 repo 根目錄
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT = os.environ.get("HOMR_WORKSPACE", REPO)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import golden_dump  # noqa: E402
from homr import main as homr_main  # noqa: E402


def main() -> None:
    sample = sys.argv[1]
    golden = sys.argv[2] if len(sys.argv) > 2 else "golden"
    suffix = "" if golden == "golden" else "_" + golden.replace("golden_", "")
    out_dir = tempfile.mkdtemp(prefix="tok_" + sample + "_")
    golden_dump.OUT = out_dir
    golden_dump.install_hooks()
    captured = {}
    orig_parse = homr_main.parse_staffs

    def parse_hook(*args, **kwargs):
        r = orig_parse(*args, **kwargs)
        captured["voices"] = [
            [
                None
                if s.image_coordinates is None
                else [float(s.image_coordinates[0]), float(s.image_coordinates[1])]
                for s in v
            ]
            for v in r
        ]
        captured["types"] = sorted(
            {type(s.image_coordinates[0]).__name__ for v in r for s in v if s.image_coordinates}
        )
        return r

    homr_main.parse_staffs = parse_hook
    sys.argv = ["golden_dump", os.path.join(ROOT, "samples", sample + ".jpg"), out_dir]
    golden_dump.main()
    with open(os.path.join(out_dir, "11_result.musicxml"), "rb") as f:
        new_xml = f.read()
    with open(os.path.join(ROOT, golden, sample, "11_result.musicxml"), "rb") as f:
        gold_xml = f.read()
    print("xml identical to golden:", new_xml == gold_xml, "coordinate types:", captured["types"])
    dst = os.path.join(REPO, "tests", "tok", "data", sample + suffix + "_image_coords.json")
    with open(dst, "w") as f:
        json.dump(captured["voices"], f)
    print("written", dst, "tmp", out_dir)


if __name__ == "__main__":
    main()
