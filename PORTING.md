# homr → C++ 移植規範

目標：把 Python 的 homr **v0.7.1**（光學樂譜辨識）逐行移植成 C++20，最後連進 iOS App 離線執行。（之後已更新到 v1.0.0，見 `PORTING_V1.md`。）
**正確性定義＝跟 Python 版輸出一致**（以 golden 中間結果比對），不是「看起來合理」。

## 路徑（相對於工作區根目錄；本 repo 只含 C++ 原始碼，其餘需自行準備）

| 路徑 | 內容 |
|---|---|
| `vendor/homr/homr/` | Python 參考原始碼（https://github.com/liebharc/homr ，v0.7.1，**唯讀**） |
| `vendor/homr/.venv/bin/python` | 可跑參考版的 Python 環境（可用來寫小實驗驗證行為） |
| `golden/{tabi,chorale,melody}/` | Python 版每一步的中間結果（**唯讀**），由 golden 傾印腳本（`tools/golden_dump.py`，未包含在本 repo）產生 |
| `models/` | `segnet_fp16.onnx`、`encoder.onnx`、`decoder.onnx`、`tokenizer_*.json` |
| `src/common/` | 共用：`types.h`（`InputPredictions`）、`onnx.h`（`make_session`、`models_dir()`） |
| `src/<mod>/` | 各模組原始碼（只放 library 程式碼，**不可有 main()**） |
| `tests/<mod>/` | 各模組的測試／比對程式（有 main() 的放這裡） |
| `third_party/nlohmann/json.hpp` | JSON（nlohmann/json 3.12.0，MIT） |
| `deps/` | OpenCV 4.14.0、ONNX Runtime 1.30（未包含在本 repo） |

## golden 檔案說明（每個樣本資料夾都有）

- `00_input.jpg`：原始輸入
- `01_original_resized.png`、`01_preprocessed.png`：前處理後（resize＋CLAHE），與 mask 同尺寸
- `02_raw_<k>.png`：segnet 原始 mask（存成 0/255；程式內部是 0/1）
- `03_filtered_<k>.png`：`filter_predictions` 之後的 mask（0/255）
- `04_staff_stronger.png`：`make_lines_stronger(staff, (1,2))` 之後
- `05_single_staffs.json`：`detect_staff` + `add_notes_to_staffs` 後、分組前的 Staff 列表；`05_brace_dot.json`
- `06_multi_staffs.json`：`find_braces_brackets_and_grand_staff_lines` 後
- `07_repaired.json`：`repair_systems` 後（送進 `parse_staffs` 的就是這個）
- `08_staff_NN.png`：第 NN 次 `prepare_staff_image` 產出、送進 transformer 的影像；`08_staff_NN_transformed.json` 為對應轉換後的 Staff（含 `is_grandstaff`）
- `09_tokens_NN.json`：`Staff2Score.predict(08_staff_NN)` 的原始輸出（**尚未**做 `is_upper_or_has_no_position` 過濾）
- `10_voices.json`：`parse_staffs` 最終回傳（每個 voice 一個 token 列表，已 `_clean_up_voice`）
- `11_result.musicxml`：最終 MusicXML
- JSON 結構見 golden 傾印腳本（`staff_json`、`symbol_json`、`tokens_json`）

segnet 一律用 **fp16 模型 + CPU EP**（golden 也是這樣產生的）。

## 編譯

```
cmake -S . -B build-<mod> -G Ninja -DHOMR_MODULES=<mod>     # 只編指定模組
cmake --build build-<mod>
```
- 每個模組在 `src/<mod>/CMakeLists.txt` 定義 `add_library(homr_<mod> STATIC ...)`，連結 `homr_common`。
- 測試執行檔也寫在同一個 `src/<mod>/CMakeLists.txt`，原始碼放 `tests/<mod>/`（用 `${CMAKE_CURRENT_SOURCE_DIR}/../../tests/<mod>/xxx.cpp`）。
- 平行開發時各模組用自己的 build 目錄（`build-<mod>`）。

## 移植原則

1. **逐函式對照移植**，保留 Python 的函式名（snake_case）與檔案對應（`staff_detection.py` → `staff_detection.{h,cpp}`），註解標明對應的 Python 函式。
2. 一律 `namespace homr`。
3. numpy／OpenCV 行為要對齊：
   - Python `round()` 是**銀行家捨入**（round half to even）→ 用 `std::nearbyint`（預設模式）。
   - `int()` 是向 0 截斷；`//` 是向下取整（負數要注意）；`np.median` 偶數個取中間兩數平均。
   - Python `sorted`／`list.sort` 是**穩定排序** → 用 `std::stable_sort`。
   - `cv2.findContours` 等 OpenCV 呼叫，C++ 用同名 API，參數一致。Python 的 OpenCV 也是 4.14.0、同樣的 HAL，結果應能逐位元一致。
   - Python 物件「身分比較」（`is`、預設 `__eq__`、`in list`）→ C++ 用 `std::shared_ptr` 比指標；有自訂 `__eq__` 的照它的語意。
4. 浮點運算順序盡量照原樣（例如先加總再除），以減少與 golden 的誤差。
5. 不需要移植：debug 影像輸出（`Debug` 類別可以做成空殼）、title 偵測、PDF、cache、relieur（多頁合併）、staff position 存讀、CUDA/ROCm 選項。
6. 每個模組完成後，**三個樣本（tabi、chorale、melody）都要跑比對程式**，回報：完全一致的項目、有差異的項目＋差異大小＋原因分析。浮點欄位用合理容差（例如 1e-3 相對誤差），整數／字串／token 必須完全一致。
