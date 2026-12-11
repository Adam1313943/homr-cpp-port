# homr C++ 移植：從 v0.7.1 更新到 v1.0.0

先讀 `PORTING.md`。那裡的移植原則（逐函式對照、銀行家捨入、穩定排序、namespace homr）**全部沿用**。這份文件只寫 1.0.0 的差異。

**正確性定義不變**：輸出要和 Python homr **v1.0.0** 一致，以 `golden_v1/` 比對。

## 0. 為什麼要更新

- **程式碼授權**：1.0.0 起，`homr/` 目錄附有閉源 App 例外（homr app permission，本 repo 的 `LICENSE_EXCEPTION.md`）。
- **權重授權**：617 版 transformer 權重的訓練資料不含不可商用的 PrIMuS（`LICENSE_WEIGHTS.md`）。
- 因此 C++ 移植要對齊 1.0.0 的程式，並改用 1.0.0 的權重。

## 1. 路徑與環境（相對於工作區根目錄；除 C++ 原始碼外都不在本 repo）

| 路徑 | 內容 |
|---|---|
| `vendor/homr/` | homr 原始碼，checkout 到 `v1.0.0`（a48efea）。**唯讀** |
| `vendor/homr/.venv1/bin/python` | 1.0.0 參考環境：Python 3.12，`uv pip install -e ".[cpu]"`。onnxruntime 1.32.0、opencv-python-headless 5.1.0.95、numpy 2.5.5 |
| `vendor/homr/homr/{transformer,staff_relations,number_recognition}/*.onnx` | homr 1.0.0 的模型檔（`homr --init` 下載） |
| `models_v1/` | 1.0.0 全部模型（見 §2），**不放進 repo** |
| `golden_v1/{tabi,chorale,melody}/` | 1.0.0 每一步的中間結果，由 golden 傾印腳本 `tools/golden_dump_v1.py`（未包含在本 repo）產生（見 §3） |
| `beauty_raw2`（另放） | 一張手機實拍、有版權的鋼琴譜照片產生的 golden，**不公開** |

注意事項：
- **舊環境已經不能重現 0.7.1**：舊的 `vendor/homr/.venv` 是 editable 安裝，會跟著 submodule 的 checkout 走，所以現在跑的是 **1.0.0 的程式碼**。若要重跑 0.7.1，做法是：
  1. `git -C vendor/homr archive v0.7.1 homr | tar -x -C <暫存資料夾>`
  2. 把 509 版 onnx 連結進去
  3. 用 `PYTHONPATH=<暫存資料夾> vendor/homr/.venv1/bin/python tools/golden_dump.py ...`
- **C++ 指向新模型**：C++ 端用 `HOMR_MODELS_DIR=<工作區>/models_v1`，不用改程式。`models_dir()` 會先讀這個環境變數。

## 2. 模型（`models_v1/`）

| 檔案 | 來源（homr 1.0.0 套件內原檔名） | 輸入 | 輸出 |
|---|---|---|---|
| `segnet_fp16.onnx` | `segmentation/segnet_308-3296ccd…_fp16.onnx` | 不變 | 不變。**與 `models/segnet_fp16.onnx` 位元相同**（md5 db5f90d0…） |
| `encoder.onnx` | `transformer/encoder_pytorch_model_617-b37c78a….onnx` | `input [1,1,256,1280]` | `output [1,1280,512]`（形狀與 509 版相同） |
| `decoder.onnx` | `transformer/decoder_pytorch_model_617-b37c78a….onnx` | 與 509 版相同（rhythms/pitchs/lifts/articulations/slurs/context/cache_len/cache_in0..31） | `out_rhythms 278→285`、`out_articulations 89→96`、`out_slurs 5→17`；其他（pitch 72、lift 7、position 5、attention、cache）不變 |
| `staff_relations.onnx` | `staff_relations/staff_relations_pdmx2-cc40992….onnx` | `crop [B,5,96,96]` float32 | `logits [B,3]`（separate / same system / grand staff） |
| `staff_pieces.onnx` | `staff_relations/staff_pieces_h1-165e413….onnx` | `crop [B,5,40,192]`、`features [B,5]` | `logits [B,2]`（index 1 = 同一行譜的兩段） |
| `numbers.onnx` | `number_recognition/numbers_v1.onnx` | `crops [B,1,80,48]` float32 = 灰階 /255 | `numerator [B,2,11]`、`denominator [B,7]`、`count [B,3,11]`（logits） |
| `tokenizer_{rhythm,pitch,lift,note}.json` | `homr/transformer/tokenizer_*.json`（repo 內追蹤的檔案） | — | — |
| `vocabulary_v1.json` | 由 `homr.transformer.vocabulary.Vocabulary()` 傾印出 6 個分支的 token→id | — | — |

### tokenizer 檔與詞彙表

- **`models/tokenizer_*.json` 的來源**：它們是 `vendor/homr/homr/transformer/tokenizer_*.json` 的原樣複本。
- **1.0.0 沒有改這些檔案**：它們和 1.0.0 的版本位元相同，最後一次修改是 homr 的 684dfba。
- **它們是舊格式的殘留**：rhythm 只有 93 個 token，與模型實際的 285 不符。Python 只在 `Staff2Score.__init__` 檢查 rhythm 那個檔案存不存在；**C++ 完全沒用到**，C++ 的詞彙表是 `tok/vocabulary.cpp` 用程式建出來的。
- App 仍會打包它們，所以照樣複製。
- **1.0.0 真正的詞彙表變更**請看 `models_v1/vocabulary_v1.json`。產生方式：

  ```
  vendor/homr/.venv1/bin/python -c "import json;from homr.transformer.vocabulary import Vocabulary as V;v=V();json.dump({k:getattr(v,k) for k in ['rhythm','pitch','lift','position','articulation','slur']},open('models_v1/vocabulary_v1.json','w'),indent=1)"
  ```

  - 和 0.7.1 比對過：**所有舊 token 的 id 都沒變，新 token 都加在尾端**。
  - rhythm 新增 7 個：`clef_G2_8vb`、`clef_G2_8va`、`clef_F4_8vb`、`clef_F4_8va`、`octaveShift_8va`、`octaveShift_8vb`、`octaveShiftStop`。
  - articulation 新增 7 個組合，例如 `accent_accentStrong_tremolo`。
  - slur 新增 12 個：`beamStart`、`beamStart_slurStart_slurStop`、`beamStart_slurStart`、`beamStart_slurStop`，以及 `beamContinue…` 和 `beamStop…` 的同樣組合。

## 3. golden_v1 檔案說明

產生方式：

```
vendor/homr/.venv1/bin/python tools/golden_dump_v1.py golden/<s>/00_input.jpg golden_v1/<s>
```

- 舊版工具 `tools/golden_dump.py` 保留不動（0.7.1 用）。
- segnet 一律走 fp16 + CPU EP。
- `HOMR_DISABLE_KLEIDIAI=1` 的用法和舊工具相同。這次產生 golden_v1 時**沒有**設這個變數；如果 C++ 和 golden 的 ORT 結果有最後一位的差異，可以設了再重產比對。

**和 CLI 的一致性**：直接執行 homr 1.0.0 的 `homr --no-title`（預設參數），tabi、chorale、melody、beauty_raw2 四張的 MusicXML 和 `11_result.musicxml` **逐位元組一致**。

**01–04 在 0.7.1 與 1.0.0 間位元相同**，所以 seg 模組不用動。

| 檔案 | 內容 | 與 0.7.1 golden 的差別 |
|---|---|---|
| `00`–`04` | 同 PORTING.md | 三個樣本都和 `golden/` 位元相同 |
| `05_single_staffs.json` | `group_staffs` 的輸入：`detect_staff` → `add_bar_lines_to_staffs` → `add_notes_to_staffs` 之後 | symbols 多了 **BarLine**；其餘（grid、音符）與 0.7.1 相同 |
| `05a_pieces.json`、`05a_pieces_crops.npy` | `join_pieces_with_model`：水平配對 `pairs`、`features [N,5]`、`probabilities [N,2]`、crop `[N,5,40,192]` | 新增。三個樣本與 beauty 都沒有水平配對（pairs 為空，npy 不存在） |
| `05b_joined_staffs.json` | 水平拼接後的 Staff 列表 | 新增 |
| `06a_page_ch{0..4}.png`、`06a_page.json` | `page_channels`：5 個通道（255-gray、staff、symbols、stems_rest、clefs_keys），INTER_AREA 縮放後的 uint8；另存 `unit_size`、`scale` | 新增。程式內部是 uint8/255 的 float32 |
| `06b_relation_crops.npy`、`06b_relations.json` | `page_inputs` 的 crop `[N,5,96,96]` float32、`pairs`、`probabilities [N,3]`、`best`、`grand_staff_pairs` | 新增（取代 `05_brace_dot.json`） |
| `06_multi_staffs.json` | `staff_relations.group_staffs` 的結果 | MultiStaff 多了 `certain` |
| `07_repaired.json` | `repair_systems` 之後 | 多了 `certain` |
| `08_staff_NN.png`、`08_staff_NN_transformed.json` | 同前 | **transformed Staff 的座標系改變**：現在是 staff 影像（transformer 輸入）座標，見 §4 的 staff_parsing.py |
| `09_tokens_NN.json` | `Staff2Score.predict` 原始輸出 | 換了 617 權重，token 不同 |
| `09a_tromr_NN.json` | `parse_staff_tromr` 輸出（`read_numbers` 的輸入） | 新增 |
| `09b_numbers_NN.json`、`09b_numbers_NN_{time_signatures,rests}_KK.png` | `read_numbers`：`staff_lines`（top、unit）、每次 `NumberReader.read` 的 crop（48×80 uint8）與 readings，以及輸出 tokens | 新增 |
| `10_voices.json` | `parse_staffs` 最終結果 | 每個 token 多了 `image_coordinates`（writer 的 `<!-- imgpos -->` 需要） |
| `10a_xml_P<n>_chords.json`、`10a_xml_P<n>_layout.json` | `PartBuilder.__init__`：`group_into_chords` 的結果（start 用 "num/den"）與 `division_and_measure_lengths` | 新增 |
| `10a_xml_P<n>_0_build.json` … `_6_mark_tuplets.json` | music_xml 中間模型：build 之後與每個 pass 之後；dataclass 序列化，每個 dataclass 物件帶 `_type` 欄位 | 新增 |
| `10b_xml_parts_final.json` | `shorten_measure_rests_in_pickup` 之後的所有 parts（= writer 的輸入） | 新增 |
| `11_result.musicxml` | 最終輸出 | 新產生器 |

三個樣本在 0.7.1 與 1.0.0 的分組結果相同：
- tabi：4 個大譜表
- chorale：2 個 4 行系統，`certain=True`
- melody：2 個單行

## 4. 逐檔改動與 C++ 對應

依據：`git -C vendor/homr diff v0.7.1 v1.0.0 -- homr/`（35 檔，+3142/−2109）。

標記說明：
- 「行為不變」＝ 重構或效能優化，C++ 可以不改（選擇性跟進）
- 「不移植」＝ PORTING.md 第 5 點範圍外的功能

### 4.1 幾何／分組（geom）

| Python | 改動 | C++ |
|---|---|---|
| `main.py` | ① `detect_staffs_in_image` 拆成 `detect_single_staffs`（偵測、`add_bar_lines_to_staffs`、`add_notes`）和 `group_staffs`：`join_pieces_with_model` → `page_inputs` → `get_model().predict` → `staff_relations.group_staffs`。② 刪除 brace_dot。③ 新增 `NoStaffDetectedError`。④ `process_image`／`run_homr` 加 `inherited_times`（多頁），並允許跳過空白頁 | `geom/detect_staffs.{h,cpp}` 改流程；`pipeline/pipeline.cpp` 的錯誤型別已有 `NoStaffDetectedError`。多頁屬於 relieur，不移植（C++ 的 `merge_pages` 另有作法） |
| `brace_dot_detection.py` | **整檔刪除**，由 staff_relations 取代 | **刪除** `geom/brace_dot_detection.{h,cpp}`；同時清掉 `detect_staffs.{h,cpp}` 的 `brace_dot` 欄位與呼叫、`tests/geom/geom_compare.cpp` 的 05_brace_dot 比對、CMake 來源 |
| `staff_relations.py` | **新增**（412 行）。①垂直：`vertical_pairs`（依 min_y 排序，取水平重疊超過 30% 的下一個 staff）、`page_channels`、`_rows`／`pair_crop`（沿五線內插的 remap crop 96×96）、`StaffRelationModel`（softmax）、`_select_grand_staffs`、`_merge_grand_staff`、`group_staffs`（union-find、certain）。②水平：`horizontal_pairs`／`is_same_row`／`_center_at`（`np.polyfit` 外插）、`horizontal_crop`（40×192）、`horizontal_pair_features`、`join_pieces`、`join_staff_pieces` | **新增** `geom/staff_relations.{h,cpp}`。ONNX 用 `make_session`（CPU EP） |
| `bar_line_detection.py` | 新增 `add_bar_lines_to_staffs`：小節線上下涵蓋 staff 的頂線與底線（容差 0.5 unit）時，在**每個**符合的 staff 加一個 `BarLine(box,(x, 中線 y))` | C++ 的 `detect_bar_lines` 在 `geom/note_detection.cpp`。建議新增 `geom/bar_line_detection.{h,cpp}` 放這個新函式 |
| `staff_detection.py` | ① `_StaffDraft`：合併時延後建立 RawStaff（效能；最後用相同的 lines／anchors 建 RawStaff，**行為應不變，要用 05 驗證**）。② `StaffLineSegment.merge` 用 set 去重（行為不變）。③ 刪除 `RawStaff.y_range`、`_extrapolate_missing_staff_line`（0.7.1 就沒有呼叫點，C++ 也沒有）。④ `find_staff_anchors` 用 TouchFilter 預篩（行為不變）。⑤ **`filter_neighbor_page` 新增 `_left_page`**：兩頁並排時只保留左頁（行為改變）。⑥ `find_horizontal_lines` 改用 `count_nonzero`（行為不變）。⑦ **`find_staffs_without_clef` 先排除和既有 raw_staffs 重疊的五線組**（行為改變） | `geom/staff_detection.cpp`：⑤ 在 :641 附近，⑦ 在 :813 附近；其餘選做 |
| `model.py` | ① 刪除：`Note.circle_of_fifth`、`StaffPoint.to_bounding_box`、`Staff.y_distance_to`／`get_bar_lines`／`get_clefs`／`get_number_of_notes`／`get_all_except_notes`、`MultiStaff` 的 grandstaff／brace 相關方法（`create_grandstaffs` 等）。② `BarLine(box, center=None)`，`copy()` 要保留 center。③ `MultiStaff(..., certain=False)`；`merge`／`break_apart` **不帶** certain（會回到 False）。④ `get_at`、`transform_coordinates` 沒改 | `geom/model.{h,cpp}` |
| `bounding_boxes.py` | 新增 `TouchFilter`、`UnionFind`；`merge_overlaying_bounding_boxes` 改用預篩加 union-find（**行為不變**：候選一定包含真正重疊者，走訪順序相同）。刪除 `to_bounding_box`、舊的分組函式 | 選做提速。`AngledBoundingBox::to_bounding_box` 只剩 brace_dot 在用，可刪 |
| `note_detection.py` | `combine_noteheads_with_stems` 用 TouchFilter（行為不變） | 不用改 |
| `find_peaks.py` | 先 `tolist()` 再比較（行為不變） | 不用改 |
| `constants.py` | 只刪除 brace／grandstaff 常數，沒有改任何數值 | `geom/constants.h` 刪除對應常數 |
| `system_repair.py` | `_repair_systems`：`certain` 的系統不拆；`_convert_to_layout` 保留 certain；`_ensure_same_number_of_staffs`：任一 row 是 certain 時不做 `_regroup_by_pattern` | `geom/system_repair.cpp`：:194、:404、:440 附近 |
| `staff_regions.py` | 參數從 y 改成 Staff，並只考慮**水平重疊**的 staff（行為改變：多欄排版時） | `geom/staff_regions.h` 改存 StaffPtr |
| `staff_parsing.py` | ① `_calculate_region` 改傳 staff。② **`prepare_staff_image` 回傳的 staff 現在是 staff 影像座標**：`dewarp_point` → 減 `top_left` → 乘 `scale_x`／`scale_y` → 加 `canvas_y_offset`；0.7.1 是 step1 裁切後的座標。③ `parse_staff_image` 在 tromr 之後呼叫 `read_numbers(staff_image, result, transformed_staff)`。④ 新增 `_leading_signs`；`_measure_rests_like` 加 `clefs` 參數，開頭補上隱藏聲部的譜號和顯示聲部的調號、拍號；`parse_staffs` 找隱藏聲部的 clefs | ①② 改 `geom/staff_parsing.cpp`（`StaffDewarping::dewarp_point` 已存在）；③ 改 `pipeline/pipeline.cpp`；④ 改 `tok/staff_parsing_tokens.cpp`（`measure_rests_like`、`assemble_voices`） |
| `staff_dewarping.py` | 刪除沒用到的 `_triangle_area` | 不用改 |
| `debug.py`、`title_detection.py`、`relieur.py`、`onnx_providers.py`、`segmentation/inference_segnet.py`、`transformer/encoder_inference.py` | debug、OCR、多頁合併、CUDA／ROCm 相關 | 不移植／不用改 |
| `transformer/configs.py` | 模型名稱從 509 改成 617；刪除 `to_json_string` | 換模型檔即可（C++ 用固定檔名） |

### 4.2 數字辨識（number_recognition.py，新增 415 行）

- **流程**：`read_numbers(gray, symbols, staff)` 分兩部分：
  - **拍號**：對每個 `timeSignature/<d>`，用 `crop_at` 在 token 的 x 裁圖：`warpAffine`，縮放 `8/unit`；縮小時用 INTER_AREA、放大時用 INTER_LINEAR，邊界填 255。讀到分子與分母（分母必須是 2、4、8、16），而且 p ≥ 0.6，就把 rhythm 改成 `timeSignature<n>/<d>`。
  - **多小節休止**：非大譜表才做。
    1. 用 `_measures` 和 `_staff_extent`（Otsu 二值化，加 `MORPH_CLOSE`）配合 staff 上的 BarLine x，算出各小節的區間。
    2. 找出整小節休止（`_full_measure_rest`）。
    3. 在小節中央裁圖讀 count：1 變成 `measureRest`，N 變成 `rest_Nm`，同小節其他休止符丟掉。
- **前後處理**：
  - crop 是 uint8；輸入是 `[B,1,80,48]`，值為 crop/255。
  - logits 做 softmax（在最後一軸）。
  - `decode_digits`：數字靠右對齊，類別 0 是空格，數字 = 類別 − 1；中間不能有空格，第一位不能是 0；機率 = 各槽最大值的乘積。
  - 分母查表 `[0,1,2,4,8,16,32]`。
- **依賴**：
  - 需要 `staff.grid` 的 y、staff 上的 BarLine x（座標要是 staff 影像座標，所以依賴 §4.1 staff_parsing ②）、`is_grandstaff`。
  - 需要 `EncodedSymbol.get_duration().fraction`。
- **C++ 放哪裡**：`tok` 模組沒有連結 `geom`。建議新增 `tok/number_recognition.{h,cpp}`，介面只吃小結構，例如 `NumberStaff{ std::vector<std::vector<double>> grid_y; std::vector<double> barline_x; bool is_grandstaff; }`，由 pipeline 從 Staff 轉過來。這樣不需要動頂層 CMake。
- **golden**：`09b_*`（輸入用 `08_staff_NN.png`、`08_staff_NN_transformed.json`、`09a_tromr_NN.json`）。

### 4.3 詞彙表（transformer/vocabulary.py → `tok/vocabulary.{h,cpp}`）

- 新常數：`MULTIREST="rest_2m"`、`OCTAVE_CLEFS`、`OCTAVE_SHIFTS`、`OCTAVE_SHIFT_STOP`、`SLURS`、`BEAMS`。
- 新函式：`octaves_of_clef`、`octaves_of_shift`、`transpose_octaves`（只處理長度 2、第二字元是數字的音高）、`split_slur_and_beam`。`is_beamable` 只有訓練用，可不移植。
- `build_rhythm`、`build_articulation`、`build_slur`：依 §2 的順序追加到尾端。驗收用 `models_v1/vocabulary_v1.json` 逐項比對 id。
- `has_rhythm_symbol_a_position` 加上 `"octaveShift"` 前綴（`octaveShiftStop` 也會符合）。
- `remove_tuplet`：`rest_Nm` 直接回傳原物件。0.7.1 會把 `rest_3m` 誤當三連音。
- `is_control_symbol` 在 Python 已刪除，C++ 可以保留。
- **對 tok 其他部分的影響**：
  - decoder 的 logits 長度由模型決定，`decoder_inference`／`staff2score`／`staff_parsing_tromr`／`triplet_restoration` 的 Python 都**沒有改**。
  - 新的 slur 值（例如 `beamStart_slurStop`）會流進舊 `music_xml_generator.cpp` 的 slur 字串比對。舊產生器會整個被換掉（§4.4），所以不用修。

### 4.4 MusicXML 產生器（music_xml_generator.py 改寫成 `homr/music_xml/`）

`music_xml_generator.py` 從 1262 行縮成約 150 行。只留頂層的 `generate_xml`、`build_work`／`identification`／`defaults`／`part_list`（這幾個和舊版逐字相同）和 `last_time_signatures`，其他全部搬到子模組，而且是重寫。

流程：

```
voices → generate_xml
  → 每個 part：m.Part(id, has_two_staves)
  → PartBuilder(voice, part, metronome, inherited).build()
       （__init__ 內：group_into_chords = sort_token_chords → split_mixed_chords → _set_start_times；
         division_and_measure_lengths）
  → PASSES = [rebalance_voices, convert_ties, add_accidentals, add_stems, convert_beams, mark_tuplets]
  → shorten_measure_rests_in_pickup(parts)
  → write_part
  → ElementTree.write(encoding="unicode", xml_declaration=True)
```

| Python | 內容 | C++（建議放 `src/tok/music_xml/`，namespace `homr::music_xml`） |
|---|---|---|
| `music_xml/model.py` | 型別化的 MusicXML 模型：Note 欄位很多、Clef／Key／Time／MultipleRest／Dynamics／OctaveShift／Metronome／NewSystem／NewPage／Barline(BarStyle／Ending／Repeat)／Measure／Part | 新增 `model.h`。Item 用 `std::variant`，由 `shared_ptr` 持有（passes 會共用並修改，writer 依物件身分分組）。只給 reader 用的欄位可省略 |
| `music_xml/mapping.py` | ARTICULATIONS、BEAMS、DURATION_NAMES、LIFT_TO_ALTER、ALTER_TO_ACCIDENTAL、BAR_STYLES 等對照表（`read_*` 是 parser 用的） | 新增 `mapping.{h,cpp}` |
| `music_xml/tokens.py` | `SymbolChord(symbols, start: Fraction)`、`into_positions`、`group_into_chords`、`_split_mixed_chord`、`division_and_measure_lengths`、`time_signature_of`、`starts_with_time_signature`、`time_signature_length` | 新增 `tokens.{h,cpp}`。`_split_mixed_chord` 可以參考舊 C++ 的實作 |
| `music_xml/builder.py` | `PartBuilder`：`kind_of` 分派 10 種 handler；包含八度譜號與八度記號（轉成實際音高）、beam_state、multirest、反覆記號與 volta 歸屬、拍號、inherited_time | 新增 `builder.{h,cpp}` |
| `music_xml/passes.py` | 6 個 pass 加上 `shorten_measure_rests_in_pickup`。rebalance、ties、stems 從舊產生器改寫成在模型上操作；`convert_beams` 是新的 | 新增 `passes.{h,cpp}` |
| `music_xml/accidentals.py` | 從實際音高反推要印出的臨時記號（舊版沒有 `<accidental>`） | 新增 `accidentals.{h,cpp}` |
| `music_xml/tuplets.py` | 在聲部定案後標記 tuplet 的 start／stop（取代 token 層的 `TupletParser`） | 新增 `tuplets.{h,cpp}` |
| `music_xml/writer.py` | `write_part`、`_MeasureWriter`：依 Note.start 自動產生 backup／forward；attributes 合併；`<note>`／`<notations>` 子元素順序 | 新增 `writer.{h,cpp}`，沿用 `tok/xml_tree` 序列化（宣告 `<?xml version='1.0' encoding='utf-8'?>`、不縮排、空元素寫成 `<tag />` 都已對齊） |
| `music_xml/reader.py` | MusicXML → 模型（只有訓練與測試用） | **不移植** |
| `music_xml_generator.py` | 只剩頂層 | `tok/music_xml_generator.{h,cpp}` **重寫**：刪除 ConversionState、SymbolChord、TupletParser、build_measures 等；`generate_xml` 加上 `inherited_times`（可以只留介面） |
| `circle_of_fifths.py` | 只剩 `strip_naturals`（推論端沒人用） | `tok/circle_of_fifths.{h,cpp}` 在 core 裡沒有人 include，可以刪除。刪除時要同步改 `tok/CMakeLists.txt` |

`triplet_restoration.py`、`staff_parsing_tromr.py`、`transformer/staff2score.py`、`transformer/decoder_inference.py`、`image_utils.py`、`resize.py`、`autocrop.py`、`color_adjust.py`、`noise_filtering.py`、`segmentation/config.py` **沒有改動**。

## 5. 工作包（可平行）

規則：
- 各包用自己的 `build-<包名>` 目錄。
- `src/common/` 與頂層 `CMakeLists.txt` 集中維護，需要改的地方另外提出。
- 比對時設 `HOMR_MODELS_DIR=<工作區>/models_v1`。
- 標「**檔案所有權**」的檔案只有該包可以改；其他包需要的介面先在回報中提出。

| 包 | 模組／檔案所有權 | 依賴 | golden 驗收 | 規模（C++） |
|---|---|---|---|---|
| **G0 模型結構** | `geom/model.{h,cpp}`、`geom/constants.h`：BarLine 加 center 建構子並在 copy 時保留、MultiStaff 加 `certain`（merge／break_apart 不帶）、刪除 grandstaff／brace 方法與常數 | 無（**最先做，約半天**） | 能編譯；舊 01–05 比對沒有退步 | 約 +40／−350 行 |
| **G1 小節線與譜表偵測** | 新增 `geom/bar_line_detection.{h,cpp}`、`geom/staff_detection.cpp`（`_left_page`、`find_staffs_without_clef` 重疊過濾，其餘選做） | G0 | `05_single_staffs.json`（含 BarLine） | 約 +120 行 |
| **G2 staff_relations** | 新增 `geom/staff_relations.{h,cpp}`（垂直與水平兩個模型） | G0 | `05a`、`05b`、`06a_page_ch*.png`（uint8 須完全一致）、`06b_relation_crops.npy`（float 容差約 1e-5）、`06b_relations.json`（機率容差約 1e-4，`best` 須一致）、`06_multi_staffs.json`。可直接讀 `05_single_staffs.json` 與 03 mask 當輸入，不必等 G1 | 約 450 行 |
| **G3 流程與 system_repair** | `geom/detect_staffs.{h,cpp}`（拆成 single 與 group 兩段、刪除 brace_dot、呼叫 G1 與 G2）、刪除 `geom/brace_dot_detection.*`、`geom/system_repair.cpp`（certain）、`tests/geom/geom_compare.cpp` 改讀 `golden_v1` | G0；整合時需要 G1、G2 | `06_multi_staffs.json`、`07_repaired.json`（含 certain） | 約 +80／−250 行 |
| **G4 staff_parsing 座標** | `geom/staff_parsing.{h,cpp}`、`geom/staff_regions.h`：StaffRegions 改吃 Staff 並加水平重疊判斷；`prepare_staff_image` 回傳 staff 影像座標的 Staff | G0 | `08_staff_NN.png`（位元相同）、`08_staff_NN_transformed.json`。輸入用 `07_repaired.json` | 約 60 行 |
| **T1 詞彙表** | `tok/vocabulary.{h,cpp}` | 無 | `models_v1/vocabulary_v1.json` 逐項比對；用 617 權重跑 `09_tokens_NN.json`（輸入 `08_staff_NN.png`，token 須完全一致） | 約 80 行 |
| **T2 數字辨識** | 新增 `tok/number_recognition.{h,cpp}`（介面見 §4.2） | T1（`rest_Nm`／duration） | `09b_numbers_NN.json` 與 crop png。輸入：`08_staff_NN.png`、`08_staff_NN_transformed.json`、`09a_tromr_NN.json` | 約 350 行 |
| **T3 聲部組裝** | `tok/staff_parsing_tokens.{h,cpp}`：`_leading_signs`、`measure_rests_like(clefs)`、隱藏聲部的 clefs | T1 | `10_voices.json`（輸入 `09b` 的 tokens 加上 07 的 layout） | 約 60 行 |
| **X1 模型、對照表、JSON** | 新增 `tok/music_xml/{model.h,mapping.*}`，以及能讀寫 `10a`／`10b` JSON 的工具（測試用） | 無 | `10a_*_0_build.json` 讀入再寫出相同（round-trip） | 約 350 行 |
| **X2 tokens** | `tok/music_xml/tokens.*` | T1、X1 | `10a_*_chords.json`、`10a_*_layout.json`（輸入 `10_voices.json`） | 約 250 行 |
| **X3 builder** | `tok/music_xml/builder.*` | X1、X2 | `10a_*_0_build.json` | 約 450 行 |
| **X4 passes（一）** | `tok/music_xml/passes.*`：rebalance_voices、convert_ties、add_stems、shorten_measure_rests_in_pickup | X1 | 以前一個 pass 的 JSON 為輸入，逐一比對 `_1_`、`_2_`、`_4_` 和 `10b` | 約 180 行 |
| **X5 passes（二）** | `tok/music_xml/{accidentals,tuplets}.*`，以及 passes 裡的 `convert_beams` 系列（**放在獨立檔** `tok/music_xml/beams.*`，避免和 X4 衝突；最後由 X7 併入 PASSES） | X1 | `_3_add_accidentals`、`_5_convert_beams`、`_6_mark_tuplets` | 約 250 行 |
| **X6 writer** | `tok/music_xml/writer.*` | X1 | 讀 `10b_xml_parts_final.json` → `<part>`，再加上 header → `11_result.musicxml` 逐字一致 | 約 300 行 |
| **X7 產生器頂層與清理** | `tok/music_xml_generator.{h,cpp}` 重寫、刪除 `circle_of_fifths`、改 `tok/CMakeLists.txt`、改 `tests/tok/tok_compare.cpp` | X2–X6 | `10_voices.json` → `11_result.musicxml` | 約 150／−1000 行 |
| **P 整合** | `pipeline/pipeline.cpp`（read_numbers、新的 detect 流程）、`common`、頂層 CMake、App 換用 1.0.0 模型（新增 3 個 onnx） | 全部 | 三個樣本端到端的 `11_result.musicxml`，加上 beauty_raw2（不公開）比對 | 約 100 行 |

**平行度**：
- G0 完成後，G1、G2、G4、T1、X1 可以同時開工。
- X1 完成後，X2、X4、X5、X6 可以同時開工；X3 等 X2。
- T2 和 T3 等 T1。
- G3 可以先寫流程骨架，再等 G1／G2 合入。

**檔案衝突提醒**：
- 只有 G0 改 `geom/model.*`。
- `geom/CMakeLists.txt` 用 `file(GLOB ... *.cpp)`，G1、G2 新增 .cpp 不必改 CMake；刪檔（brace_dot）由 G3 負責。
- 只有 X7 改 `tok/CMakeLists.txt`。新增檔案的包在回報中列出檔名。

## 6. 風險最高、最可能有細微差異的地方

1. **staff_relations 的 crop（G2）**：最可能出現浮點差異，而且會直接影響分組結果。
   - `page_channels` 的 `cv2.resize(INTER_AREA)` 尺寸用 `round()`，是銀行家捨入。
   - `_rows` 的 `np.cumsum` 錨點內插，以及 `np.interp`（超出 grid 時取端點值）。
   - `cv2.remap` 的 map 是 float64 運算後才轉 float32。C++ 必須用 double 算，**最後才**轉 float。
   - `_remap` 把 5 個通道拆成 4＋1 分兩次做。
   - 水平模型的 `np.polyfit`（最小平方）和 `np.linspace`。
   - 機率接近門檻（0.5、0.9）時，任何小差異都會改變分組，beauty_raw2 的 3/4 配對就是 0.29／0.71。
2. **beauty_raw2 的已知退化**：homr 1.0.0 把鋼琴大譜表拆成單行交替（G、F、G、F）。**這是 1.0.0 本身的行為，不是移植錯誤**；C++ 必須重現它，再另外決定是否修正。
   - **分歧點在 06**：
     - `05_single_staffs.json` 中 9 個 staff（含 y≈1598 一段多出來的短譜表）在 0.7.1 與 1.0.0 完全相同。
     - 0.7.1 靠 brace_dot（105 個候選）把 (0,1)、(2,3)、(5,6)、(7,8) 合成 4 個大譜表，加上 1 個單行，`06` 是 `[1,1,1,1,1]`。
     - 1.0.0 的 `06b_relations.json` 對這些配對判成 **same system**，grand staff 機率 0.00～0.04，所以 `_select_grand_staffs` 沒有選任何一對。
     - 另外 (3,4) 被判成 same system（separate 0.29），把那段短譜表併進去，`06` 變成 `[2,3,2,2]`，且 `certain=True`。
   - `system_repair` 遇到 certain 就不拆也不重組（`07` 與 `06` 相同），結果 `10_voices` 只有 1 個聲部，譜號依序是 G2、F4、G2、F4…，MusicXML 只有 1 個 part、1 個 staff。
   - 以後如果要修這個問題，可以在 G2／G3 之後另外加規則，但**必須和「忠實移植」分開**，用開關控制。
3. **`prepare_staff_image` 的新座標轉換（G4）**：`dewarp_point` 的結果、scale_x／scale_y 的整數除法與浮點除法，會影響 T2 的 BarLine x 和 `staff_lines`。
4. **number_recognition（T2）**：
   - Otsu 閾值、`MORPH_CLOSE`、`round(lines.top + i*unit)` 都是銀行家捨入。
   - `np.median(axis=0)` 用在 grid y。
   - `sorted(lengths)[len//2]` 是 Fraction。
   - 用 `id(rest)` 當 key 的 dict。
   - `all_bounds.count(bounds)` 是 tuple 的浮點相等比較。
5. **MusicXML（X 系列）**：
   - dict／set 的迭代順序要用「依插入順序」的容器，**不能用 `std::map`**。受影響的有 `into_positions` 的 buckets、`tuplets.by_voice`、rebalance 的 `by_staff`、`shift_octaves`、`convert_beams` 的 `open_groups`。
   - 穩定排序，包括 `sorted(..., reverse=True)`：Python 的 reverse 仍然穩定，C++ 要用 `stable_sort` 配 `>`。
   - Fraction 運算：要約分到最簡（tuplets 用 `denominator & (denominator-1)` 判斷）；`np.median` 對 Fraction 是精確的；`int()` 向 0 截斷；`round(Fraction)` 是銀行家捨入。
   - `Pitch.key()` 要分清 alter 是 None 還是 0。
   - `<!-- imgpos -->` 的 `round()`。
   - attributes 合併與 `<note>` 子元素的順序。
6. **`_left_page`／`find_staffs_without_clef` 的重疊過濾（G1）**：三個樣本可能都測不到，需要加測資，例如兩頁並排的照片。
7. **ORT 版本**：Python 端是 onnxruntime 1.32.0，C++ 是 1.30。617 decoder 在 CPU EP 上若有最後一位的差異，可能讓 greedy decoding 分岔。發生時先試 `HOMR_DISABLE_KLEIDIAI=1` 重產 golden。另外，pip 的 cv2 是 5.1.0，`deps/` 的 OpenCV 是 4.14.0，新用到的 `remap`、`warpAffine`、`INTER_AREA`、`threshold(OTSU)` 都要驗證位元一致。

## 7. 進度紀錄

### G0 已完成

介面變更摘要（`geom/model.{h,cpp}`、`geom/constants.h`、`geom/bounding_boxes.{h,cpp}`）：
- `BarLine(box)` 之外新增 `BarLine(box, cv::Point2d center)`；`BarLine::copy()` 保留 center。
- `MultiStaff(staffs, connections, bool certain = false)`，新增成員 `bool certain`；`merge()`、`break_apart()` 的結果 `certain=false`（與 Python 相同）。
- 刪除：`Note::circle_of_fifth`、`StaffPoint::to_bounding_box`、`AngledBoundingBox::to_bounding_box`、`Staff::{y_distance_to,get_bar_lines,get_clefs,get_number_of_notes,get_all_except_notes}`、`MultiStaff::{create_grandstaffs,select_grandstaffs,score_brace_with_staff_pair,merge_selected_pairs,GrandStaffPair}`。
- `constants.h` 刪除 brace／grandstaff 相關常數（`min_height_for_brace*`、`max_width_for_brace_rough`、`tolerance_for_touching_clefs`、`tolerance_for_staff_at_any_point`、`tolerance_note_grouping`、`minimum_connections_to_form_combined_staff`、`grandstaff_*`、`brace_core_width_ratio`、`min_width_for_brace_dot_candidate`），其餘數值未動。
- `geom_json` 的 `multistaff_json` 多輸出 `certain`。
- 已刪除 `geom/brace_dot_detection.{h,cpp}`、`StaffDetectionResult::brace_dot`（G3 的一部分，因 G0 刪方法後無法編譯而提前做）。
- 驗證：舊 golden 的 04、05 三個樣本仍完全一致。

### G1–G4 已完成

- **G1**：新增 `geom/bar_line_detection.{h,cpp}`（`add_bar_lines_to_staffs`；`np.mean` 對 float32 是依序累加再以 float32 除）；`staff_detection.cpp` 加 `_left_page`、`find_staffs_without_clef` 的重疊過濾。`_StaffDraft` 等「行為不變」項目未跟進，05 已驗證一致。
- **G2**：新增 `geom/staff_relations.{h,cpp}`（垂直、水平兩個模型，namespace `homr::staff_relations`）。兩個重點：
  - `np.interp` 要照 numpy 的 `binary_search_with_guess` 走訪（staff grid 的 x **不一定遞增**，beauty_raw2 就有），而且 numpy 在 arm64 上把 `slope*(x-xp)+fp` 編成 **FMA**（已用精確分數實驗確認），C++ 用 `std::fma`。
  - 水平拼接三個樣本都測不到，另做合成測資：`tests/geom/make_pieces_case.py`（把譜表切段）＋ `pieces_compare`。
- **G3**：`detect_staffs.{h,cpp}` 拆成 `detect_single_staffs`、`group_staffs`（`GroupTrace` 保留 05a/05b/06a/06b 的中間結果）；`system_repair.cpp` 加 certain 的三處。`drop_short_interleaved_staffs`（拍譜成聲擴充）改成 `DetectOptions` 開關，**預設關閉**（忠實移植，beauty_raw2 才能重現 `[2,3,2,2]`）。
- **G4**：`StaffRegions` 改存 StaffPtr＋水平重疊；`prepare_staff_image` 回傳 staff 影像座標的 Staff。
- 比對：`HOMR_MODELS_DIR=<工作區>/models_v1 build-geom1/src/geom/geom_compare tabi chorale melody <其他 golden 資料夾>`（樣本可給資料夾路徑）。

**OpenCV 版本造成的 golden 差異（不是移植錯誤）**：golden_v1 用 pip 的 OpenCV 5.1.0，`deps/` 是 4.14.0。實測兩版的 `cv2.resize(INTER_LINEAR)`（uint8）與 float 的 `cv2.remap` 結果不同，`INTER_AREA`、uint8 remap 則相同。因此對 golden_v1：
- `06b_relation_crops` 差到約 0.02、beauty_raw2 的 (3,4) 配對 separate 機率是 0.300（golden 0.291），**分組與 certain 不受影響**；
- `08_staff_NN.png` 每張差幾千到五萬個像素（最大差 2–4）。舊 golden（4.14）與 golden_v1 的 08 影像之間也是同樣的差異像素數，C++ 和舊 golden 位元相同。
- 改用 4.14 的 `vendor/homr/.venv`（homr 1.0.0 程式碼＋OpenCV 4.14）重跑 `tools/golden_dump_v1.py` 當參考時，四張圖的 04–08 **全部完全一致**（含 crop 位元相同）。
- 這會影響 09 之後（transformer 的輸入影像不同）。要讓 golden_v1 與 C++ 一致，可以：用 `.venv` 重產 golden_v1，或把 `deps/` 的 OpenCV 換成 5.x。

### T1–T3 已完成

- **T1**：`tok/vocabulary.{h,cpp}`：`MULTIREST`、`OCTAVE_CLEFS`、`OCTAVE_SHIFTS`、`OCTAVE_SHIFT_STOP`、`SLURS`、`BEAMS`、`octaves_of_clef`、`octaves_of_shift`、`transpose_octaves`、`split_slur_and_beam`；rhythm／articulation／slur 尾端追加；`has_rhythm_symbol_a_position` 加 `octaveShift`；`remove_tuplet` 跳過 `rest_Nm`。
- **T2**：新增 `tok/number_recognition.{h,cpp}`（介面 `NumberStaff{grid_y, barline_x, is_grandstaff}`、`read_numbers(gray, symbols, staff, reader=nullptr, NumberDebug* = nullptr)`；模型 `models_dir()/numbers.onnx`，不存在時原樣回傳）。檔內用 `#pragma clang fp contract(off)`。`crop_at` 預設呼叫 `cv::warpAffine`（4.14）；另有 `WarpImpl::opencv5_float`（重寫的 OpenCV 5.x 浮點 warpAffine，已與 opencv-python 5.1 逐位元一致），只在要對齊 pip 版 homr 時用。
- **T3**：`tok/staff_parsing_tokens.{h,cpp}`：`leading_signs`、`measure_rests_like(symbols, is_grandstaff, clefs)`、`assemble_voices` 取隱藏聲部的 clefs。
- **測試**（不動 `tok/CMakeLists.txt`）：獨立 CMake 專案 `tests/tok/v1/`：
  `cmake -S tests/tok/v1 -B build-tok1 -G Ninja && cmake --build build-tok1`
  `HOMR_MODELS_DIR=<工作區>/models_v1 build-tok1/tok_v1_compare [--nokai-root <dir>] [--variants <json>] <樣本資料夾>...`
  - `py_tokens_nokai.py`：關 KleidiAI 重跑 617 transformer 的 09（golden 開著 KleidiAI，C++ ORT 沒有，座標差 1～8 px、chorale 03／tabi 01 會分岔出不同 token）。
  - `number_variants.py`：合成測資（多小節休止、無 BarLine、批次 crop、隨機 crop、隱藏聲部版面）。
- **結果（golden_v1_cv414 三樣本＋beauty_raw2_cv414）**：vocabulary 全對；09（對 nokai）23 張 token 與座標完全相同；09a、09b（staff_lines、crop 位元相同、讀值、tokens）、10_voices 全部一致；合成測資 186 組 read_numbers、400 個 crop、6 種版面全部一致。
- **整合事項**：`tok/CMakeLists.txt` 要加 `number_recognition.cpp`（X7）；pipeline 在 `predict_best` 之後呼叫 `read_numbers(staff_image, result, NumberStaff{...})`（grid_y／BarLine center x 取自 `prepare_staff_image` 回傳的 staff 影像座標 Staff）；App 需打包 `numbers.onnx`。

### X1–X7 已完成

- 新增 `tok/music_xml/`（namespace `homr::music_xml`）：`model.h`、`mapping`、`tokens`、`builder`、`passes`、`beams`、`accidentals`、`tuplets`、`writer`；`tok/music_xml_generator.{h,cpp}` 重寫為頂層，介面相容：`generate_xml(args, staffs, title, inherited_times = {})`，另有 `generate_xml_element`（含測試用 `GenerateXmlHooks`）與 `last_time_signatures()`。
- 刪除 `tok/circle_of_fifths.{h,cpp}`；`tok/CMakeLists.txt` 收入 `music_xml/*.cpp` 與 `number_recognition.cpp`。
- 測試：`tests/tok/xml_compare.cpp`（10_voices → chords／layout／0_build／各 pass／10b／11 逐字；另有 round-trip、單一 pass、writer 單獨比對），golden 各樣本驗收一致。

### P 已完成（整合）

**pipeline（`pipeline/pipeline.{h,cpp}`）**：依 1.0.0 `main.py`／`staff_parsing.parse_staff_image` 的順序：
`load_and_preprocess_predictions` → `detect_single_staffs`（NoStaffDetected 轉成 `NoStaffDetectedError`）→ `group_staffs`（staff_relations）→ `repair_systems` → `parse_staffs`（`prepare_staff_image` → `predict_best`（= parse_staff_tromr）→ **`read_numbers(staff 影像, result, NumberStaff)`** → `image_coordinates = to_input_image(to_page(center))`）→ `generate_xml`。
- `NumberStaff` 由 `prepare_staff_image` 回傳的 staff（staff 影像座標）轉換：每個 grid 點的 y、BarLine 的 `center.x`（依 symbols 順序）、`is_grandstaff`。
- `PipelineOptions::drop_short_interleaved_staffs`（預設 **true**＝App 保留拍譜成聲原行為）。與 Python 忠實比對時關閉：`homr_cli --no-drop-short`，或環境變數 `HOMR_DROP_SHORT=0`。
- **多頁**：維持 C++ 既有的 token 層合併（`merge_pages`：各頁未清理的聲部依序號串接，最後統一 `clean_up_voice`＋一次 `generate_xml`）。Python 1.0.0 的 `run_homr` 是逐頁 `generate_xml(inherited_times=上一頁的 last_time_signatures)` 再以 relieur 合併 MusicXML；token 層合併本來就讓調號／拍號延續到下一頁，效果相同，且不需移植 relieur，所以不改用 inherited_times（`generate_xml` 的參數保留）。唯一補上的是 1.0.0 `_measure_rests_like` 的 `clefs`：某頁缺某聲部時，補的整小節休止前面放該聲部在其他頁的開頭譜號。單頁結果與 `process_image` 完全相同。

**端到端比對**（`HOMR_MODELS_DIR=<工作區>/models_v1 build-p1/src/pipeline/homr_cli --no-drop-short <圖> <out>`）：
- Python 參考：`HOMR_DISABLE_KLEIDIAI=1 vendor/homr/.venv/bin/python tools/golden_dump_v1.py <圖> <dir>`（homr 1.0.0 程式碼＋OpenCV 4.14＋關閉 KleidiAI）；C++ 用 `homr_cli` 輸出到另一個資料夾後逐檔比對。
- 結果：golden 4 份（tabi、chorale、melody、beauty_raw2）＋ 另一組 22 張手機實拍照片，**26／26 最終 MusicXML 逐位元組一致**。
- 註：`golden_v1_cv414/*/11_result.musicxml` 的 09 之後是開 KleidiAI 產生的，與上面的關 KleidiAI 參考不同（tabi 即不同），端到端比對請用重產的參考。

**模型**：
- App 打包 `models_v1/` 的 `segnet_fp16.onnx`、`encoder.onnx`、`decoder.onnx`（617）、`staff_relations.onnx`、`staff_pieces.onnx`、`numbers.onnx`、`tokenizer_*.json`。
- C++ 的模型檔名都是固定的（`models_dir()/<名稱>`），App 端用 `set_models_dir()` 指到 bundle 內的模型資料夾。

### 拍譜成聲擴充：大譜表補救（非 homr 原有行為）

**問題**：§6 第 2 點的 beauty_raw2／beauty_raw（手機實拍鋼琴譜）。staff_relations 模型把每一對高音／低音譜表判成「同一系統但非大譜表」（大譜表機率 0.00～0.10，certain），App 設定（drop_short 開）的輸出是 2 個 part、無大譜表，與人工參考答案的序列比對只有 27.9%。0.7.1 靠 brace_dot 配成大譜表（98.3%／97.7%）。

**程式**：`geom/grand_staff_rescue.{h,cpp}`的 `rescue_grand_staffs`，在 `group_staffs`（`detect_staffs.cpp`）算完模型機率之後呼叫，回傳要額外當成大譜表的 pairs，交給 `staff_relations::group_staffs` 新增的 `extra_grand` 參數（空的時候與 1.0.0 完全相同）。規則：
1. **候選**：模型判成同一系統（separate < 0.5）、沒有被 `_select_grand_staffs` 選中、兩行都還沒屬於大譜表，而且**模型分出的這個系統只有這兩行**。三行以上的系統（人聲＋鋼琴、合奏、四部合唱分譜）一律不動。
2. **左側連接物**：用 0.7.1 brace_dot 的候選（`symbols − staff`、erode 1×5、dilate 5×35、`trim_symbol_to_core_span`、高 > 4 unit、寬 < 3 unit）與 `score_brace_with_staff_pair` 的分數（要在兩行左端 5 unit 內、垂直涵蓋兩行、不能伸進上一行／下一行的中線），分數 > 0.3 才算。實拍時大括號常看不清，抓到的多半是系統起始線，所以它只能證明「這兩行在左端連在一起」。
3. **譜號（幾何判斷）**：在每行左端（−2～+8 unit）的 clefs_keys 遮罩找最左邊高於 2.5 unit 的連通塊；上下都超出五線 0.7 unit 以上＝G，上緣在頂線附近、下緣比底線高 0.7 unit 以上＝F。
4. **strong**＝候選＋連接物＋上 G 下 F；先依連接物分數選 strong。**同一頁至少有一個 strong 時**，其餘「候選＋連接物」的 weak 配對也補成大譜表（beauty 的第一行雙手都是高音譜號，最後一行譜號判不出來）。每行最多屬於一個大譜表。

**不採用的訊號**：小節線貫穿兩行（`add_bar_lines_to_staffs` 在所有樣本上都沒有同一個小節線框同時加到兩行）、兩行小節線 x 對齊（合奏、四部合唱也對齊）、模型機率（beauty 的大譜表機率和長笛＋吉他二重奏一樣接近 0）。`Staff.symbols` 裡沒有 Clef，所以譜號另從遮罩判斷。

**開關**：`DetectOptions::rescue_grand_staffs`（預設 false）、`PipelineOptions::rescue_grand_staffs`（預設 **true**＝App 開啟）。與 Python 忠實比對時關閉：`homr_cli --no-grand-rescue` 或 `HOMR_GRAND_RESCUE=0`。除錯：`HOMR_GRAND_DEBUG=1` 印出每對的證據與補救結果，`HOMR_GRAND_DEBUG_IMG=<png>` 畫出連接物候選；`tests/pipeline/grand_probe.cpp`（target `grand_probe`）只跑到分組，速度比 homr_cli 快很多。

**驗證**（2026-12-11）：
- 忠實模式（`--no-drop-short --no-grand-rescue`）：26／26 與 Python 1.0.0 逐位元組一致。
- beauty_raw2、beauty_raw：分組變成 `[G] [G] [G] [G]`，1 個 part、2 staves、16 小節；與人工參考答案的序列比對 **100%（169/169）**（補救前 27.9%，0.7.1 為 98.3%／97.7%）。
- 開啟補救後，以下的輸出與關閉時**逐位元組相同**：手機實拍 22 張、Mutopia 譜面 40 張、其他照片 39 張、OpenScore Lieder 照片 29 張（抽 30 張，1 張既有崩潰）、tabi／chorale／melody。
- 規則有被測到的反例：bach_air（長笛＋吉他，兩行都是 G、有方括號）→ 沒有 strong，不補；Sheep（鋼琴大譜表＋兩個獨奏聲部的四行系統，照片版左側線斷成小段）→ 系統四行，不是候選。

**限制**：
- 只在 drop_short 開啟時對 beauty 完整生效；drop_short 關閉時 y≈1598 的短譜表會併進第二個系統（三行），那一行不補，結果 `[G] [sss] [G] [G]`。
- 上 G 下 F、左端相連的兩行二重奏（例如長笛＋大提琴），如果模型判成同一系統，會被當成大譜表（同一個 part 的兩個 staff，播放時音符仍然同時發聲）。
- 模型把鋼琴大譜表判錯、但系統還有第三行（人聲＋鋼琴）時不會補救。

**既有問題（與本擴充無關）**：一張蕭邦 Mazurka Op.6 No.1 的照片在辨識第 8 行時丟出未捕捉的 `cv::Exception`；一張 OpenScore Lieder 譜面的照片在辨識第 1 行時丟出 `std::out_of_range`。兩者都會讓程式 abort，App 上可能直接閃退。（已由下一節「單行容錯」處理。）

### 拍譜成聲擴充：單行容錯（非 homr 原有行為）

**問題**：homr 1.0.0（Python 版也一樣）只要有一行譜表在 `parse_staff_image` 中丟出例外，整頁就失敗；C++ 版在 App 上是整頁「辨識失敗」，命令列則是未捕捉例外 abort。已知兩例（兩者都是 1.0.0 的譜表偵測產生的「異常高、和上下行重疊」的假 staff）：
- Mazurka Op.6 No.1 第 2 頁的照片：第 7、8 行（transformer 呼叫序號）在 `prepare_staff_image` → `center_image_on_canvas` 的 `cv::resize` 丟 `cv::Exception`（`inv_scale_x > 0`）。根本原因在 `_calculate_region`：這個 staff 的 min_y 落在上一行的範圍內、max_y 落在下一行範圍內（例：staff y=1532～1834，unit 15，正常行約 25），於是 `y_min = max(min_y−4u, 上一行 max_y) = 1725` 大於 `y_max = min(max_y+4u, 下一行 min_y) = 1623`，區域高度為負，`get_tr_omr_canvas_size` 算出負的高度。Python 對應的是 `cv2.resize` 的 OpenCV 錯誤。
- 一張 OpenScore Lieder 譜面的照片（lc5133647 第 1 頁）：第 1 行在 `read_numbers` → `measure_intervals` → `staff_extent` 丟 `std::out_of_range`。這個 staff 的 grid 高達 330 px（unit 11），切出來的區域被下一行截斷（256 px 高的影像），`staff_lines` 選到的五線（top=253.5、unit=12.3）大半在影像外，第二條線的列號 266 超出 256（Python：`index 266 is out of bounds for axis 0 with size 256`）。

**不修根本原因**：兩處都只在原本會崩潰的情況下才會走到，修了不會改變正常輸出；但被救回的那一行本身是假 staff，內容是垃圾。實測 lc5133647 若在 `read_numbers` 加邊界檢查、保留該行的 transformer 結果，只多 2 個音，而聲部 1 少了 10 個小節、和鋼琴聲部錯位，與參考答案依時間比對的精確／召回從 57.3%／44.0% 掉到 15.9%／12.4%。所以兩處都只做外層容錯。

**程式**（`pipeline/pipeline.cpp` 的 `recognize_page`、`fill_failed_staffs`）：每一行的 `prepare_staff_image → predict_best → read_numbers → image_coordinates` 包在 try/catch（`std::exception`，`std::bad_alloc` 照樣往外丟）。出錯時記錄警告（stderr `homr: warning: skipping staff i/n …`）並略過該行；全部行跑完後：
1. 同一系統（plan 的 staff_index）還有其他 staff 有結果：失敗的聲部當成 Python `parse_staffs` 裡「系統中被隱藏的 staff」，用 `measure_rests_like`（同系統第一個有結果的 staff 的小節線，每小節一個全休止；開頭放這個聲部在本頁其他系統的譜號）補上，聲部之間小節數保持對齊。大譜表是一個 staff（一次 transformer 呼叫），失敗時整個大譜表（兩個 staves）一起以休止補齊。
2. 整個系統的每一行都失敗：不補，`assemble_voices` 讓所有聲部都略過這個系統（所有聲部一起少掉這幾個小節，仍然對齊）。
3. 該頁每一行都失敗（`results` 為空）：丟 `NoStaffDetectedError("all staffs failed to parse …")`，多頁時這頁記在 `skipped_pages`。
略過的行記在 `MultiPageResult::skipped_staffs`（`SkippedStaff`：page、line＝呼叫序號（1 起算，同進度訊息）、system、staff、filled_with_rests、reason）。

**開關**：`PipelineOptions::skip_failed_staffs`（預設 **true**＝App 開啟）。與 Python 忠實比對時關閉：`homr_cli --no-skip-failed-staffs` 或 `HOMR_SKIP_FAILED_STAFFS=0`（關閉時不包 try/catch，與原本完全相同；homr_cli 另外會捕捉其他例外、印 `error:` 後回傳 1，不再 abort）。

**驗證**（2026-12-11）：
- 忠實模式（`--no-drop-short --no-grand-rescue --no-skip-failed-staffs`）：端到端 26／26 與 Python 1.0.0 逐位元組一致。
- App 設定（三個擴充都開）：上述各測試集與 tabi／chorale／melody 的輸出，與加入本擴充前**逐位元組相同**；原本崩潰的兩張現在有輸出。
- Mazurka Op.6 No.1 第 2 頁：略過第 7 行（以休止補齊）與第 8 行（整個系統略過）。單頁音高找到率／精確率 19.7%／41.3%（0.7.1 為 42.3%／68.6%）；全曲（音高精確｜＋時值，含三頁）62.7%｜57.3%（782 音），只有第 1、3 頁時為 73.6%｜62.9%。
- lc5133647 第 1 頁：略過第 1 行（人聲聲部第一個系統，以休止補齊），小節數 26／31 中第一系統 7／7 對齊；與參考答案依時間比對的精確／召回 57.3%／44.0%（0.7.1 為 64.3%／52.9%）。
