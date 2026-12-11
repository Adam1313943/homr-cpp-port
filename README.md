# homr C++ port (homr 1.0.0)

A C++20 port of [homr](https://github.com/liebharc/homr) **1.0.0**, the optical music
recognition (OMR) library by liebharc and the homr contributors. It reads a photo or scan of
sheet music and produces MusicXML, fully offline, using ONNX Runtime and OpenCV.

This port is used in the iOS app **SightPlay（拍譜成聲）** by **MomoSoft**. It is published here
to provide the Corresponding Source required by the AGPL-3.0 for the homr code inside the app.

The port follows the Python code function by function. With the three extensions listed below
turned off, its MusicXML output was verified to be byte-identical to Python homr 1.0.0 on the
test images we used (with the same OpenCV version and ONNX Runtime's KleidiAI kernels disabled
on the Python side).

## Credits

- **homr** by liebharc and the homr contributors — https://github.com/liebharc/homr
  (code: AGPL-3.0 with the homr app permission; model weights: CC BY-SA 4.0).
- homr itself builds on earlier work such as oemer and Polyphonic-TrOMR; see the homr README.
- **JSON for Modern C++** by Niels Lohmann — https://github.com/nlohmann/json (MIT), bundled in
  `third_party/nlohmann/`.

## License

This repository is a modified version (a C++ translation, plus the extensions below) of the
`homr/` directory of homr 1.0.0, i.e. of the "homr Library". Modifications by MomoSoft, 2026.

- The code is licensed under the **GNU Affero General Public License v3.0**, see [LICENSE](LICENSE),
  **with the homr app permission**, see [LICENSE_EXCEPTION.md](LICENSE_EXCEPTION.md) (copied
  unchanged from homr 1.0.0). The permission allows a closed-source app to use the homr Library
  as long as the homr Library, including all changes to it (such as this port), stays under the
  AGPL with this permission and its source is published, and the app shows
  "Uses homr (https://github.com/liebharc/homr), licensed under AGPL-3.0".
- `third_party/nlohmann/json.hpp` keeps its own MIT license, see
  [third_party/nlohmann/LICENSE.MIT](third_party/nlohmann/LICENSE.MIT).
- **Model weights are not included.** The homr weights are licensed under CC BY-SA 4.0 by the
  homr contributors; see homr's `LICENSE_WEIGHTS.md` and `LICENSE_FAQ.md` (including the notes on
  training data licenses).

## Extensions (not in homr 1.0.0)

Three behaviors were added on top of the faithful port. All three are switches in
`PipelineOptions` (`src/pipeline/pipeline.h`); they are on by default in the app and can be
turned off to reproduce Python homr 1.0.0 exactly.

| Option | What it does | Turn off in `homr_cli` |
|---|---|---|
| `drop_short_interleaved_staffs` | Drops short false staffs found between normal staffs | `--no-drop-short` / `HOMR_DROP_SHORT=0` |
| `rescue_grand_staffs` | Re-pairs piano grand staffs that the staff-relations model split apart (`src/geom/grand_staff_rescue.*`) | `--no-grand-rescue` / `HOMR_GRAND_RESCUE=0` |
| `skip_failed_staffs` | If one staff throws during recognition, skips it (filling rests) instead of failing the whole page | `--no-skip-failed-staffs` / `HOMR_SKIP_FAILED_STAFFS=0` |

Details are in [PORTING_V1.md](PORTING_V1.md) §7.

## Layout

| Path | Contents |
|---|---|
| `src/common/` | Shared types, ONNX Runtime session helper, model directory lookup |
| `src/seg/` | Preprocessing (autocrop, resize, CLAHE) and segmentation network |
| `src/geom/` | Staff and symbol detection, staff relations, system repair, staff image preparation |
| `src/tok/` | Transformer encoder/decoder, token post-processing, number recognition, MusicXML generator |
| `src/pipeline/` | End-to-end pipeline (image(s) → MusicXML) |
| `tests/` | Comparison programs against the Python reference, and `homr_cli` |
| `third_party/nlohmann/` | JSON for Modern C++ 3.12.0 (single header) |
| `PORTING.md`, `PORTING_V1.md` | Porting notes (Traditional Chinese): rules, per-file mapping, known numeric pitfalls |

## Dependencies

- CMake ≥ 3.20 and a C++20 compiler (developed with Apple Clang on macOS arm64)
- **OpenCV 4** (modules core, imgproc, imgcodecs). 4.14.0 was used; other versions work but
  may not be bit-identical to the Python reference.
- **ONNX Runtime** C/C++ API (1.30 was used). A static or shared build is fine.

Nothing is downloaded by the build.

## Building

```sh
cmake -S . -B build -G Ninja \
  -DOpenCV_DIR=/path/to/opencv/lib/cmake/opencv4 \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime      # must contain include/ and lib/
cmake --build build
```

Optional: `-DHOMR_MODULES="seg;geom"` builds only some modules. By default the build looks for
`deps/opencv414-mac/` and `deps/onnxruntime-osx-arm64-static_lib-1.30.0/` inside this directory.

## Models

The models are not part of this repository. Get them from homr 1.0.0 (for example by installing
homr and running `homr --init`, which downloads the ONNX files), then put them in one directory
under these names:

| File | From homr 1.0.0 |
|---|---|
| `segnet_fp16.onnx` | `segmentation/segnet_308-…_fp16.onnx` |
| `encoder.onnx` | `transformer/encoder_pytorch_model_617-….onnx` |
| `decoder.onnx` | `transformer/decoder_pytorch_model_617-….onnx` |
| `staff_relations.onnx` | `staff_relations/staff_relations_pdmx2-….onnx` |
| `staff_pieces.onnx` | `staff_relations/staff_pieces_h1-….onnx` |
| `numbers.onnx` | `number_recognition/numbers_v1.onnx` |
| `tokenizer_{rhythm,pitch,lift,note}.json` | `homr/transformer/tokenizer_*.json` |

The library finds them through `set_models_dir()`, or the environment variable
`HOMR_MODELS_DIR`, or `<HOMR_WORKSPACE_DIR>/models`.

## Running

```sh
HOMR_MODELS_DIR=/path/to/models build/src/pipeline/homr_cli page1.jpg [page2.jpg ...] out.musicxml
```

The comparison programs in `tests/` need reference outputs ("golden" files) produced by running
Python homr with dump hooks; those files and scripts are not included. See `PORTING.md` and
`PORTING_V1.md` for their format. Set `-DHOMR_WORKSPACE_DIR=` to the directory that contains
`golden/`, `golden_v1/` and `models_v1/`.

---

## 中文簡介

這是光學樂譜辨識 homr 1.0.0（https://github.com/liebharc/homr ，作者 liebharc 與 homr 貢獻者）的
C++ 移植，用於 MomoSoft 的 iOS App「拍譜成聲（SightPlay）」。依 homr 的授權，本移植（含所有修改）
以 AGPL-3.0 加上 homr app permission 公開（見 `LICENSE`、`LICENSE_EXCEPTION.md`）。模型權重不包含在
本 repo，權重以 CC BY-SA 4.0 授權，請從 homr 取得。
