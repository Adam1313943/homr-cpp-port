// homr C++ 移植：對應 homr/number_recognition.py（1.0.0 新增）。
// 讀拍號的分子／分母與多小節休止上方的小節數。tok 模組不連結 geom，所以 Staff 以小結構 NumberStaff 傳入，
// 由 pipeline 從 geom 的 Staff（staff 影像座標，即 prepare_staff_image 回傳的 transformed staff）轉換。
#pragma once

#include <onnxruntime_cxx_api.h>

#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "tok/vocabulary.h"

namespace homr {

// read_numbers 需要的 Staff 資訊（座標須為 staff 影像座標）
struct NumberStaff {
  std::vector<std::vector<double>> grid_y;  // staff.grid 每個 StaffPoint 的 y（依 grid 順序）
  std::vector<double> barline_x;            // staff.symbols 中每個 BarLine 的 center[0]（依 symbols 順序）
  bool is_grandstaff = false;
};

// 常數（Python 同名）
constexpr int NR_CROP_PX = 8;
constexpr int NR_CROP_HALF_WIDTH = 3;
constexpr int NR_CROP_ABOVE = 5;
constexpr int NR_CROP_BELOW = 1;
constexpr int NR_CROP_WIDTH = 2 * NR_CROP_HALF_WIDTH * NR_CROP_PX;                   // 48
constexpr int NR_CROP_HEIGHT = (NR_CROP_ABOVE + 4 + NR_CROP_BELOW) * NR_CROP_PX;     // 80
constexpr int NR_NUMERATOR_DIGITS = 2;
constexpr int NR_COUNT_DIGITS = 3;
constexpr int NR_DIGIT_CLASSES = 11;
extern const std::vector<int> NR_DENOMINATORS;       // [0,1,2,4,8,16,32]
extern const std::vector<int> NR_READ_DENOMINATORS;  // (2,4,8,16)
constexpr double NR_MIN_PROBABILITY = 0.6;

// Python StaffLines
struct StaffLines {
  double top = 0;
  double unit = 0;
  double bottom() const { return top + 4 * unit; }
  double middle() const { return top + 2 * unit; }
};

// Python staff_lines：最靠近 staff 影像垂直中心的那組五線
std::optional<StaffLines> staff_lines(const NumberStaff& staff, int height);

// crop_at 的 warpAffine 實作：linked = 連結的 OpenCV（4.14，預設）；opencv5_float = 重寫的 OpenCV 5.x 浮點版
// （已對 opencv-python 5.1 驗證逐位元一致，供需要對齊 pip 版 homr 時使用）
enum class WarpImpl { linked, opencv5_float };

// Python crop_at：以 x 為中心裁出模型輸入（48×80 uint8），影像外填白
cv::Mat crop_at(const cv::Mat& gray, double x, const StaffLines& lines, WarpImpl impl = WarpImpl::linked);

// Python decode_digits：probabilities 為 [slots, DIGIT_CLASSES]（已 softmax，float32）。
// 回傳 (數字或 nullopt, 機率)
std::pair<std::optional<int>, double> decode_digits(const float* probabilities, int slots, int classes);

// Python Reading
struct Reading {
  std::optional<int> numerator;
  std::optional<int> denominator;
  std::optional<int> count;
  double probability_time_signature = 0;
  double probability_count = 0;
};

// Python NumberReader（CPU EP）
class NumberReader {
 public:
  explicit NumberReader(const std::string& path = "");  // 空字串 = models_dir()/numbers.onnx
  std::vector<Reading> read(const std::vector<cv::Mat>& crops);

 private:
  std::unique_ptr<Ort::Session> session_;
  std::vector<std::string> output_names_;
};

// Python _get_reader：模型檔不存在時回傳 nullptr（read_numbers 原樣回傳 symbols）
NumberReader* get_number_reader();

// 除錯／比對用：每次 NumberReader::read 的 crop 與讀值（對應 golden 09b）
struct NumberDebug {
  struct Call {
    std::string kind;  // "time_signatures" 或 "rests"
    std::vector<cv::Mat> crops;
    std::vector<Reading> readings;
  };
  std::optional<StaffLines> staff_lines;
  std::vector<Call> calls;
};

// 內部步驟（測試用）
std::vector<std::vector<size_t>> nr_measures(const std::vector<EncodedSymbol>& symbols);  // Python _measures
std::pair<double, double> staff_extent(const cv::Mat& gray, const StaffLines& lines);     // Python _staff_extent
std::pair<std::vector<std::pair<double, double>>, bool> measure_intervals(
    const cv::Mat& gray, const StaffLines& lines, const std::vector<double>& barlines, size_t measure_count,
    bool starts_with_barline);

// Python read_numbers：拍號 timeSignature/4 補上分子（例如 timeSignature3/4），
// 上方有數字的休止符改成多小節休止（rest_14m）或 measureRest。
// gray：送進 transformer 的 staff 影像（灰階或 BGR）。reader 為 nullptr 時用 get_number_reader()。
std::vector<EncodedSymbol> read_numbers(const cv::Mat& gray, std::vector<EncodedSymbol> symbols,
                                        const NumberStaff& staff, NumberReader* reader = nullptr,
                                        NumberDebug* debug = nullptr);

}  // namespace homr
