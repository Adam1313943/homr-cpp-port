// 對應 homr/staff_relations.py（1.0.0 新增）：用小型 CNN 判斷相鄰譜表的關係
// （separate / same system / grand staff），以及水平方向斷開的譜表是否同一行。
#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include "common/types.h"
#include "geom/model.h"

namespace homr::staff_relations {

constexpr int SEPARATE = 0, SAME_SYSTEM = 1, GRAND_STAFF = 2;
extern const char* const CLASSES[3];
constexpr double certain_probability = 0.9;

constexpr int pixels_per_unit = 4;
constexpr int margin_units = 10;
constexpr int start_units = 14;
constexpr int staff_rows = 16;
constexpr int outer_rows = 12;
constexpr int gap_rows = 40;
constexpr int crop_height = 2 * (outer_rows + staff_rows) + gap_rows;  // 96
constexpr int crop_width = (margin_units + start_units) * pixels_per_unit;  // 96
constexpr int channels = 5;

constexpr int SAME_STAFF = 1;
constexpr int end_units = 16;
constexpr int horizontal_end_width = end_units * pixels_per_unit;  // 64
constexpr int horizontal_gap_width = 64;
constexpr int horizontal_crop_width = 2 * horizontal_end_width + horizontal_gap_width;  // 192
constexpr int horizontal_crop_height = 2 * outer_rows + staff_rows;  // 40
constexpr int horizontal_features = 5;

using Pair = std::pair<int, int>;
using Probabilities = std::vector<std::vector<float>>;  // pairs x classes

// 模型檔（models_dir() 底下）
std::string model_path();             // staff_relations.onnx
std::string horizontal_model_path();  // staff_pieces.onnx

// page_channels 的結果：Python 是 (H, W, 5) float32 = uint8 / 255。
// cv2.remap 一次最多 4 通道，所以存成 ch0..3（CV_32FC4）與 ch4（CV_32FC1）。
struct Page {
  std::vector<cv::Mat> layers_u8;  // 5 個 INTER_AREA 縮放後的 uint8 通道（給比對用）
  cv::Mat first4;                  // CV_32FC4
  cv::Mat last1;                   // CV_32FC1
  double scale = 1.0;
};

// np.interp(x, xp, fp)
std::vector<double> np_interp(const std::vector<double>& x, const std::vector<double>& xp,
                              const std::vector<double>& fp);
// _line_at：line 可為負數（-1 = 最後一條線）
std::vector<double> _line_at(const Staff& staff, int line, const std::vector<double>& x);

Page page_channels(const InputPredictions& predictions, double unit_size);

// _remap 後 transpose(2,0,1)：回傳 [5, rows, cols] float32（列優先）
std::vector<float> _remap(const Page& page, const std::vector<double>& map_x,
                          const std::vector<double>& map_y, int rows, int cols);

// _rows：crop_height x len(x)，列優先
std::vector<double> _rows(const Staff& upper, const Staff& lower, const std::vector<double>& x);

// [5, 96, 96]
std::vector<float> pair_crop(const Page& page, const Staff& upper, const Staff& lower);

bool overlaps_horizontally(const Staff& upper, const Staff& lower);
std::vector<Pair> vertical_pairs(const std::vector<StaffPtr>& staffs);

struct PageInputs {
  std::vector<Pair> pairs;
  std::vector<float> crops;  // [N, 5, 96, 96]
  // 只有 pairs 非空時才會建立 page（給比對用）
  std::shared_ptr<Page> page;
  double unit_size = 0;
};
PageInputs page_inputs(const InputPredictions& predictions, const std::vector<StaffPtr>& staffs);

class StaffRelationModel {
 public:
  explicit StaffRelationModel(const std::string& path);
  // crops：[n, 5, H, W]；feats：[n, 5] 或 nullptr。回傳 softmax 機率
  Probabilities predict(const std::vector<float>& crops, int n, int height, int width,
                        const std::vector<float>* feats = nullptr);

 private:
  std::unique_ptr<Ort::Session> session_;
};

StaffRelationModel& get_model(const std::string& path);

std::vector<int> _select_grand_staffs(const std::vector<Pair>& pairs, const Probabilities& probabilities);
StaffPtr _merge_grand_staff(const StaffPtr& upper, const StaffPtr& lower);
// extra_grand：【拍譜成聲擴充】額外當成大譜表的 pairs 索引（rescue_grand_staffs 的結果）；
// 空的時候與 homr 1.0.0 完全相同。
std::vector<MultiStaff> group_staffs(const std::vector<StaffPtr>& staffs, const std::vector<Pair>& pairs,
                                     const Probabilities& probabilities, const std::vector<int>& extra_grand = {});

// ---- 水平方向（同一行被切成兩段的譜表）----
double _center_at(const Staff& staff, double x);
double _offset(const Staff& left, const Staff& right);
bool is_same_row(const Staff& left, const Staff& right);
std::vector<Pair> horizontal_pairs(const std::vector<StaffPtr>& staffs);
// [5, 40, 192]
std::vector<float> horizontal_crop(const Page& page, const Staff& left, const Staff& right);
std::vector<float> horizontal_pair_features(const Staff& left, const Staff& right);
StaffPtr join_pieces(const Staff& left, const Staff& right);
std::vector<StaffPtr> join_staff_pieces(const std::vector<StaffPtr>& staffs, const std::vector<Pair>& pairs,
                                        const Probabilities& probabilities);

// join_pieces_with_model 的中間結果（給比對用）
struct PiecesTrace {
  std::vector<Pair> pairs;
  std::vector<float> crops;     // [N, 5, 40, 192]
  std::vector<float> features;  // [N, 5]
  Probabilities probabilities;
  std::shared_ptr<Page> page;
};
std::vector<StaffPtr> join_pieces_with_model(const InputPredictions& predictions,
                                             const std::vector<StaffPtr>& staffs,
                                             PiecesTrace* trace = nullptr);

}  // namespace homr::staff_relations
