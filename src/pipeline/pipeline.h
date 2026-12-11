// homr C++ 移植：整條辨識管線的對外介面（iOS bridge 只依賴這個檔）。
#pragma once

#include <functional>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace homr {

struct PipelineOptions {
  bool segnet_use_coreml = false;   // segnet 走 CoreML EP（iOS 加速用；Mac 比對時關閉）
  bool encoder_use_coreml = false;  // transformer encoder 走 CoreML EP
  int metronome_bpm = 0;            // >0 時在 MusicXML 加上速度標記
  // 【拍譜成聲擴充】丟掉夾在正常譜表之間的短「假譜表」（DetectOptions 同名開關）。
  // App 預設開啟以保留原有行為；與 Python homr 1.0.0 忠實比對時要關閉（homr_cli --no-drop-short）。
  bool drop_short_interleaved_staffs = true;
  // 【拍譜成聲擴充】大譜表補救（DetectOptions 同名開關，見 geom/grand_staff_rescue.h）：
  // staff_relations 模型把鋼琴大譜表判成「同一系統但非大譜表」時，以左側大括號等證據補判。
  // App 預設開啟；與 Python homr 1.0.0 忠實比對時要關閉（homr_cli --no-grand-rescue 或 HOMR_GRAND_RESCUE=0）。
  bool rescue_grand_staffs = true;
  // 【拍譜成聲擴充】單行容錯：某一行譜表在 prepare_staff_image／transformer／read_numbers 等步驟丟出例外時，
  // 只略過那一行（記在 MultiPageResult::skipped_staffs），其他行照常輸出；整頁每一行都失敗才當成這頁失敗。
  // homr 原版（Python 1.0.0）是整頁失敗。App 預設開啟；與 Python 忠實比對時要關閉
  // （homr_cli --no-skip-failed-staffs 或 HOMR_SKIP_FAILED_STAFFS=0）。
  bool skip_failed_staffs = true;
};

// 【拍譜成聲擴充】因例外而略過的一行譜表（PipelineOptions::skip_failed_staffs）
struct SkippedStaff {
  int page = 0;         // 頁（0 起算）
  int line = 0;         // transformer 呼叫序號（1 起算，與進度訊息「辨識第 N 行譜」相同）
  int system = 0;       // 該頁的系統（MultiStaff）序號（0 起算，由上而下）
  int staff = 0;        // 系統內的 staff 序號（0 起算；大譜表算一個 staff）
  bool filled_with_rests = false;  // true：同系統其他 staff 有結果，這個聲部以整小節休止補齊；
                                   // false：整個系統都沒有結果，所有聲部都略過這個系統
  std::string reason;   // 例外訊息
};

// stage：目前步驟名稱（給 UI 顯示），fraction：0~1 整體進度
using ProgressCallback = std::function<void(const std::string& stage, float fraction)>;

struct NoStaffDetectedError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// 輸入一張 BGR 照片（CV_8UC3），回傳 MusicXML 字串。
// 對應 Python homr.main.process_image（不含 title 偵測）。
std::string process_image(const cv::Mat& bgr, const PipelineOptions& options = {},
                          const ProgressCallback& progress = nullptr);

// 多頁辨識結果
struct MultiPageResult {
  std::string musicxml;
  std::vector<int> skipped_pages;           // 找不到五線譜而略過的頁（0 起算）
  std::vector<std::string> skipped_reasons; // 與 skipped_pages 對應
  std::vector<SkippedStaff> skipped_staffs; // 【拍譜成聲擴充】辨識出錯而略過的行（只在 skip_failed_staffs 開啟時）
};

// 多張照片（依樂譜頁序）辨識後合併成一份 MusicXML。
// 合併方式：各頁辨識出的聲部 token（尚未清理）依聲部序號串接，最後統一做
// clean_up_voice 與 generate_xml，等同所有譜表都在同一頁；調號／拍號自然延續到下一頁
// （Python 1.0.0 run_homr 是逐頁 generate_xml(inherited_times=上一頁 last_time_signatures) 再用 relieur
//  合併 MusicXML；token 層合併本來就延續拍號，效果相同，所以不需要 inherited_times）。
// 聲部對應與原版 homr relieur 相同（依序號）；某頁聲部較少時，缺的聲部以整小節休止補齊
// （開頭放該聲部在其他頁的譜號，對應 1.0.0 _measure_rests_like 的 clefs）。
// 找不到五線譜的頁會略過（記在 skipped_pages）；全部失敗才丟 NoStaffDetectedError。
// 只有一頁時，結果與 process_image 完全相同。
MultiPageResult process_images(const std::vector<cv::Mat>& pages, const PipelineOptions& options = {},
                               const ProgressCallback& progress = nullptr);

// 同上，但逐頁載入（load_page(i) 回傳第 i 頁 BGR 影像），處理完即釋放，避免多張高解析照片同時佔記憶體。
// load_page 回傳空 Mat 視為無法讀取，丟 std::runtime_error。
MultiPageResult process_images(int page_count, const std::function<cv::Mat(int)>& load_page,
                               const PipelineOptions& options = {},
                               const ProgressCallback& progress = nullptr);

}  // namespace homr
