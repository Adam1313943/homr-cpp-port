// homr C++ 移植：整條辨識管線（對齊 homr v1.0.0）。
// 對應 Python homr.main.process_image（不含 title 偵測）＋ homr.staff_parsing.parse_staffs / parse_staff_image。
// 流程：load_and_preprocess_predictions → detect_single_staffs → group_staffs（staff_relations）
//       → repair_systems → parse_staffs（prepare_staff_image → parse_staff_tromr → read_numbers
//       → image_coordinates）→ generate_xml。
// 多頁合併為本專案新增（原版以 relieur 在 MusicXML 層合併，此處改在 token 層合併）。
#include "pipeline/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <new>
#include <map>
#include <memory>
#include <mutex>

#include "geom/detect_staffs.h"
#include "geom/staff_parsing.h"
#include "geom/staff_regions.h"
#include "geom/system_repair.h"
#include "seg/preprocess.h"
#include "tok/music_xml_generator.h"
#include "tok/number_recognition.h"
#include "tok/staff2score.h"
#include "tok/staff_parsing_tokens.h"
#include "tok/staff_parsing_tromr.h"

namespace homr {

namespace {

// transformer session 建立成本高（約 0.2 s＋暖機），整個 App 共用一份。
Staff2Score& shared_staff2score(bool encoder_use_coreml) {
  static std::mutex m;
  static std::unique_ptr<Staff2Score> instance;
  static bool instance_coreml = false;
  std::lock_guard<std::mutex> lock(m);
  if (!instance || instance_coreml != encoder_use_coreml) {
    instance = std::make_unique<Staff2Score>(encoder_use_coreml);
    instance_coreml = encoder_use_coreml;
  }
  return *instance;
}

// Python staff_parsing._get_symbol_center
std::optional<cv::Point2d> get_symbol_center(const EncodedSymbol& symbol) {
  if (!symbol.coordinates || symbol.rhythm.rfind("chord", 0) == 0) return std::nullopt;
  auto [x, y] = *symbol.coordinates;
  if (std::isnan(x) || std::isnan(y)) return std::nullopt;
  return cv::Point2d(x, y);
}

// read_numbers 需要的 staff 資訊：取自 prepare_staff_image 回傳的 staff（staff 影像座標）
NumberStaff number_staff_of(const Staff& staff) {
  NumberStaff out;
  out.grid_y.reserve(staff.grid.size());
  for (const auto& point : staff.grid) out.grid_y.push_back(point.y);
  for (const auto& symbol : staff.symbols)
    if (symbol->kind() == SymbolKind::BarLine) out.barline_x.push_back(symbol->center.x);
  out.is_grandstaff = staff.is_grandstaff;
  return out;
}

// 一頁的辨識結果：各聲部尚未 clean_up_voice 的 token，以及各聲部是否為大譜表
struct PageVoices {
  std::vector<std::vector<EncodedSymbol>> raw_voices;
  SystemLayout layout;
  std::vector<SkippedStaff> skipped_staffs;  // page 欄位由 process_images 填
};

// 【拍譜成聲擴充】單行容錯（PipelineOptions::skip_failed_staffs）：處理完所有行後，
// 把失敗的行補成不會讓聲部錯位的內容。
// - 同一系統（staff_index）還有其他 staff 有結果：失敗的聲部當成「隱藏的 staff」，
//   和 Python parse_staffs 處理系統中缺少的 staff 一樣用 _measure_rests_like 補整小節休止
//   （小節數跟著同系統第一個有結果的 staff），開頭放這個聲部在本頁其他系統的譜號。
// - 整個系統都失敗：不補，assemble_voices 會讓每個聲部都略過這個系統，聲部之間仍然對齊。
void fill_failed_staffs(const VoicePlan& plan, std::map<std::pair<int, int>, std::vector<EncodedSymbol>>& results,
                        std::vector<std::pair<std::pair<int, int>, size_t>> failed,  // (key, skipped index)
                        std::vector<SkippedStaff>& skipped) {
  std::map<std::pair<int, int>, std::vector<EncodedSymbol>> fills;
  for (const auto& [key, skipped_index] : failed) {
    const auto [staff_index, voice] = key;
    const std::vector<EncodedSymbol>* first_shown = nullptr;
    for (int v : plan.parts.at(static_cast<size_t>(staff_index))) {
      auto it = results.find({staff_index, v});
      if (it != results.end()) {
        first_shown = &it->second;
        break;
      }
    }
    if (!first_shown) continue;  // 整個系統都沒有結果
    std::vector<EncodedSymbol> clefs;
    for (const auto& [k, value] : results)
      if (k.second == voice) {
        clefs = leading_signs(value, {"clef"});
        break;
      }
    fills[key] = measure_rests_like(*first_shown, plan.layout.at(static_cast<size_t>(voice)), clefs);
    skipped[skipped_index].filled_with_rests = true;
  }
  for (auto& [key, value] : fills) results[key] = std::move(value);
}

// 單頁辨識。progress 的 fraction 為本頁內 0~1。
PageVoices recognize_page(const cv::Mat& bgr, const PipelineOptions& options,
                          const ProgressCallback& report) {
  // 1. 前處理＋分割（load_and_preprocess_predictions）
  report("影像前處理與符號分割", 0.02f);
  SegOptions seg_opt;
  seg_opt.use_coreml = options.segnet_use_coreml;
  SegDetail seg = load_and_preprocess_predictions_detail(bgr, seg_opt);
  InputPredictions predictions = seg.filtered;

  // 2. 譜表與符號偵測（detect_single_staffs），再以 staff_relations 模型分組（group_staffs）
  report("偵測五線譜與音符", 0.40f);
  DetectOptions detect_opt;
  detect_opt.drop_short_interleaved_staffs = options.drop_short_interleaved_staffs;
  detect_opt.rescue_grand_staffs = options.rescue_grand_staffs;
  SingleStaffs single;
  try {
    single = detect_single_staffs(predictions, detect_opt);
  } catch (const std::runtime_error& e) {
    throw NoStaffDetectedError(e.what());  // Python：NoStaffDetectedError（找不到音符／譜號／譜表）
  }
  if (single.staffs.empty()) throw NoStaffDetectedError("No staffs found");
  std::vector<MultiStaff> multi_staffs = group_staffs(predictions, single.staffs, nullptr, detect_opt);
  if (multi_staffs.empty()) throw NoStaffDetectedError("No staffs found");
  multi_staffs = repair_systems(std::move(multi_staffs));
  const cv::Mat& image = predictions.preprocessed;

  // 3. parse_staffs：每個 staff 拉直後送進 transformer
  std::vector<SystemLayout> layouts;
  for (const auto& row : multi_staffs) layouts.push_back(_layout(row));
  VoicePlan plan = plan_voices(layouts);

  std::vector<MultiStaff> systems;  // 與 plan 的 staff_index 對應
  if (plan.broken_apart) {
    for (const auto& row : multi_staffs)
      for (auto& single : row.break_apart()) systems.push_back(std::move(single));
  } else {
    systems = multi_staffs;
  }
  StaffRegions regions(systems);

  Staff2Score& inference = shared_staff2score(options.encoder_use_coreml);
  std::map<std::pair<int, int>, std::vector<EncodedSymbol>> results;
  std::vector<std::pair<std::pair<int, int>, size_t>> failed;  // 【拍譜成聲擴充】單行容錯
  std::vector<SkippedStaff> skipped;
  const int total = static_cast<int>(plan.calls.size());
  for (int i = 0; i < total; ++i) {
    const auto& call = plan.calls[i];
    report("辨識第 " + std::to_string(i + 1) + "/" + std::to_string(total) + " 行譜",
           0.45f + 0.5f * static_cast<float>(i) / std::max(total, 1));
    const MultiStaff& row = multi_staffs[call.orig_system];
    const Staff& staff = *row.staffs[call.orig_staff];

    // parse_staff_image：prepare_staff_image → parse_staff_tromr → read_numbers → image_coordinates
    auto parse_staff_image = [&]() {
      PreparedStaff prepared = prepare_staff_image(i, staff, image, regions);
      const Staff& transformed = *prepared.transformed_staff;
      std::vector<EncodedSymbol> result = predict_best(inference, prepared.image, transformed.is_grandstaff);
      result = read_numbers(prepared.image, std::move(result), number_staff_of(transformed));
      for (auto& symbol : result) {
        if (auto center = get_symbol_center(symbol)) {
          cv::Point2d p = seg.to_input_image(prepared.to_page(*center));
          symbol.image_coordinates = std::make_pair(p.x, p.y);
        }
      }
      return result;
    };
    std::vector<EncodedSymbol> result;
    if (!options.skip_failed_staffs) {
      result = parse_staff_image();  // homr 原有行為：例外直接往外丟，整頁失敗
    } else {
      // 【拍譜成聲擴充】單行容錯：記錄後略過這一行（記憶體不足照樣往外丟）
      try {
        result = parse_staff_image();
      } catch (const std::bad_alloc&) {
        throw;
      } catch (const std::exception& e) {
        SkippedStaff info;
        info.line = i + 1;
        info.system = call.orig_system;
        info.staff = call.orig_staff;
        info.reason = e.what();
        std::fprintf(stderr, "homr: warning: skipping staff %d/%d (system %d, staff %d): %s\n", i + 1, total,
                     call.orig_system, call.orig_staff, e.what());
        failed.push_back({{call.staff_index, call.voice}, skipped.size()});
        skipped.push_back(std::move(info));
        continue;
      }
    }
    if (result.empty()) continue;  // Skipping empty staff
    results[{call.staff_index, call.voice}] = std::move(result);
  }
  if (!failed.empty()) {
    if (results.empty()) {
      // 每一行都失敗（或其餘都是空的）：這頁失敗。多頁時會被當成略過的頁。
      throw NoStaffDetectedError("all staffs failed to parse (" + std::to_string(failed.size()) + "/" +
                                 std::to_string(total) + "), first error: " + skipped.front().reason);
    }
    fill_failed_staffs(plan, results, failed, skipped);
  }
  return {assemble_voices(plan, results, /*clean_up=*/false), plan.layout, std::move(skipped)};
}

// 多頁合併：依聲部序號串接，缺的聲部用整小節休止補齊，最後統一清理。
std::vector<std::vector<EncodedSymbol>> merge_pages(const std::vector<PageVoices>& pages) {
  size_t number_of_voices = 0;
  SystemLayout layout;  // 取聲部最多那頁的版面
  for (const auto& page : pages) {
    if (page.raw_voices.size() > number_of_voices) {
      number_of_voices = page.raw_voices.size();
      layout = page.layout;
    }
  }
  std::vector<std::vector<EncodedSymbol>> voices(number_of_voices);
  for (const auto& page : pages) {
    for (size_t v = 0; v < number_of_voices; ++v) {
      if (v < page.raw_voices.size()) {
        const auto& src = page.raw_voices[v];
        voices[v].insert(voices[v].end(), src.begin(), src.end());
      } else if (!page.raw_voices.empty()) {
        // 這頁沒有這個聲部：照第一個聲部的小節線補整小節休止，維持各聲部小節對齊
        // 1.0.0 的 _measure_rests_like 開頭放隱藏聲部的譜號：取這個聲部在其他頁的開頭譜號
        bool is_grandstaff = v < layout.size() && layout[v];
        std::vector<EncodedSymbol> clefs;
        for (const auto& other : pages) {
          if (v < other.raw_voices.size() && !other.raw_voices[v].empty()) {
            clefs = leading_signs(other.raw_voices[v], {"clef"});
            break;
          }
        }
        auto rests = measure_rests_like(page.raw_voices[0], is_grandstaff, clefs);
        voices[v].insert(voices[v].end(), rests.begin(), rests.end());
        voices[v].emplace_back("newline");
      }
    }
  }
  for (auto& voice : voices) voice = clean_up_voice(voice);
  return voices;
}

}  // namespace

MultiPageResult process_images(const std::vector<cv::Mat>& pages, const PipelineOptions& options,
                               const ProgressCallback& progress) {
  return process_images(
      static_cast<int>(pages.size()), [&pages](int i) { return pages[i]; }, options, progress);
}

MultiPageResult process_images(int page_count, const std::function<cv::Mat(int)>& load_page,
                               const PipelineOptions& options, const ProgressCallback& progress) {
  MultiPageResult out;
  std::vector<PageVoices> recognized;
  const int n = page_count;
  for (int p = 0; p < n; ++p) {
    auto page_report = [&](const std::string& stage, float fraction) {
      if (!progress) return;
      std::string prefix = n > 1 ? "第 " + std::to_string(p + 1) + "/" + std::to_string(n) + " 頁・" : "";
      progress(prefix + stage, 0.97f * (static_cast<float>(p) + fraction) / static_cast<float>(n));
    };
    try {
      cv::Mat page = load_page(p);
      if (page.empty()) throw std::runtime_error("cannot read page " + std::to_string(p + 1));
      recognized.push_back(recognize_page(page, options, page_report));
      for (auto& info : recognized.back().skipped_staffs) {
        info.page = p;
        out.skipped_staffs.push_back(info);
      }
    } catch (const NoStaffDetectedError& e) {
      out.skipped_pages.push_back(p);
      out.skipped_reasons.push_back(e.what());
    }
  }
  if (recognized.empty()) {
    throw NoStaffDetectedError(out.skipped_reasons.empty() ? "No pages" : out.skipped_reasons.front());
  }

  if (progress) progress("產生 MusicXML", 0.97f);
  XmlGeneratorArguments args;
  if (options.metronome_bpm > 0) args.metronome = options.metronome_bpm;
  out.musicxml = generate_xml(args, merge_pages(recognized), "");
  if (progress) progress("完成", 1.0f);
  return out;
}

std::string process_image(const cv::Mat& bgr, const PipelineOptions& options,
                          const ProgressCallback& progress) {
  return process_images({bgr}, options, progress).musicxml;
}

}  // namespace homr
