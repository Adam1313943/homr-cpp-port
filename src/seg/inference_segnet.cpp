// 對應 homr/segmentation/inference_segnet.py（不含 cache）
#include "seg/inference_segnet.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>

#include "common/onnx.h"

namespace homr {

namespace {
SegnetOutputHook g_hook = nullptr;
}

void set_segnet_output_hook(SegnetOutputHook hook) { g_hook = hook; }

Segnet::Segnet(bool use_coreml) {
  const std::string path = models_dir() + "/" + kSegnetModelFile;
  if (use_coreml) {
    try {
      session_ = make_session(path, true);
    } catch (const std::exception&) {
      session_ = make_session(path, false);  // 對應 Python 的 fallback 到 CPU
    }
  } else {
    session_ = make_session(path, false);
  }
  Ort::AllocatorWithDefaultOptions alloc;
  input_name_ = session_->GetInputNameAllocated(0, alloc).get();
  output_name_ = session_->GetOutputNameAllocated(0, alloc).get();
}

std::vector<Ort::Float16_t> Segnet::run(const std::vector<Ort::Float16_t>& input, int64_t n,
                                        int64_t win_size) {
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const int64_t shape[4] = {n, 3, win_size, win_size};
  auto tensor = Ort::Value::CreateTensor<Ort::Float16_t>(
      mem, const_cast<Ort::Float16_t*>(input.data()), input.size(), shape, 4);
  const char* in_names[] = {input_name_.c_str()};
  const char* out_names[] = {output_name_.c_str()};
  auto outs = session_->Run(Ort::RunOptions{nullptr}, in_names, &tensor, 1, out_names, 1);
  auto& o = outs[0];
  const size_t count = o.GetTensorTypeAndShapeInfo().GetElementCount();
  const Ort::Float16_t* p = o.GetTensorData<Ort::Float16_t>();
  return std::vector<Ort::Float16_t>(p, p + count);
}

Segnet& segnet_instance(bool use_coreml) {
  static std::once_flag flag;
  static std::unique_ptr<Segnet> inst;
  std::call_once(flag, [&] { inst = std::make_unique<Segnet>(use_coreml); });
  return *inst;
}

cv::Mat extract_patch(const cv::Mat& gray, int y, int x, int win_size) {
  const int h = gray.rows, w = gray.cols;
  cv::Mat patch(win_size, win_size, CV_8UC1, cv::Scalar(255));
  int y0 = std::max(y, 0);
  int x0 = std::max(x, 0);
  int y1 = std::min(y + win_size, h);
  int x1 = std::min(x + win_size, w);
  if (y1 > y0 && x1 > x0) {
    gray(cv::Range(y0, y1), cv::Range(x0, x1)).copyTo(patch(cv::Rect(0, 0, x1 - x0, y1 - y0)));
  }
  return patch;
}

cv::Mat merge_patches(const std::vector<cv::Mat>& patches, cv::Size image_shape, int win_size,
                      int step_size) {
  const int H = image_shape.height, W = image_shape.width;
  cv::Mat reconstructed(H, W, CV_32F, cv::Scalar(0));
  cv::Mat weight(H, W, CV_32F, cv::Scalar(0));
  size_t idx = 0;
  for (int iy = 0; iy < H; iy += step_size) {
    int y = std::min(iy, H - win_size);
    int y0 = std::max(y, 0);
    int y1 = std::min(y + win_size, H);
    for (int ix = 0; ix < W; ix += step_size) {
      int x = std::min(ix, W - win_size);
      int x0 = std::max(x, 0);
      int x1 = std::min(x + win_size, W);
      const cv::Mat& patch = patches[idx];
      const int ph = y1 - y0, pw = x1 - x0;
      for (int r = 0; r < ph; ++r) {
        const int32_t* pr = patch.ptr<int32_t>(r);
        float* rr = reconstructed.ptr<float>(y0 + r) + x0;
        float* wr = weight.ptr<float>(y0 + r) + x0;
        for (int c = 0; c < pw; ++c) {
          rr[c] += static_cast<float>(pr[c]);
          wr[c] += 1.0f;
        }
      }
      ++idx;
    }
  }
  // weight[weight == 0] = 1; reconstructed /= weight; astype(int64)（向 0 截斷）
  cv::Mat merged(H, W, CV_32S);
  for (int r = 0; r < H; ++r) {
    const float* rr = reconstructed.ptr<float>(r);
    const float* wr = weight.ptr<float>(r);
    int32_t* mr = merged.ptr<int32_t>(r);
    for (int c = 0; c < W; ++c) {
      float wv = wr[c] == 0.0f ? 1.0f : wr[c];
      mr[c] = static_cast<int32_t>(rr[c] / wv);
    }
  }
  return merged;
}

// np.argmax(out, axis=0)：out 為 (6, win, win) fp16；平手取第一個，NaN 視為最大（取第一個 NaN）
cv::Mat argmax_channels(const Ort::Float16_t* out, int channels, int win_size) {
  const size_t plane = static_cast<size_t>(win_size) * win_size;
  cv::Mat res(win_size, win_size, CV_32S);
  int32_t* rp = res.ptr<int32_t>();
  std::vector<float> f(plane * channels);
  for (size_t i = 0; i < f.size(); ++i) f[i] = static_cast<float>(out[i]);
  for (size_t i = 0; i < plane; ++i) {
    int best = 0;
    float bv = f[i];
    if (!std::isnan(bv)) {
      for (int c = 1; c < channels; ++c) {
        float v = f[c * plane + i];
        if (std::isnan(v)) {
          best = c;
          break;
        }
        if (v > bv) {
          bv = v;
          best = c;
        }
      }
    }
    rp[i] = best;
  }
  return res;
}

SegnetResult inference(const cv::Mat& image_org, bool use_coreml, int batch_size, int step_size,
                       int win_size) {
  CV_Assert(image_org.type() == CV_8UC1);
  if (step_size < 0) step_size = win_size / 2;
  Segnet& net = segnet_instance(use_coreml);

  SegnetResult result;
  const int h = image_org.rows, w = image_org.cols;
  const size_t patch_elems = static_cast<size_t>(3) * win_size * win_size;
  const size_t plane = static_cast<size_t>(win_size) * win_size;

  std::vector<cv::Mat> data;
  std::vector<Ort::Float16_t> batch;
  int64_t batch_n = 0;
  batch.reserve(patch_elems * batch_size);

  auto flush = [&]() {
    auto t0 = std::chrono::steady_clock::now();
    auto out = net.run(batch, batch_n, win_size);
    result.segnet_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (g_hook) g_hook(out, batch_n);
    const size_t channels = out.size() / (static_cast<size_t>(batch_n) * plane);
    for (int64_t i = 0; i < batch_n; ++i) {
      data.push_back(argmax_channels(out.data() + i * channels * plane, static_cast<int>(channels),
                                     win_size));
    }
    batch.clear();
    batch_n = 0;
  };

  for (int y_loop = 0; y_loop < std::max(h, win_size); y_loop += step_size) {
    int y = std::min(y_loop, h - win_size);
    for (int x_loop = 0; x_loop < std::max(w, win_size); x_loop += step_size) {
      int x = std::min(x_loop, w - win_size);
      cv::Mat hop = extract_patch(image_org, y, x, win_size);
      // GRAY2BGR → 三通道相同；float32 → float16（0..255 整數在 fp16 可精確表示）
      const size_t base = batch.size();
      batch.resize(base + patch_elems);
      for (size_t i = 0; i < plane; ++i) {
        Ort::Float16_t v(static_cast<float>(hop.data[i]));
        batch[base + i] = v;
        batch[base + plane + i] = v;
        batch[base + 2 * plane + i] = v;
      }
      ++batch_n;
      if (batch_n == batch_size) flush();
    }
  }
  if (batch_n > 0) flush();

  cv::Mat merged = merge_patches(data, cv::Size(w, h), win_size, step_size);
  auto eq = [&](int k) {
    cv::Mat m = (merged == k);  // 0/255
    m /= 255;
    return m;
  };
  result.stems_rests = eq(1);
  result.notehead = eq(2);
  result.clefs_keys = eq(3);
  result.staff = eq(4);
  result.symbols = eq(5);
  result.merged = merged;
  return result;
}

}  // namespace homr
