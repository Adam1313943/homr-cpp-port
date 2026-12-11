// homr C++ 移植：對應 homr/transformer/decoder_inference.py
#include "tok/decoder_inference.h"

#include <stdexcept>

namespace homr {

namespace {

// numpy argmax：第一個最大值
int64_t argmax(const float* p, size_t n) {
  size_t best = 0;
  for (size_t i = 1; i < n; ++i)
    if (p[i] > p[best]) best = i;
  return static_cast<int64_t>(best);
}

const std::string& detokenize(int64_t token, const TokenDict& vocab) {
  if (token < 0 || static_cast<size_t>(token) >= vocab.size()) throw std::out_of_range("token out of vocab");
  return vocab.tokens[static_cast<size_t>(token)];
}

}  // namespace

ScoreDecoder::ScoreDecoder(std::unique_ptr<Ort::Session> net, const TransformerConfig& config)
    : net_(std::move(net)), config_(config) {
  output_names_ = {"out_rhythms", "out_pitchs", "out_lifts", "out_positions",
                   "out_articulations", "out_slurs", "attention"};
}

std::vector<EncodedSymbol> ScoreDecoder::generate(const std::vector<float>& context, int64_t context_len,
                                                  const std::function<void(const DecoderStepDebug&)>& on_step) {
  const auto& vocab = config_.vocab();
  const int heads = config_.decoder_heads;
  const int head_dim = config_.decoder_dim / heads;
  const int n_cache = config_.decoder_depth * 4;
  const int64_t dim = config_.decoder_dim;

  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::AllocatorWithDefaultOptions alloc;

  // 輸入名稱（固定順序）
  std::vector<std::string> in_name_str = {"rhythms", "pitchs", "lifts", "articulations", "slurs", "context",
                                          "cache_len"};
  std::vector<std::string> out_name_str = output_names_;
  for (int i = 0; i < n_cache; ++i) {
    in_name_str.push_back("cache_in" + std::to_string(i));
    out_name_str.push_back("cache_out" + std::to_string(i));
  }
  std::vector<const char*> in_names, out_names;
  for (auto& s : in_name_str) in_names.push_back(s.c_str());
  for (auto& s : out_name_str) out_names.push_back(s.c_str());

  // init_cache：形狀 (1, heads, 0, head_dim) 的空 fp32 張量
  std::vector<Ort::Value> cache;
  const int64_t cache_shape[4] = {1, heads, 0, head_dim};
  for (int i = 0; i < n_cache; ++i) cache.push_back(Ort::Value::CreateTensor<float>(alloc, cache_shape, 4));

  // start_tokens = [[1]]、nonote_tokens = [[0]]
  int64_t x_rhythm = config_.bos_token, x_pitch = config_.nonote_token, x_lift = config_.nonote_token,
          x_articulation = config_.nonote_token, x_slur = config_.nonote_token;
  std::vector<float> context_reduced(context.begin(), context.begin() + dim);  // context[:, :1]

  std::vector<EncodedSymbol> symbols;
  last_steps_ = 0;
  const int64_t tok_shape[2] = {1, 1};
  const int64_t one_shape[1] = {1};
  for (int step = 0; step < config_.max_seq_len; ++step) {
    int64_t cache_len = step;
    const std::vector<float>& ctx = step == 0 ? context : context_reduced;
    const int64_t ctx_shape[3] = {1, step == 0 ? context_len : 1, dim};

    std::vector<Ort::Value> inputs;
    inputs.reserve(7 + n_cache);
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem, &x_rhythm, 1, tok_shape, 2));
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem, &x_pitch, 1, tok_shape, 2));
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem, &x_lift, 1, tok_shape, 2));
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem, &x_articulation, 1, tok_shape, 2));
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem, &x_slur, 1, tok_shape, 2));
    inputs.push_back(Ort::Value::CreateTensor<float>(mem, const_cast<float*>(ctx.data()), ctx.size(), ctx_shape, 3));
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem, &cache_len, 1, one_shape, 1));
    for (auto& c : cache) inputs.push_back(std::move(c));

    auto outputs = net_->Run(Ort::RunOptions{nullptr}, in_names.data(), inputs.data(), inputs.size(),
                             out_names.data(), out_names.size());
    ++last_steps_;

    // Greedy decoding：每個輸出取最大 logit（輸出形狀 [1,1,N]，取最後一個時間步）
    int64_t samples[6];
    DecoderStepDebug dbg;
    for (int k = 0; k < 6; ++k) {
      auto info = outputs[k].GetTensorTypeAndShapeInfo();
      auto shape = info.GetShape();
      size_t n = static_cast<size_t>(shape.back());
      size_t total = info.GetElementCount();
      const float* p = outputs[k].GetTensorData<float>() + (total - n);
      samples[k] = argmax(p, n);
      if (on_step) dbg.logits.emplace_back(p, p + n);
    }
    const int64_t rhythm_sample = samples[0], pitch_sample = samples[1], lift_sample = samples[2],
                  position_sample = samples[3], articulation_sample = samples[4], slur_sample = samples[5];
    const float* att = outputs[6].GetTensorData<float>();
    size_t att_n = outputs[6].GetTensorTypeAndShapeInfo().GetElementCount();
    if (on_step) {
      dbg.step = step;
      dbg.attention.assign(att, att + att_n);
      on_step(dbg);
    }

    cache.clear();
    for (int i = 0; i < n_cache; ++i) cache.push_back(std::move(outputs[7 + i]));

    if (rhythm_sample == config_.eos_token) break;

    std::optional<std::pair<double, double>> coordinates;
    if (att_n >= 2) coordinates = std::make_pair(static_cast<double>(att[0]), static_cast<double>(att[1]));
    symbols.emplace_back(detokenize(rhythm_sample, vocab.rhythm), detokenize(pitch_sample, vocab.pitch),
                         detokenize(lift_sample, vocab.lift), detokenize(articulation_sample, vocab.articulation),
                         detokenize(slur_sample, vocab.slur), detokenize(position_sample, vocab.position),
                         coordinates);

    x_lift = lift_sample;
    x_pitch = pitch_sample;
    x_rhythm = rhythm_sample;
    x_articulation = articulation_sample;
    x_slur = slur_sample;
  }
  return symbols;
}

std::unique_ptr<ScoreDecoder> get_decoder(const TransformerConfig& config) {
  std::string path = config.decoder_path.empty() ? models_dir() + "/decoder.onnx" : config.decoder_path;
  return std::make_unique<ScoreDecoder>(make_session(path, false), config);
}

}  // namespace homr
