// homr C++ 移植：對應 homr/transformer/configs.py（只保留推論需要的設定）。
#pragma once

#include <string>

#include "tok/vocabulary.h"

namespace homr {

struct TransformerConfig {
  int channels = 1;
  int patch_size = 16;
  int max_height = 256;
  int max_width = 1280;
  int max_seq_len = 608;
  int pad_token = 0;
  int bos_token = 1;
  int eos_token = 2;
  int nonote_token = 0;
  int encoder_dim = 512;
  int decoder_dim = 512;
  int decoder_depth = 8;
  int decoder_heads = 8;
  bool use_coreml_encoder = false;
  // 模型檔（Python FilePaths.encoder_path／decoder_path 的 fp32 版本）
  std::string encoder_path;  // 空字串 = models_dir()/encoder.onnx
  std::string decoder_path;  // 空字串 = models_dir()/decoder.onnx
  const Vocabulary& vocab() const { return vocabulary(); }
};

}  // namespace homr
