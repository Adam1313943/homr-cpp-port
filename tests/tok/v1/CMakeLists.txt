# T1–T3（homr 1.0.0 的 tok 更新）獨立測試專案。
# 這裡用頂層 CMake 取得 homr_common（不編其他模組），再自行編需要的 tok 原始碼。
#   cmake -S tests/tok/v1 -B build-tok1 -G Ninja && cmake --build build-tok1
#   HOMR_MODELS_DIR=<workspace>/models_v1 build-tok1/tok_v1_compare
cmake_minimum_required(VERSION 3.20)
project(tok_v1_tests CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(HOMR_MODULES "none" CACHE STRING "" FORCE)
set(CORE ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
add_subdirectory(${CORE} core)

set(TOK ${CORE}/src/tok)
add_library(homr_tok_v1 STATIC
  ${TOK}/vocabulary.cpp
  ${TOK}/encoder_inference.cpp
  ${TOK}/decoder_inference.cpp
  ${TOK}/staff2score.cpp
  ${TOK}/staff_parsing_tromr.cpp
  ${TOK}/triplet_restoration.cpp
  ${TOK}/staff_parsing_tokens.cpp
  ${TOK}/number_recognition.cpp
)
target_link_libraries(homr_tok_v1 PUBLIC homr_common)

add_executable(tok_v1_compare ${CMAKE_CURRENT_SOURCE_DIR}/tok_v1_compare.cpp)
target_link_libraries(tok_v1_compare homr_tok_v1)
