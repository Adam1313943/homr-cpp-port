# seg 模組：前處理（autocrop / resize / CLAHE）+ segnet 分割 + 雜訊過濾。
add_library(homr_seg STATIC
  autocrop.cpp
  resize.cpp
  color_adjust.cpp
  inference_segnet.cpp
  noise_filtering.cpp
  preprocess.cpp
)
target_link_libraries(homr_seg PUBLIC homr_common)
# PIL 重採樣係數以 double 計算，關閉 FMA 收縮以對齊 Pillow 的建置
set_source_files_properties(resize.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

add_executable(seg_compare ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/seg/seg_compare.cpp)
target_link_libraries(seg_compare homr_seg)
