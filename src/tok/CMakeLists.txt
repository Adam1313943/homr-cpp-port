# homr C++ 移植：tok 模組（transformer 辨識 + token 後處理 + MusicXML 產生）
add_library(homr_tok STATIC
  vocabulary.cpp
  encoder_inference.cpp
  decoder_inference.cpp
  staff2score.cpp
  staff_parsing_tromr.cpp
  triplet_restoration.cpp
  staff_parsing_tokens.cpp
  number_recognition.cpp
  xml_tree.cpp
  music_xml_generator.cpp
  music_xml/mapping.cpp
  music_xml/tokens.cpp
  music_xml/builder.cpp
  music_xml/passes.cpp
  music_xml/beams.cpp
  music_xml/accidentals.cpp
  music_xml/tuplets.cpp
  music_xml/writer.cpp
)
target_link_libraries(homr_tok PUBLIC homr_common)

add_executable(tok_compare ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/tok/tok_compare.cpp)
target_link_libraries(tok_compare homr_tok)

add_executable(xml_compare ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/tok/xml_compare.cpp)
target_link_libraries(xml_compare homr_tok)
