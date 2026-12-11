# geom 模組：譜表／符號幾何偵測 + 送進 transformer 前的譜表影像準備
file(GLOB GEOM_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
add_library(homr_geom STATIC ${GEOM_SRC})
target_link_libraries(homr_geom PUBLIC homr_common)
# 與 numpy / CPython 的逐運算浮點結果對齊：禁止編譯器把 a*b+c 融合成 FMA
target_compile_options(homr_geom PRIVATE -ffp-contract=off)

add_executable(geom_compare ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/geom/geom_compare.cpp)
target_link_libraries(geom_compare homr_geom)

add_executable(pieces_compare ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/geom/pieces_compare.cpp)
target_link_libraries(pieces_compare homr_geom)
