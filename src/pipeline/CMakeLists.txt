add_library(homr_pipeline STATIC pipeline.cpp)
target_link_libraries(homr_pipeline PUBLIC homr_seg homr_geom homr_tok)

add_executable(homr_cli ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/pipeline/homr_cli.cpp)
target_link_libraries(homr_cli homr_pipeline)

add_executable(grand_probe ${CMAKE_CURRENT_SOURCE_DIR}/../../tests/pipeline/grand_probe.cpp)
target_link_libraries(grand_probe homr_pipeline)
