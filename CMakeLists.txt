cmake_minimum_required(VERSION 3.20)
project(homr_cpp CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Workspace directory: where the test programs look for model files (models/, models_v1/)
# and the Python reference outputs (golden/, golden_v1/). None of these are part of this
# repository; see README.md. Defaults to this source directory.
set(HOMR_WORKSPACE_DIR ${CMAKE_CURRENT_SOURCE_DIR} CACHE PATH "Directory containing models/, models_v1/, golden_v1/ (tests only)")

# OpenCV: 4.14.0 was used for bit-exact comparison with the Python reference.
# Point OpenCV_DIR at <opencv install>/lib/cmake/opencv4 if it is not found automatically.
if(NOT OpenCV_DIR AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/deps/opencv414-mac/lib/cmake/opencv4)
  set(OpenCV_DIR ${CMAKE_CURRENT_SOURCE_DIR}/deps/opencv414-mac/lib/cmake/opencv4 CACHE PATH "")
endif()
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs)
if(NOT OpenCV_VERSION VERSION_EQUAL 4.14.0)
  message(WARNING "OpenCV ${OpenCV_VERSION} found; results were verified bit-exact only with 4.14.0")
endif()

# ONNX Runtime (1.30 was used). ONNXRUNTIME_ROOT must contain include/ and lib/.
set(ONNXRUNTIME_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/deps/onnxruntime-osx-arm64-static_lib-1.30.0
    CACHE PATH "ONNX Runtime directory (contains include/ and lib/)")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  PATHS ${ONNXRUNTIME_ROOT}/include ${ONNXRUNTIME_ROOT}/include/onnxruntime
  NO_DEFAULT_PATH)
find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime PATHS ${ONNXRUNTIME_ROOT}/lib NO_DEFAULT_PATH)
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
  message(FATAL_ERROR "ONNX Runtime not found in ONNXRUNTIME_ROOT=${ONNXRUNTIME_ROOT}")
endif()
add_library(onnxruntime UNKNOWN IMPORTED)
set_target_properties(onnxruntime PROPERTIES
  IMPORTED_LOCATION ${ONNXRUNTIME_LIBRARY}
  INTERFACE_INCLUDE_DIRECTORIES ${ONNXRUNTIME_INCLUDE_DIR})
if(APPLE AND ONNXRUNTIME_LIBRARY MATCHES "\\.a$")
  # The static macOS/iOS build of ONNX Runtime (with the CoreML EP) needs these frameworks.
  target_link_libraries(onnxruntime INTERFACE "-framework Foundation" "-framework CoreML" "-framework Accelerate")
endif()

# Common code (used by all modules)
file(GLOB COMMON_SRC CONFIGURE_DEPENDS src/common/*.cpp)
add_library(homr_common STATIC ${COMMON_SRC})
target_include_directories(homr_common PUBLIC src third_party)
target_link_libraries(homr_common PUBLIC ${OpenCV_LIBS} onnxruntime)
target_compile_definitions(homr_common PUBLIC
  HOMR_ROOT="${HOMR_WORKSPACE_DIR}"
  HOMR_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

# Each module has its own subdirectory and CMakeLists.txt.
# -DHOMR_MODULES=geom (semicolon separated) builds only the listed modules.
set(HOMR_MODULES "seg;geom;tok;pipeline" CACHE STRING "Modules to build")
foreach(mod ${HOMR_MODULES})
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/${mod}/CMakeLists.txt)
    add_subdirectory(src/${mod})
  endif()
endforeach()

add_executable(smoke_test tests/smoke_test.cpp)
target_link_libraries(smoke_test homr_common)
