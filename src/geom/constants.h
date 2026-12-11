// 對應 homr/constants.py
#pragma once

#include <cmath>

namespace homr::constants {

constexpr int number_of_lines_on_a_staff = 5;
constexpr int max_number_of_ledger_lines = 4;

inline double tolerance_for_staff_line_detection(double unit_size) { return unit_size / 3; }
inline double max_line_gap_size(double unit_size) { return 5 * unit_size; }
inline double is_short_line(double unit_size) { return unit_size / 5; }
inline double is_short_connected_line(double unit_size) { return 2 * unit_size; }
inline double bar_line_max_width(double unit_size) { return 2 * unit_size; }
inline double bar_line_min_height(double unit_size) { return 3 * unit_size; }
inline double black_spot_removal_threshold(double unit_size) { return 2 * unit_size; }

constexpr int staff_line_segment_x_tolerance = 10;
constexpr int duration_of_quarter = 16;
constexpr int image_noise_limit = 50;
constexpr int staff_position_tolerance = 50;
constexpr int max_angle_for_lines_to_be_parallel = 10;

constexpr double NOTEHEAD_SIZE_RATIO = 1.285714;

}  // namespace homr::constants
