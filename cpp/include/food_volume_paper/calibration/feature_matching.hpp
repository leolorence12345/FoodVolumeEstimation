#pragma once

#include "food_volume_paper/common.hpp"

namespace food_volume_paper::calibration {

MatchData detect_and_match_surf(
    const cv::Mat& image1_gray,
    const cv::Mat& image2_gray,
    double hessian_threshold = 400.0,
    double distinctiveness_ratio = 1.1);

}  // namespace food_volume_paper::calibration
