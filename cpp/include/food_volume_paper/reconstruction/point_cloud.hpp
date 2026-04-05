#pragma once

#include "food_volume_paper/common.hpp"

namespace food_volume_paper::reconstruction {

cv::Mat disparity_to_point_cloud(
    const cv::Mat& disparity,
    const RadialRectificationResult& rectification,
    const cv::Mat& intrinsics,
    const cv::Mat& rotation,
    const cv::Mat& translation,
    cv::Mat& image1_pixels);

cv::Mat build_depth_map(
    const cv::Mat& points3d,
    const cv::Mat& image1_pixels,
    const cv::Size& image_size);

}  // namespace food_volume_paper::reconstruction
