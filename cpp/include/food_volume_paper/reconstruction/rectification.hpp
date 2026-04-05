#pragma once

#include "food_volume_paper/common.hpp"

namespace food_volume_paper::reconstruction {

RadialRectificationResult rectify_images_hartley(
    const cv::Mat& image1_gray,
    const cv::Mat& image2_gray,
    const cv::Mat& points1,
    const cv::Mat& points2,
    const cv::Mat& intrinsics,
    const cv::Mat& rotation,
    const cv::Mat& translation);

cv::Vec2i disparity_range_from_sparse_matches(
    const cv::Mat& points1_rectified,
    const cv::Mat& points2_rectified,
    double margin_fraction = 0.1);

}  // namespace food_volume_paper::reconstruction
