#pragma once

#include <opencv2/core.hpp>

namespace food_volume_paper::reconstruction {

cv::Mat resize_to_dish_area(
    const cv::Mat& image,
    const cv::Mat& dish_mask,
    cv::Mat& resized_mask,
    double& scale_factor,
    int target_area = (1 << 17));

cv::Mat compute_disparity_map_sgbm_preview(
    const cv::Mat& image1_rectified,
    const cv::Mat& image2_rectified,
    const cv::Mat& dish_mask,
    int min_disparity,
    int max_disparity);

cv::Mat compute_disparity_map_hierarchical_dp(
    const cv::Mat& image1_rectified,
    const cv::Mat& image2_rectified,
    const cv::Mat& dish_mask,
    int min_disparity,
    int max_disparity,
    int levels = 3,
    int census_window = 7,
    double smoothness_weight = 0.1);

}  // namespace food_volume_paper::reconstruction
