#pragma once

#include <opencv2/core.hpp>

namespace food_volume_paper::calibration {

struct ScaleEstimationResult {
    cv::Mat homography_image_to_card;
    cv::Mat card_template_points;
    cv::Mat inlier_mask;
    cv::Mat card_mask;
    double scale_mm_per_unit = 1.0;
};

constexpr double kCardWidthMm = 85.6;
constexpr double kCardHeightMm = 54.0;

cv::Mat detect_card_corners(
    const cv::Mat& image_bgr,
    cv::Mat& card_mask);

ScaleEstimationResult estimate_scale_from_reference_card(
    const cv::Mat& image_bgr,
    const cv::Mat& matched_points_image1,
    const cv::Mat& sparse_points_3d,
    const cv::Mat& manual_card_mask = cv::Mat(),
    double card_width_mm = kCardWidthMm,
    double card_height_mm = kCardHeightMm);

}  // namespace food_volume_paper::calibration
