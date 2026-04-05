#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace food_volume_paper::volume {

struct Plane {
    cv::Vec3d normal;
    double offset = 0.0;
};

struct VolumeEstimationResult {
    cv::Mat food_mask;
    cv::Mat rim_mask;
    Plane table_plane;
    Plane rim_plane;
    Plane dish_plane;
    double volume_mm3 = 0.0;
};

cv::Mat detect_food_mask_banana(
    const cv::Mat& image_bgr,
    const cv::Mat& dish_mask);

VolumeEstimationResult estimate_food_volume(
    const cv::Mat& image_bgr,
    const cv::Mat& dish_mask,
    const cv::Mat& food_mask,
    const cv::Mat& dense_points_mm,
    const cv::Mat& dense_pixels,
    const cv::Mat& sparse_points_mm,
    const cv::Mat& sparse_pixels,
    const cv::Mat& card_mask,
    double assumed_dish_height_mm = 8.0,
    int mesh_points_total = (1 << 12));

}  // namespace food_volume_paper::volume
