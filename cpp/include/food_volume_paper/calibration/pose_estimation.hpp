#pragma once

#include "food_volume_paper/common.hpp"

namespace food_volume_paper::calibration {

cv::Mat symmetric_epipolar_distance(
    const cv::Mat& fundamental_matrix,
    const cv::Mat& points1,
    const cv::Mat& points2);

double estimate_adaptive_threshold(
    const cv::Mat& fundamental_matrix,
    const cv::Mat& points1,
    const cv::Mat& points2,
    double max_noise_pollution = 0.03,
    int random_pairs = 2000);

PoseEstimationResult estimate_relative_pose_paper(
    const cv::Mat& points1,
    const cv::Mat& points2,
    const cv::Mat& intrinsics,
    double max_noise_pollution = 0.03,
    int max_iterations = 2000);

cv::Mat triangulate_sparse_point_cloud(
    const cv::Mat& points1,
    const cv::Mat& points2,
    const cv::Mat& intrinsics,
    const cv::Mat& rotation,
    const cv::Mat& translation);

}  // namespace food_volume_paper::calibration
