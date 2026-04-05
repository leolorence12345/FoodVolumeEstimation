#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace food_volume_paper {

struct MatchData {
    std::vector<cv::KeyPoint> keypoints1;
    std::vector<cv::KeyPoint> keypoints2;
    std::vector<cv::DMatch> matches;
    cv::Mat points1;
    cv::Mat points2;
};

struct PoseEstimationResult {
    cv::Mat fundamental_matrix;
    cv::Mat essential_matrix;
    cv::Mat inlier_mask;
    cv::Mat rotation;
    cv::Mat translation;
    double adaptive_threshold = 0.0;
};

struct RadialRectificationResult {
    cv::Mat image1_rectified;
    cv::Mat image2_rectified;
    cv::Mat map1_x;
    cv::Mat map1_y;
    cv::Mat map2_x;
    cv::Mat map2_y;
    cv::Mat points1_rectified;
    cv::Mat points2_rectified;
    cv::Mat Q_matrix;   // 4x4 disparity-to-depth matrix from cv::stereoRectify
    cv::Mat R1_rect;    // rotation from original camera1 to rectified frame
    bool mirrored_second_view = false;
};

}  // namespace food_volume_paper
