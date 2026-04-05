#include "food_volume_paper/reconstruction/point_cloud.hpp"

#include <opencv2/calib3d.hpp>

#include <iostream>

namespace food_volume_paper::reconstruction {

cv::Mat disparity_to_point_cloud(
    const cv::Mat& disparity,
    const RadialRectificationResult& rectification,
    const cv::Mat& intrinsics,
    const cv::Mat& rotation,
    const cv::Mat& translation,
    cv::Mat& image1_pixels) {
    std::cerr << "pc_debug disparity=" << disparity.rows << "x" << disparity.cols
              << " map1=" << rectification.map1_x.rows << "x" << rectification.map1_x.cols
              << " Q=" << rectification.Q_matrix.rows << "x" << rectification.Q_matrix.cols
              << " R1=" << rectification.R1_rect.rows << "x" << rectification.R1_rect.cols << "\n";
    if (disparity.empty() || rectification.map1_x.empty() ||
        rectification.Q_matrix.empty() || rectification.R1_rect.empty()) {
        image1_pixels = cv::Mat(0, 2, CV_64F);
        return cv::Mat(0, 3, CV_64F);
    }

    // Use the Q matrix from stereoRectify to reproject rectified disparity to 3D.
    // Q maps [c, r, d, 1]^T -> [X, Y, Z, W]^T in the rectified camera1 frame.
    // We then rotate by R1^T to recover the original camera1 frame coordinates.
    const cv::Mat& Q = rectification.Q_matrix;
    // R1^T rotates from rectified frame back to original camera1 frame.
    const cv::Mat R1T = rectification.R1_rect.t();

    std::vector<double> out_x, out_y, out_z;
    std::vector<double> pix_x, pix_y;
    out_x.reserve(1 << 20);
    out_y.reserve(1 << 20);
    out_z.reserve(1 << 20);
    pix_x.reserve(1 << 20);
    pix_y.reserve(1 << 20);

    for (int r = 0; r < disparity.rows; ++r) {
        for (int c = 0; c < disparity.cols; ++c) {
            const float d = disparity.at<float>(r, c);
            if (!std::isfinite(d) || d <= 0.0f) {
                continue;
            }

            // Reproject via Q: [X,Y,Z,W] = Q * [c,r,d,1]^T
            const double dc = static_cast<double>(c);
            const double dr = static_cast<double>(r);
            const double dd = static_cast<double>(d);
            const double X_rect = Q.at<double>(0,0)*dc + Q.at<double>(0,1)*dr + Q.at<double>(0,2)*dd + Q.at<double>(0,3);
            const double Y_rect = Q.at<double>(1,0)*dc + Q.at<double>(1,1)*dr + Q.at<double>(1,2)*dd + Q.at<double>(1,3);
            const double Z_rect = Q.at<double>(2,0)*dc + Q.at<double>(2,1)*dr + Q.at<double>(2,2)*dd + Q.at<double>(2,3);
            const double W_rect = Q.at<double>(3,0)*dc + Q.at<double>(3,1)*dr + Q.at<double>(3,2)*dd + Q.at<double>(3,3);

            if (std::abs(W_rect) < 1e-12) {
                continue;
            }
            const double Xr = X_rect / W_rect;
            const double Yr = Y_rect / W_rect;
            const double Zr = Z_rect / W_rect;

            if (!std::isfinite(Xr) || !std::isfinite(Yr) || !std::isfinite(Zr) || Zr <= 0.0) {
                continue;
            }

            // Rotate from rectified frame to original camera1 frame: P_cam = R1^T * P_rect
            const double X_cam = R1T.at<double>(0,0)*Xr + R1T.at<double>(0,1)*Yr + R1T.at<double>(0,2)*Zr;
            const double Y_cam = R1T.at<double>(1,0)*Xr + R1T.at<double>(1,1)*Yr + R1T.at<double>(1,2)*Zr;
            const double Z_cam = R1T.at<double>(2,0)*Xr + R1T.at<double>(2,1)*Yr + R1T.at<double>(2,2)*Zr;

            out_x.push_back(X_cam);
            out_y.push_back(Y_cam);
            out_z.push_back(Z_cam);
            // Store the corresponding original image1 pixel for mask-based filtering.
            pix_x.push_back(rectification.map1_x.at<float>(r, c));
            pix_y.push_back(rectification.map1_y.at<float>(r, c));
        }
    }

    if (out_x.empty()) {
        std::cerr << "pc_debug no_valid_pixels\n";
        image1_pixels = cv::Mat(0, 2, CV_64F);
        return cv::Mat(0, 3, CV_64F);
    }

    const int n = static_cast<int>(out_x.size());
    cv::Mat points3d(n, 3, CV_64F);
    image1_pixels = cv::Mat(n, 2, CV_64F);
    for (int i = 0; i < n; ++i) {
        points3d.at<double>(i, 0) = out_x[i];
        points3d.at<double>(i, 1) = out_y[i];
        points3d.at<double>(i, 2) = out_z[i];
        image1_pixels.at<double>(i, 0) = pix_x[i];
        image1_pixels.at<double>(i, 1) = pix_y[i];
    }
    return points3d;
}

cv::Mat build_depth_map(
    const cv::Mat& points3d,
    const cv::Mat& image1_pixels,
    const cv::Size& image_size) {
    cv::Mat depth_map(image_size, CV_32F, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    if (points3d.empty() || image1_pixels.empty()) {
        return depth_map;
    }
    for (int i = 0; i < points3d.rows; ++i) {
        const int x = std::clamp(static_cast<int>(std::round(image1_pixels.at<double>(i, 0))), 0, image_size.width - 1);
        const int y = std::clamp(static_cast<int>(std::round(image1_pixels.at<double>(i, 1))), 0, image_size.height - 1);
        const float depth = static_cast<float>(points3d.at<double>(i, 2));
        float& stored = depth_map.at<float>(y, x);
        if (!std::isfinite(stored) || depth < stored) {
            stored = depth;
        }
    }
    return depth_map;
}

}  // namespace food_volume_paper::reconstruction
