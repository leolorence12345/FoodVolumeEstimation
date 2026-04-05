#include "food_volume_paper/reconstruction/rectification.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace food_volume_paper::reconstruction {

namespace {

// Build inverse-homography remap so cv::remap applies H to an image.
// For each destination pixel (c,r) we compute src = H_inv * dst.
void build_homography_maps(const cv::Mat& H, const cv::Size& size,
                           cv::Mat& map_x, cv::Mat& map_y) {
    const cv::Mat Hi = H.inv();
    map_x.create(size, CV_32F);
    map_y.create(size, CV_32F);
    for (int r = 0; r < size.height; ++r) {
        for (int c = 0; c < size.width; ++c) {
            const double w = Hi.at<double>(2,0)*c + Hi.at<double>(2,1)*r + Hi.at<double>(2,2);
            map_x.at<float>(r,c) = static_cast<float>((Hi.at<double>(0,0)*c + Hi.at<double>(0,1)*r + Hi.at<double>(0,2)) / w);
            map_y.at<float>(r,c) = static_cast<float>((Hi.at<double>(1,0)*c + Hi.at<double>(1,1)*r + Hi.at<double>(1,2)) / w);
        }
    }
}

// Apply homography H to Nx2 CV_64F point matrix -> Nx2 CV_64F.
cv::Mat transform_points(const cv::Mat& pts, const cv::Mat& H) {
    cv::Mat out(pts.rows, 2, CV_64F);
    for (int i = 0; i < pts.rows; ++i) {
        const double x = pts.at<double>(i,0), y = pts.at<double>(i,1);
        const double w = H.at<double>(2,0)*x + H.at<double>(2,1)*y + H.at<double>(2,2);
        out.at<double>(i,0) = (H.at<double>(0,0)*x + H.at<double>(0,1)*y + H.at<double>(0,2)) / w;
        out.at<double>(i,1) = (H.at<double>(1,0)*x + H.at<double>(1,1)*y + H.at<double>(1,2)) / w;
    }
    return out;
}

}  // namespace

RadialRectificationResult rectify_images_hartley(
    const cv::Mat& image1_gray,
    const cv::Mat& image2_gray,
    const cv::Mat& points1,
    const cv::Mat& points2,
    const cv::Mat& intrinsics,
    const cv::Mat& rotation,
    const cv::Mat& translation) {

    const cv::Size rect_size = image1_gray.size();

    // Use calibrated stereo rectification — robust even when the epipole is
    // inside the image, which stereoRectifyUncalibrated cannot handle.
    cv::Mat R1, R2, P1, P2, Q;
    cv::stereoRectify(
        intrinsics, cv::Mat(),   // cam1: K, no distortion
        intrinsics, cv::Mat(),   // cam2: same K (monocular stereo), no distortion
        rect_size,
        rotation, translation,
        R1, R2, P1, P2, Q,
        0,           // no CALIB_ZERO_DISPARITY — avoids degenerate P when rotation is large
        -1,          // alpha=-1: auto-select valid-region scale
        rect_size);

    // Diagnostic: print P1, P2, Q, R1
    std::cerr << "rect_debug P1=" << P1.at<double>(0,0) << "," << P1.at<double>(1,1) << "  cx=" << P1.at<double>(0,2) << "  cy=" << P1.at<double>(1,2) << "  tx=" << P1.at<double>(0,3) << "\n";
    std::cerr << "rect_debug P2_tx=" << P2.at<double>(0,3) << "\n";
    std::cerr << "rect_debug Q=" << Q.at<double>(0,3) << "," << Q.at<double>(1,3) << "," << Q.at<double>(2,3) << "," << Q.at<double>(3,2) << "," << Q.at<double>(3,3) << "\n";
    std::cerr << "rect_debug R1_row2=" << R1.at<double>(2,0) << "," << R1.at<double>(2,1) << "," << R1.at<double>(2,2) << "\n";

    RadialRectificationResult result;
    result.Q_matrix = Q;
    result.R1_rect = R1;
    cv::initUndistortRectifyMap(intrinsics, cv::Mat(), R1, P1,
                                rect_size, CV_32F, result.map1_x, result.map1_y);
    cv::initUndistortRectifyMap(intrinsics, cv::Mat(), R2, P2,
                                rect_size, CV_32F, result.map2_x, result.map2_y);

    cv::remap(image1_gray, result.image1_rectified,
              result.map1_x, result.map1_y, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
    cv::remap(image2_gray, result.image2_rectified,
              result.map2_x, result.map2_y, cv::INTER_LINEAR, cv::BORDER_CONSTANT);

    // Rectify the sparse match points using the same R/P matrices.
    std::vector<cv::Point2f> pts1_vec(points1.rows), pts2_vec(points2.rows);
    for (int i = 0; i < points1.rows; ++i) {
        pts1_vec[i] = {static_cast<float>(points1.at<double>(i,0)),
                       static_cast<float>(points1.at<double>(i,1))};
        pts2_vec[i] = {static_cast<float>(points2.at<double>(i,0)),
                       static_cast<float>(points2.at<double>(i,1))};
    }
    std::vector<cv::Point2f> pts1_rect, pts2_rect;
    cv::undistortPoints(pts1_vec, pts1_rect, intrinsics, cv::Mat(), R1, P1);
    cv::undistortPoints(pts2_vec, pts2_rect, intrinsics, cv::Mat(), R2, P2);

    result.points1_rectified.create(points1.rows, 2, CV_64F);
    result.points2_rectified.create(points2.rows, 2, CV_64F);
    for (int i = 0; i < points1.rows; ++i) {
        result.points1_rectified.at<double>(i,0) = pts1_rect[i].x;
        result.points1_rectified.at<double>(i,1) = pts1_rect[i].y;
        result.points2_rectified.at<double>(i,0) = pts2_rect[i].x;
        result.points2_rectified.at<double>(i,1) = pts2_rect[i].y;
    }

    // Ensure disparity (x1 - x2) is positive for the majority of matches.
    int positive = 0;
    for (int i = 0; i < result.points1_rectified.rows; ++i) {
        if (result.points1_rectified.at<double>(i,0) > result.points2_rectified.at<double>(i,0))
            ++positive;
    }
    if (positive < result.points1_rectified.rows / 2) {
        cv::flip(result.image2_rectified, result.image2_rectified, 1);
        cv::flip(result.map2_x, result.map2_x, 1);
        cv::flip(result.map2_y, result.map2_y, 1);
        const double max_x = static_cast<double>(rect_size.width - 1);
        for (int i = 0; i < result.points2_rectified.rows; ++i)
            result.points2_rectified.at<double>(i,0) = max_x - result.points2_rectified.at<double>(i,0);
        result.mirrored_second_view = true;
    }

    return result;
}

cv::Vec2i disparity_range_from_sparse_matches(
    const cv::Mat& points1_rectified,
    const cv::Mat& points2_rectified,
    double margin_fraction) {
    std::vector<double> disparities;
    disparities.reserve(points1_rectified.rows);
    for (int i = 0; i < points1_rectified.rows; ++i) {
        disparities.push_back(
            points1_rectified.at<double>(i, 0) - points2_rectified.at<double>(i, 0));
    }
    std::sort(disparities.begin(), disparities.end());
    const int lo_idx = static_cast<int>(0.05 * (disparities.size() - 1));
    const int hi_idx = static_cast<int>(0.95 * (disparities.size() - 1));
    const double lo = disparities[lo_idx];
    const double hi = disparities[hi_idx];
    const double span = hi - lo;
    const double margin = std::max(span * margin_fraction, 5.0);
    return cv::Vec2i(static_cast<int>(std::floor(lo - margin)), static_cast<int>(std::ceil(hi + margin)));
}

}  // namespace food_volume_paper::reconstruction
