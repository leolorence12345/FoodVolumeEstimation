#include "food_volume_paper/calibration/feature_matching.hpp"
#include "food_volume_paper/calibration/pose_estimation.hpp"
#include "food_volume_paper/calibration/scale_estimation.hpp"
#include "food_volume_paper/reconstruction/point_cloud.hpp"
#include "food_volume_paper/reconstruction/rectification.hpp"
#include "food_volume_paper/reconstruction/stereo_matching.hpp"
#include "food_volume_paper/volume/volume_estimation.hpp"

#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <cstdio>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {

cv::Mat estimate_intrinsics(const cv::Size& image_size) {
    const double focal = 1.2 * static_cast<double>(std::max(image_size.width, image_size.height));
    return (cv::Mat_<double>(3, 3)
        << focal, 0.0, image_size.width / 2.0,
           0.0, focal, image_size.height / 2.0,
           0.0, 0.0, 1.0);
}

cv::Mat detect_dish_mask(const cv::Mat& gray) {
    cv::Mat blurred;
    cv::GaussianBlur(gray, blurred, cv::Size(9, 9), 2.0);

    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(
        blurred, circles, cv::HOUGH_GRADIENT, 1.2, gray.rows / 3.0, 100.0, 28.0,
        std::min(gray.rows, gray.cols) / 6, std::min(gray.rows, gray.cols) / 2);

    cv::Mat mask(gray.size(), CV_8U, cv::Scalar(0));
    if (!circles.empty()) {
        const cv::Vec3f c = circles.front();
        cv::circle(mask, cv::Point(cvRound(c[0]), cvRound(c[1])), cvRound(c[2]), cv::Scalar(255), -1);
    } else {
        cv::ellipse(mask,
                    cv::Point(gray.cols / 2, gray.rows / 2),
                    cv::Size(gray.cols / 4, gray.rows / 4),
                    0.0, 0.0, 360.0,
                    cv::Scalar(255), -1);
    }
    return mask;
}

void write_visualization(const fs::path& path, const cv::Mat& image, int colormap = -1) {
    if (colormap >= 0) {
        cv::Mat normalized;
        cv::normalize(image, normalized, 0.0, 255.0, cv::NORM_MINMAX, CV_8U);
        cv::Mat colored;
        cv::applyColorMap(normalized, colored, colormap);
        cv::imwrite(path.string(), colored);
    } else {
        cv::imwrite(path.string(), image);
    }
}

void write_matrix_csv(const fs::path& path, const cv::Mat& matrix) {
    std::FILE* out = std::fopen(path.string().c_str(), "w");
    if (out == nullptr) {
        throw std::runtime_error("Could not open CSV output: " + path.string());
    }
    for (int r = 0; r < matrix.rows; ++r) {
        for (int c = 0; c < matrix.cols; ++c) {
            if (c > 0) {
                std::fputc(',', out);
            }
            std::fprintf(out, "%.17g", matrix.at<double>(r, c));
        }
        std::fputc('\n', out);
    }
    std::fclose(out);
}

cv::Mat load_optional_mask(const fs::path& image_path, const std::string& suffix, const cv::Size& expected_size) {
    const fs::path mask_path = image_path.parent_path() / (image_path.stem().string() + suffix);
    if (!fs::exists(mask_path)) {
        return cv::Mat();
    }
    cv::Mat mask = cv::imread(mask_path.string(), cv::IMREAD_GRAYSCALE);
    if (mask.empty()) {
        throw std::runtime_error("Could not load mask: " + mask_path.string());
    }
    if (mask.size() != expected_size) {
        throw std::runtime_error("Mask has wrong size: " + mask_path.string());
    }
    cv::threshold(mask, mask, 0.0, 255.0, cv::THRESH_BINARY);
    return mask;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: pair_check_cpp <image1> <image2>\n";
        return 1;
    }

    const fs::path image1_path = argv[1];
    const fs::path image2_path = argv[2];
    const fs::path output_dir = fs::path("tests") / "outputs_cpp";
    fs::create_directories(output_dir);

    const cv::Mat image1_bgr = cv::imread(image1_path.string(), cv::IMREAD_COLOR);
    const cv::Mat image1 = cv::imread(image1_path.string(), cv::IMREAD_GRAYSCALE);
    const cv::Mat image2 = cv::imread(image2_path.string(), cv::IMREAD_GRAYSCALE);
    if (image1_bgr.empty() || image1.empty() || image2.empty()) {
        throw std::runtime_error("Could not load input images");
    }

    const cv::Mat intrinsics = estimate_intrinsics(image1.size());
    const cv::Mat manual_dish_mask = load_optional_mask(image1_path, "_dish_mask.png", image1.size());
    const cv::Mat manual_food_mask = load_optional_mask(image1_path, "_food_mask.png", image1.size());
    const cv::Mat manual_card_mask = load_optional_mask(image1_path, "_card_mask.png", image1.size());
    const cv::Mat dish_mask = manual_dish_mask.empty() ? detect_dish_mask(image1) : manual_dish_mask;

    std::cerr << "step=feature_matching\n";
    auto matches = food_volume_paper::calibration::detect_and_match_surf(image1, image2);
    std::cerr << "step=pose_estimation\n";
    auto pose = food_volume_paper::calibration::estimate_relative_pose_paper(
        matches.points1, matches.points2, intrinsics);
    std::cerr << "step=sparse_triangulation\n";
    const cv::Mat sparse_points = food_volume_paper::calibration::triangulate_sparse_point_cloud(
        matches.points1, matches.points2, intrinsics, pose.rotation, pose.translation);
    std::cerr << "step=card_scale\n";
    auto card_scale = food_volume_paper::calibration::estimate_scale_from_reference_card(
        image1_bgr,
        matches.points1,
        sparse_points,
        manual_card_mask);

    std::vector<cv::DMatch> inlier_matches;
    for (int i = 0; i < pose.inlier_mask.rows; ++i) {
        if (pose.inlier_mask.at<uchar>(i, 0) != 0) {
            inlier_matches.push_back(matches.matches[i]);
        }
    }

    cv::Mat match_vis;
    cv::drawMatches(image1, matches.keypoints1, image2, matches.keypoints2, inlier_matches, match_vis);
    cv::imwrite((output_dir / "inlier_matches.png").string(), match_vis);

    std::cerr << "step=rectification\n";
    auto rectified = food_volume_paper::reconstruction::rectify_images_hartley(
        image1, image2, matches.points1, matches.points2,
        intrinsics, pose.rotation, pose.translation);
    cv::Mat dish_mask_rectified;
    cv::remap(dish_mask, dish_mask_rectified, rectified.map1_x, rectified.map1_y, cv::INTER_NEAREST, cv::BORDER_CONSTANT);
    cv::imwrite((output_dir / "img1_rectified.png").string(), rectified.image1_rectified);
    cv::imwrite((output_dir / "img2_rectified.png").string(), rectified.image2_rectified);
    cv::imwrite((output_dir / "dish_mask.png").string(), dish_mask_rectified);

    const cv::Vec2i disparity_range = food_volume_paper::reconstruction::disparity_range_from_sparse_matches(
        rectified.points1_rectified, rectified.points2_rectified);
    cv::Mat resized_mask;
    double resize_scale = 1.0;
    const cv::Mat resized1 = food_volume_paper::reconstruction::resize_to_dish_area(
        rectified.image1_rectified, dish_mask_rectified, resized_mask, resize_scale);
    cv::Mat resized2;
    cv::resize(rectified.image2_rectified, resized2, resized1.size(), 0.0, 0.0, cv::INTER_LINEAR);

    // Scale disparity range from full-resolution to the downsampled stereo image.
    const int scaled_min_d = static_cast<int>(std::max(0.0, std::floor(disparity_range[0] * resize_scale)));
    const int scaled_max_d = static_cast<int>(std::ceil(disparity_range[1] * resize_scale));
    std::cerr << "debug_disparity_range=[" << disparity_range[0] << "," << disparity_range[1] << "]"
              << " resize_scale=" << resize_scale
              << " scaled=[" << scaled_min_d << "," << scaled_max_d << "]\n";

    std::cerr << "step=stereo\n";
    cv::Mat disparity = food_volume_paper::reconstruction::compute_disparity_map_hierarchical_dp(
        resized1, resized2, resized_mask, scaled_min_d, scaled_max_d);
    int valid_disparities = 0;
    for (int r = 0; r < disparity.rows; ++r) {
        for (int c = 0; c < disparity.cols; ++c) {
            const float d = disparity.at<float>(r, c);
            if (std::isfinite(d) && d > 0.0f) {
                ++valid_disparities;
            }
        }
    }
    std::cerr << "debug_valid_disparities=" << valid_disparities << "\n";
    bool used_sgbm_fallback = false;
    if (valid_disparities == 0) {
        used_sgbm_fallback = true;
        disparity = food_volume_paper::reconstruction::compute_disparity_map_sgbm_preview(
            resized1, resized2, resized_mask, scaled_min_d, scaled_max_d);
    }
    write_visualization(output_dir / "disparity.png", disparity, cv::COLORMAP_MAGMA);

    cv::Mat disparity_full;
    cv::resize(
        disparity,
        disparity_full,
        rectified.map1_x.size(),
        0.0,
        0.0,
        cv::INTER_LINEAR);
    disparity_full /= std::max(resize_scale, 1e-12);

    cv::Mat pixels1;
    std::cerr << "step=point_cloud\n";
    const cv::Mat points3d = food_volume_paper::reconstruction::disparity_to_point_cloud(
        disparity_full, rectified, intrinsics, pose.rotation, pose.translation, pixels1);
    std::cerr << "debug_sparse_rows=" << sparse_points.rows << "\n";
    std::cerr << "debug_dense_rows=" << points3d.rows << "\n";
    std::cerr << "debug_pixels_rows=" << pixels1.rows << "\n";
    std::cerr << "debug_card_mask_nonzero=" << cv::countNonZero(card_scale.card_mask) << "\n";
    if (points3d.empty() || pixels1.empty() || sparse_points.empty() || card_scale.card_mask.empty()) {
        throw std::runtime_error("One or more required matrices are empty before volume estimation");
    }
    cv::Mat points3d_mm;
    cv::Mat sparse_points_mm;
    points3d.convertTo(points3d_mm, CV_64F, card_scale.scale_mm_per_unit);
    sparse_points.convertTo(sparse_points_mm, CV_64F, card_scale.scale_mm_per_unit);
    std::cerr << "pc_debug export_dense_points\n";
    write_matrix_csv(output_dir / "dense_points_mm.csv", points3d_mm);
    std::cerr << "pc_debug export_dense_pixels\n";
    write_matrix_csv(output_dir / "dense_pixels.csv", pixels1);
    std::cerr << "pc_debug export_sparse_points\n";
    write_matrix_csv(output_dir / "sparse_points_mm.csv", sparse_points_mm);
    std::cerr << "pc_debug export_matches\n";
    write_matrix_csv(output_dir / "matched_points1.csv", matches.points1);
    std::cerr << "step=depth_map\n";
    const cv::Mat depth_map = food_volume_paper::reconstruction::build_depth_map(
        points3d_mm, pixels1, image1.size());
    write_visualization(output_dir / "depth_map.png", depth_map, cv::COLORMAP_VIRIDIS);

    std::cerr << "debug_before_volume\n";
    std::cerr << "step=volume\n";
    food_volume_paper::volume::VolumeEstimationResult volume;
    try {
        volume = food_volume_paper::volume::estimate_food_volume(
            image1_bgr,
            dish_mask,
            manual_food_mask,
            points3d_mm,
            pixels1,
            sparse_points_mm,
            matches.points1,
            card_scale.card_mask);
    } catch (const std::exception& e) {
        std::cerr << "volume_error=" << e.what() << "\n";
        throw;
    }
    std::cerr << "debug_after_volume\n";
    cv::imwrite((output_dir / "food_mask.png").string(), volume.food_mask);
    cv::imwrite((output_dir / "rim_mask.png").string(), volume.rim_mask);

    std::cout << "matches_total=" << matches.matches.size() << "\n";
    std::cout << "inliers=" << cv::countNonZero(pose.inlier_mask) << "\n";
    std::cout << "adaptive_threshold=" << pose.adaptive_threshold << "\n";
    std::cout << "scale_mm_per_unit=" << card_scale.scale_mm_per_unit << "\n";
    std::cout << "used_sgbm_fallback=" << (used_sgbm_fallback ? 1 : 0) << "\n";
    std::cout << "dense_points=" << points3d.rows << "\n";
    std::cout << "volume_mm3=" << volume.volume_mm3 << "\n";
    std::cout << "volume_ml=" << (volume.volume_mm3 / 1000.0) << "\n";
    std::cout << "outputs_dir=" << output_dir << "\n";
    return 0;
}
