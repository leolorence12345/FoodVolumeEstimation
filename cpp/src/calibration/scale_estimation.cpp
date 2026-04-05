#include "food_volume_paper/calibration/scale_estimation.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace food_volume_paper::calibration {

namespace {

cv::Mat order_quad_points(const std::vector<cv::Point>& contour) {
    cv::RotatedRect rect = cv::minAreaRect(contour);
    cv::Point2f raw_points[4];
    rect.points(raw_points);

    std::vector<cv::Point2f> pts(raw_points, raw_points + 4);
    std::sort(pts.begin(), pts.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
        return a.y < b.y;
    });

    std::vector<cv::Point2f> top = {pts[0], pts[1]};
    std::vector<cv::Point2f> bottom = {pts[2], pts[3]};
    std::sort(top.begin(), top.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
        return a.x < b.x;
    });
    std::sort(bottom.begin(), bottom.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
        return a.x < b.x;
    });

    cv::Mat ordered(4, 2, CV_64F);
    ordered.at<double>(0, 0) = top[0].x;
    ordered.at<double>(0, 1) = top[0].y;
    ordered.at<double>(1, 0) = top[1].x;
    ordered.at<double>(1, 1) = top[1].y;
    ordered.at<double>(2, 0) = bottom[1].x;
    ordered.at<double>(2, 1) = bottom[1].y;
    ordered.at<double>(3, 0) = bottom[0].x;
    ordered.at<double>(3, 1) = bottom[0].y;
    return ordered;
}

double median_of_values(std::vector<double> values) {
    if (values.empty()) {
        throw std::runtime_error("Cannot compute median of empty values");
    }
    std::sort(values.begin(), values.end());
    const std::size_t mid = values.size() / 2;
    if (values.size() % 2 == 1) {
        return values[mid];
    }
    return 0.5 * (values[mid - 1] + values[mid]);
}

cv::Mat apply_homography(const cv::Mat& homography, const cv::Mat& points) {
    cv::Mat transformed;
    cv::perspectiveTransform(points.reshape(2), transformed, homography);
    return transformed.reshape(1);
}

cv::Mat make_card_template(double width_mm, double height_mm) {
    cv::Mat card(4, 2, CV_64F);
    card.at<double>(0, 0) = 0.0;
    card.at<double>(0, 1) = 0.0;
    card.at<double>(1, 0) = width_mm;
    card.at<double>(1, 1) = 0.0;
    card.at<double>(2, 0) = width_mm;
    card.at<double>(2, 1) = height_mm;
    card.at<double>(3, 0) = 0.0;
    card.at<double>(3, 1) = height_mm;
    return card;
}

std::vector<cv::Point> extract_best_card_contour(const cv::Mat& binary_mask) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binary_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    double best_area = -1.0;
    std::vector<cv::Point> best_contour;
    for (const auto& contour : contours) {
        const double area = cv::contourArea(contour);
        if (area > best_area) {
            best_area = area;
            best_contour = contour;
        }
    }
    return best_contour;
}

}  // namespace

cv::Mat detect_card_corners(
    const cv::Mat& image_bgr,
    cv::Mat& card_mask) {
    cv::Mat hsv;
    cv::cvtColor(image_bgr, hsv, cv::COLOR_BGR2HSV);

    cv::Mat low_saturation;
    cv::inRange(hsv, cv::Scalar(0, 0, 100), cv::Scalar(180, 70, 255), low_saturation);
    cv::Mat morph;
    cv::morphologyEx(low_saturation, morph, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7)));

    double best_score = -1.0;
    std::vector<cv::Point> best_contour;
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(morph, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    for (const auto& contour : contours) {
        const double area = cv::contourArea(contour);
        if (area < 1500.0) {
            continue;
        }
        const cv::RotatedRect rect = cv::minAreaRect(contour);
        const double width = std::max(rect.size.width, rect.size.height);
        const double height = std::min(rect.size.width, rect.size.height);
        if (height <= 1.0) {
            continue;
        }
        const double aspect = width / height;
        const double aspect_score = 1.0 / (1.0 + std::abs(aspect - (kCardWidthMm / kCardHeightMm)));
        const double score = area * aspect_score;
        if (score > best_score) {
            best_score = score;
            best_contour = contour;
        }
    }

    if (best_contour.empty()) {
        throw std::runtime_error("Could not detect a plausible reference card");
    }

    card_mask = cv::Mat::zeros(image_bgr.size(), CV_8U);
    cv::drawContours(card_mask, std::vector<std::vector<cv::Point>>{best_contour}, -1, cv::Scalar(255), cv::FILLED);
    return order_quad_points(best_contour);
}

cv::Mat detect_card_corners_from_mask(
    const cv::Mat& manual_card_mask,
    cv::Mat& card_mask) {
    cv::Mat binary_mask;
    cv::threshold(manual_card_mask, binary_mask, 0, 255, cv::THRESH_BINARY);

    const std::vector<cv::Point> best_contour = extract_best_card_contour(binary_mask);
    if (best_contour.empty() || cv::contourArea(best_contour) < 1500.0) {
        throw std::runtime_error("Manual card mask does not contain a plausible reference card");
    }

    card_mask = cv::Mat::zeros(manual_card_mask.size(), CV_8U);
    cv::drawContours(card_mask, std::vector<std::vector<cv::Point>>{best_contour}, -1, cv::Scalar(255), cv::FILLED);
    return order_quad_points(best_contour);
}

ScaleEstimationResult estimate_scale_from_reference_card(
    const cv::Mat& image_bgr,
    const cv::Mat& matched_points_image1,
    const cv::Mat& sparse_points_3d,
    const cv::Mat& manual_card_mask,
    double card_width_mm,
    double card_height_mm) {
    cv::Mat card_mask;
    cv::Mat detected_card_corners;
    if (!manual_card_mask.empty()) {
        detected_card_corners = detect_card_corners_from_mask(manual_card_mask, card_mask);
    } else {
        detected_card_corners = detect_card_corners(image_bgr, card_mask);
    }
    const cv::Mat template_corners = make_card_template(card_width_mm, card_height_mm);

    ScaleEstimationResult result;
    result.card_mask = card_mask.clone();
    result.card_template_points = template_corners.clone();
    result.homography_image_to_card = cv::findHomography(
        detected_card_corners, template_corners, cv::RANSAC, 0.03 * card_width_mm, result.inlier_mask);
    if (result.homography_image_to_card.empty()) {
        throw std::runtime_error("Could not estimate card homography");
    }

    std::vector<int> card_indices;
    for (int i = 0; i < matched_points_image1.rows; ++i) {
        const int x = std::clamp(static_cast<int>(std::round(matched_points_image1.at<double>(i, 0))), 0, card_mask.cols - 1);
        const int y = std::clamp(static_cast<int>(std::round(matched_points_image1.at<double>(i, 1))), 0, card_mask.rows - 1);
        if (card_mask.at<uchar>(y, x) != 0) {
            card_indices.push_back(i);
        }
    }

    if (card_indices.size() < 2) {
        throw std::runtime_error("Not enough matched points lie on the reference card");
    }

    cv::Mat card_points_image(static_cast<int>(card_indices.size()), 2, CV_64F);
    cv::Mat card_points_3d(static_cast<int>(card_indices.size()), 3, CV_64F);
    for (int i = 0; i < static_cast<int>(card_indices.size()); ++i) {
        matched_points_image1.row(card_indices[i]).copyTo(card_points_image.row(i));
        sparse_points_3d.row(card_indices[i]).copyTo(card_points_3d.row(i));
    }

    // Map image card points to mm via the card homography.
    const cv::Mat card_points_mm = apply_homography(result.homography_image_to_card, card_points_image);

    // Fit a plane to the 3D card points and project them into that plane.
    // This eliminates depth-direction noise and gives a planar 2D layout.
    cv::Mat mean_3d(1, 3, CV_64F, cv::Scalar(0.0));
    for (int i = 0; i < card_points_3d.rows; ++i) {
        mean_3d += card_points_3d.row(i);
    }
    mean_3d /= static_cast<double>(card_points_3d.rows);

    cv::Mat centered_3d(card_points_3d.rows, 3, CV_64F);
    for (int i = 0; i < card_points_3d.rows; ++i) {
        centered_3d.row(i) = card_points_3d.row(i) - mean_3d;
    }

    cv::SVD svd(centered_3d, cv::SVD::MODIFY_A);
    // svd.vt rows: [principal_axis1, principal_axis2, plane_normal]
    const cv::Mat e1 = svd.vt.row(0);
    const cv::Mat e2 = svd.vt.row(1);

    cv::Mat proj_3d(card_points_3d.rows, 2, CV_64F);
    for (int i = 0; i < card_points_3d.rows; ++i) {
        proj_3d.at<double>(i, 0) = centered_3d.row(i).dot(e1);
        proj_3d.at<double>(i, 1) = centered_3d.row(i).dot(e2);
    }

    // Center the mm coordinates.
    cv::Mat mean_mm(1, 2, CV_64F, cv::Scalar(0.0));
    for (int i = 0; i < card_points_mm.rows; ++i) {
        mean_mm += card_points_mm.row(i);
    }
    mean_mm /= static_cast<double>(card_points_mm.rows);

    cv::Mat centered_mm(card_points_mm.rows, 2, CV_64F);
    for (int i = 0; i < card_points_mm.rows; ++i) {
        centered_mm.row(i) = card_points_mm.row(i) - mean_mm;
    }

    // Procrustes scale: scale = sqrt( sum|p_mm|^2 / sum|q_plane|^2 )
    double sum_sq_mm = 0.0;
    double sum_sq_3d = 0.0;
    for (int i = 0; i < card_points_3d.rows; ++i) {
        const double mx = centered_mm.at<double>(i, 0);
        const double my = centered_mm.at<double>(i, 1);
        const double qx = proj_3d.at<double>(i, 0);
        const double qy = proj_3d.at<double>(i, 1);
        sum_sq_mm += mx * mx + my * my;
        sum_sq_3d += qx * qx + qy * qy;
    }

    if (sum_sq_3d < 1e-12) {
        throw std::runtime_error("Card 3D points have no variation in their best-fit plane");
    }

    result.scale_mm_per_unit = std::sqrt(sum_sq_mm / sum_sq_3d);
    return result;
}

}  // namespace food_volume_paper::calibration
