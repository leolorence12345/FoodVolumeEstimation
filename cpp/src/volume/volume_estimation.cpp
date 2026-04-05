#include "food_volume_paper/volume/volume_estimation.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace food_volume_paper::volume {

namespace {

Plane fit_plane_svd(const std::vector<cv::Vec3d>& points) {
    if (points.size() < 3) {
        throw std::runtime_error("Need at least 3 points to fit a plane");
    }

    cv::Vec3d centroid(0.0, 0.0, 0.0);
    for (const auto& point : points) {
        centroid += point;
    }
    centroid *= 1.0 / static_cast<double>(points.size());

    cv::Mat centered(static_cast<int>(points.size()), 3, CV_64F);
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
        centered.at<double>(i, 0) = points[i][0] - centroid[0];
        centered.at<double>(i, 1) = points[i][1] - centroid[1];
        centered.at<double>(i, 2) = points[i][2] - centroid[2];
    }

    cv::SVD svd(centered, cv::SVD::MODIFY_A);
    cv::Vec3d normal(
        svd.vt.at<double>(2, 0),
        svd.vt.at<double>(2, 1),
        svd.vt.at<double>(2, 2));
    normal *= 1.0 / std::max(cv::norm(normal), 1e-12);

    Plane plane;
    plane.normal = normal;
    plane.offset = -normal.dot(centroid);
    return plane;
}

double plane_signed_distance(const Plane& plane, const cv::Vec3d& point) {
    return plane.normal.dot(point) + plane.offset;
}

std::vector<cv::Vec3d> select_points_from_mask(
    const cv::Mat& points3d,
    const cv::Mat& pixels,
    const cv::Mat& mask) {
    std::vector<cv::Vec3d> selected;
    for (int i = 0; i < points3d.rows; ++i) {
        const int x = std::clamp(static_cast<int>(std::round(pixels.at<double>(i, 0))), 0, mask.cols - 1);
        const int y = std::clamp(static_cast<int>(std::round(pixels.at<double>(i, 1))), 0, mask.rows - 1);
        if (mask.at<uchar>(y, x) == 0) {
            continue;
        }
        selected.emplace_back(
            points3d.at<double>(i, 0),
            points3d.at<double>(i, 1),
            points3d.at<double>(i, 2));
    }
    return selected;
}

std::vector<double> collect_distances_to_plane(
    const std::vector<cv::Vec3d>& points,
    const Plane& plane) {
    std::vector<double> distances;
    distances.reserve(points.size());
    for (const auto& point : points) {
        distances.push_back(plane_signed_distance(plane, point));
    }
    return distances;
}

double robust_mode_or_median(std::vector<double> values) {
    if (values.empty()) {
        throw std::runtime_error("No values for robust mode estimation");
    }
    std::sort(values.begin(), values.end());
    const int bins = std::min<int>(64, std::max<int>(8, static_cast<int>(std::sqrt(values.size()))));
    const double lo = values.front();
    const double hi = values.back();
    if (std::abs(hi - lo) < 1e-9) {
        return values[values.size() / 2];
    }
    std::vector<int> histogram(bins, 0);
    for (double value : values) {
        int idx = static_cast<int>(((value - lo) / (hi - lo)) * (bins - 1));
        idx = std::clamp(idx, 0, bins - 1);
        histogram[idx] += 1;
    }
    const int best_bin = static_cast<int>(std::distance(
        histogram.begin(), std::max_element(histogram.begin(), histogram.end())));
    const double bin_lo = lo + (hi - lo) * static_cast<double>(best_bin) / bins;
    const double bin_hi = lo + (hi - lo) * static_cast<double>(best_bin + 1) / bins;
    std::vector<double> in_bin;
    for (double value : values) {
        if (value >= bin_lo && value <= bin_hi) {
            in_bin.push_back(value);
        }
    }
    if (in_bin.empty()) {
        return values[values.size() / 2];
    }
    std::sort(in_bin.begin(), in_bin.end());
    return in_bin[in_bin.size() / 2];
}

cv::Mat make_rim_mask(const cv::Mat& dish_mask) {
    cv::Mat eroded;
    cv::erode(dish_mask, eroded, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(25, 25)));
    cv::Mat rim;
    cv::subtract(dish_mask, eroded, rim);
    return rim;
}

std::vector<cv::Point2f> sample_food_surface_points(
    const cv::Mat& food_mask,
    const cv::Mat& dense_pixels,
    const cv::Mat& dense_points_mm,
    int mesh_points_total,
    std::vector<cv::Vec3d>& sampled_3d) {
    cv::Mat occupancy(food_mask.size(), CV_8U, cv::Scalar(0));
    for (int i = 0; i < dense_points_mm.rows; ++i) {
        const int x = std::clamp(static_cast<int>(std::round(dense_pixels.at<double>(i, 0))), 0, food_mask.cols - 1);
        const int y = std::clamp(static_cast<int>(std::round(dense_pixels.at<double>(i, 1))), 0, food_mask.rows - 1);
        if (food_mask.at<uchar>(y, x) != 0) {
            occupancy.at<uchar>(y, x) = 255;
        }
    }

    const int total = cv::countNonZero(occupancy);
    if (total < 3) {
        return {};
    }

    const int grid_step = std::max(1, static_cast<int>(std::sqrt(static_cast<double>(total) / mesh_points_total)));
    std::vector<cv::Point2f> sampled_2d;
    for (int i = 0; i < dense_points_mm.rows; ++i) {
        const int x = std::clamp(static_cast<int>(std::round(dense_pixels.at<double>(i, 0))), 0, food_mask.cols - 1);
        const int y = std::clamp(static_cast<int>(std::round(dense_pixels.at<double>(i, 1))), 0, food_mask.rows - 1);
        if (food_mask.at<uchar>(y, x) == 0) {
            continue;
        }
        if ((x % grid_step) != 0 || (y % grid_step) != 0) {
            continue;
        }
        sampled_2d.emplace_back(static_cast<float>(x), static_cast<float>(y));
        sampled_3d.emplace_back(
            dense_points_mm.at<double>(i, 0),
            dense_points_mm.at<double>(i, 1),
            dense_points_mm.at<double>(i, 2));
    }
    return sampled_2d;
}

double triangle_volume_above_plane(
    const cv::Vec3d& a,
    const cv::Vec3d& b,
    const cv::Vec3d& c,
    const Plane& dish_plane) {
    const double ha = std::max(0.0, plane_signed_distance(dish_plane, a));
    const double hb = std::max(0.0, plane_signed_distance(dish_plane, b));
    const double hc = std::max(0.0, plane_signed_distance(dish_plane, c));
    const double mean_height = (ha + hb + hc) / 3.0;
    if (mean_height <= 0.0) {
        return 0.0;
    }
    const cv::Vec3d cross = (b - a).cross(c - a);
    const double projected_area = 0.5 * std::abs(cross.dot(dish_plane.normal));
    return projected_area * mean_height;
}

}  // namespace

cv::Mat detect_food_mask_banana(
    const cv::Mat& image_bgr,
    const cv::Mat& dish_mask) {
    cv::Mat hsv;
    cv::cvtColor(image_bgr, hsv, cv::COLOR_BGR2HSV);

    cv::Mat yellow_mask1, yellow_mask2, yellow_mask;
    cv::inRange(hsv, cv::Scalar(15, 40, 80), cv::Scalar(45, 255, 255), yellow_mask1);
    cv::inRange(hsv, cv::Scalar(5, 20, 100), cv::Scalar(20, 255, 255), yellow_mask2);
    cv::bitwise_or(yellow_mask1, yellow_mask2, yellow_mask);
    cv::bitwise_and(yellow_mask, dish_mask, yellow_mask);

    cv::morphologyEx(yellow_mask, yellow_mask, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));
    cv::morphologyEx(yellow_mask, yellow_mask, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(21, 21)));
    return yellow_mask;
}

VolumeEstimationResult estimate_food_volume(
    const cv::Mat& image_bgr,
    const cv::Mat& dish_mask,
    const cv::Mat& food_mask,
    const cv::Mat& dense_points_mm,
    const cv::Mat& dense_pixels,
    const cv::Mat& sparse_points_mm,
    const cv::Mat& sparse_pixels,
    const cv::Mat& card_mask,
    double assumed_dish_height_mm,
    int mesh_points_total) {
    VolumeEstimationResult result;
    if (!food_mask.empty()) {
        if (food_mask.size() != dish_mask.size()) {
            throw std::runtime_error("Manual food mask size must match dish mask size");
        }
        result.food_mask = food_mask.clone();
    } else {
        result.food_mask = detect_food_mask_banana(image_bgr, dish_mask);
    }
    result.rim_mask = make_rim_mask(dish_mask);

    const auto card_points = select_points_from_mask(sparse_points_mm, sparse_pixels, card_mask);
    const auto rim_points = select_points_from_mask(dense_points_mm, dense_pixels, result.rim_mask);
    if (card_points.size() < 3 || rim_points.size() < 3) {
        throw std::runtime_error("Need card plane points and rim points for dish estimation");
    }

    result.table_plane = fit_plane_svd(card_points);
    result.rim_plane = fit_plane_svd(rim_points);

    auto rim_heights = collect_distances_to_plane(rim_points, result.table_plane);
    const double modal_rim_height = robust_mode_or_median(rim_heights);

    result.dish_plane.normal = result.rim_plane.normal;
    if (result.dish_plane.normal.dot(result.table_plane.normal) < 0.0) {
        result.dish_plane.normal *= -1.0;
    }

    cv::Vec3d rim_centroid(0.0, 0.0, 0.0);
    for (const auto& point : rim_points) {
        rim_centroid += point;
    }
    rim_centroid *= 1.0 / static_cast<double>(rim_points.size());
    const cv::Vec3d dish_center = rim_centroid - (modal_rim_height - assumed_dish_height_mm) * result.table_plane.normal;
    result.dish_plane.offset = -result.dish_plane.normal.dot(dish_center);

    std::vector<cv::Vec3d> sampled_3d;
    const auto sampled_2d = sample_food_surface_points(
        result.food_mask, dense_pixels, dense_points_mm, mesh_points_total, sampled_3d);
    if (sampled_2d.size() < 3) {
        throw std::runtime_error("Not enough sampled food surface points for triangulation");
    }

    cv::Rect bounds(0, 0, image_bgr.cols, image_bgr.rows);
    cv::Subdiv2D subdiv(bounds);
    for (const auto& point : sampled_2d) {
        subdiv.insert(point);
    }

    std::vector<cv::Vec6f> triangles;
    subdiv.getTriangleList(triangles);
    for (const auto& tri : triangles) {
        cv::Point2f p0(tri[0], tri[1]);
        cv::Point2f p1(tri[2], tri[3]);
        cv::Point2f p2(tri[4], tri[5]);

        const auto in_bounds = [&](const cv::Point2f& p) {
            return p.x >= 0.0f && p.y >= 0.0f && p.x < image_bgr.cols && p.y < image_bgr.rows;
        };
        if (!in_bounds(p0) || !in_bounds(p1) || !in_bounds(p2)) {
            continue;
        }

        const cv::Point centroid(
            static_cast<int>(std::round((p0.x + p1.x + p2.x) / 3.0f)),
            static_cast<int>(std::round((p0.y + p1.y + p2.y) / 3.0f)));
        if (result.food_mask.at<uchar>(std::clamp(centroid.y, 0, result.food_mask.rows - 1),
                                       std::clamp(centroid.x, 0, result.food_mask.cols - 1)) == 0) {
            continue;
        }

        auto nearest_index = [&](const cv::Point2f& p) {
            int best = -1;
            double best_dist = std::numeric_limits<double>::max();
            for (int i = 0; i < static_cast<int>(sampled_2d.size()); ++i) {
                const double dist = cv::norm(sampled_2d[i] - p);
                if (dist < best_dist) {
                    best_dist = dist;
                    best = i;
                }
            }
            return best;
        };

        const int i0 = nearest_index(p0);
        const int i1 = nearest_index(p1);
        const int i2 = nearest_index(p2);
        if (i0 < 0 || i1 < 0 || i2 < 0) {
            continue;
        }

        result.volume_mm3 += triangle_volume_above_plane(
            sampled_3d[i0], sampled_3d[i1], sampled_3d[i2], result.dish_plane);
    }

    return result;
}

}  // namespace food_volume_paper::volume
