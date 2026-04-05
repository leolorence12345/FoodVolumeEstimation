#include "food_volume_paper/calibration/pose_estimation.hpp"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>

namespace food_volume_paper::calibration {

namespace {

cv::Mat points_to_homogeneous(const cv::Mat& points) {
    cv::Mat homogeneous(points.rows, 3, CV_64F);
    for (int i = 0; i < points.rows; ++i) {
        homogeneous.at<double>(i, 0) = points.at<double>(i, 0);
        homogeneous.at<double>(i, 1) = points.at<double>(i, 1);
        homogeneous.at<double>(i, 2) = 1.0;
    }
    return homogeneous;
}

double mlesac_fitness(const cv::Mat& distances, double threshold) {
    double total = 0.0;
    for (int i = 0; i < distances.rows; ++i) {
        total += std::max(threshold - distances.at<double>(i, 0), 0.0);
    }
    return total;
}

std::vector<int> sample_indices(int population, int sample_size, std::mt19937& rng) {
    std::vector<int> indices(population);
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), rng);
    indices.resize(sample_size);
    return indices;
}

cv::Mat subset_rows(const cv::Mat& points, const std::vector<int>& indices) {
    cv::Mat subset(static_cast<int>(indices.size()), points.cols, points.type());
    for (int i = 0; i < static_cast<int>(indices.size()); ++i) {
        points.row(indices[i]).copyTo(subset.row(i));
    }
    return subset;
}

cv::Mat mask_from_distances(const cv::Mat& distances, double threshold) {
    cv::Mat mask(distances.rows, 1, CV_8U, cv::Scalar(0));
    for (int i = 0; i < distances.rows; ++i) {
        if (distances.at<double>(i, 0) < threshold) {
            mask.at<uchar>(i, 0) = 1;
        }
    }
    return mask;
}

std::vector<int> mask_indices(const cv::Mat& mask) {
    std::vector<int> indices;
    for (int i = 0; i < mask.rows; ++i) {
        if (mask.at<uchar>(i, 0) != 0) {
            indices.push_back(i);
        }
    }
    return indices;
}

}  // namespace

cv::Mat symmetric_epipolar_distance(
    const cv::Mat& fundamental_matrix,
    const cv::Mat& points1,
    const cv::Mat& points2) {
    cv::Mat p1h = points_to_homogeneous(points1);
    cv::Mat p2h = points_to_homogeneous(points2);

    cv::Mat fp1 = (fundamental_matrix * p1h.t()).t();
    cv::Mat ftp2 = (fundamental_matrix.t() * p2h.t()).t();
    cv::Mat distances(points1.rows, 1, CV_64F);

    for (int i = 0; i < points1.rows; ++i) {
        const double numerator =
            std::pow(p2h.row(i).dot(fp1.row(i)), 2.0);
        const double denominator =
            std::pow(fp1.at<double>(i, 0), 2.0) +
            std::pow(fp1.at<double>(i, 1), 2.0) +
            std::pow(ftp2.at<double>(i, 0), 2.0) +
            std::pow(ftp2.at<double>(i, 1), 2.0);
        distances.at<double>(i, 0) = numerator / std::max(denominator, 1e-12);
    }
    return distances;
}

double estimate_adaptive_threshold(
    const cv::Mat& fundamental_matrix,
    const cv::Mat& points1,
    const cv::Mat& points2,
    double max_noise_pollution,
    int random_pairs) {
    cv::Mat data_distances = symmetric_epipolar_distance(fundamental_matrix, points1, points2);

    std::vector<double> data_values(points1.rows);
    for (int i = 0; i < points1.rows; ++i) {
        data_values[i] = data_distances.at<double>(i, 0);
    }
    std::sort(data_values.begin(), data_values.end());

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> distrib(0, points1.rows - 1);
    std::vector<double> noise_values;
    noise_values.reserve(random_pairs);
    for (int i = 0; i < random_pairs; ++i) {
        cv::Mat point1 = points1.row(distrib(rng)).clone();
        cv::Mat point2 = points2.row(distrib(rng)).clone();
        noise_values.push_back(symmetric_epipolar_distance(fundamental_matrix, point1, point2).at<double>(0, 0));
    }
    std::sort(noise_values.begin(), noise_values.end());

    double best_threshold = data_values[static_cast<int>(0.9 * (data_values.size() - 1))];
    double best_delta = 0.0;
    for (int i = 1; i < 99; ++i) {
        const double delta = static_cast<double>(i) / 100.0;
        const int q = static_cast<int>(delta * (data_values.size() - 1));
        const double threshold = data_values[q];
        const double cdf_noise = static_cast<double>(
            std::upper_bound(noise_values.begin(), noise_values.end(), threshold) - noise_values.begin()) /
            static_cast<double>(noise_values.size());
        const double fdrb = cdf_noise / delta;
        if (fdrb < max_noise_pollution && delta > best_delta) {
            best_delta = delta;
            best_threshold = threshold;
        }
    }
    return best_threshold;
}

PoseEstimationResult estimate_relative_pose_paper(
    const cv::Mat& points1,
    const cv::Mat& points2,
    const cv::Mat& intrinsics,
    double max_noise_pollution,
    int max_iterations) {
    if (points1.rows < 5 || points2.rows < 5) {
        throw std::runtime_error("Need at least 5 matches for the paper's 5-point pose estimation");
    }

    std::mt19937 rng(42);
    PoseEstimationResult best;
    double best_fitness = -1.0;
    double threshold = 3.0;

    for (int iter = 0; iter < max_iterations; ++iter) {
        const std::vector<int> seed = sample_indices(points1.rows, 5, rng);
        const cv::Mat sample1 = subset_rows(points1, seed);
        const cv::Mat sample2 = subset_rows(points2, seed);

        cv::Mat essential = cv::findEssentialMat(
            sample1,
            sample2,
            intrinsics,
            cv::RANSAC,
            0.999,
            1.0);
        if (essential.empty()) {
            continue;
        }

        if (essential.rows != 3) {
            essential = essential.rowRange(0, 3).clone();
        }

        const cv::Mat fundamental = intrinsics.t().inv() * essential * intrinsics.inv();
        const double adaptive = estimate_adaptive_threshold(
            fundamental, points1, points2, max_noise_pollution);
        const cv::Mat distances = symmetric_epipolar_distance(fundamental, points1, points2);
        const double fitness = mlesac_fitness(distances, adaptive);

        if (fitness > best_fitness) {
            best_fitness = fitness;
            best.fundamental_matrix = fundamental.clone();
            best.essential_matrix = essential.clone();
            best.inlier_mask = mask_from_distances(distances, adaptive);
            best.adaptive_threshold = adaptive;
            threshold = adaptive;

            const std::vector<int> inliers = mask_indices(best.inlier_mask);
            if (static_cast<int>(inliers.size()) >= 10) {
                const std::vector<int> lo_seed = sample_indices(static_cast<int>(inliers.size()), 10, rng);
                std::vector<int> absolute_lo_seed;
                absolute_lo_seed.reserve(lo_seed.size());
                for (int index : lo_seed) {
                    absolute_lo_seed.push_back(inliers[index]);
                }
                const cv::Mat lo_points1 = subset_rows(points1, absolute_lo_seed);
                const cv::Mat lo_points2 = subset_rows(points2, absolute_lo_seed);
                cv::Mat lo_essential = cv::findEssentialMat(
                    lo_points1, lo_points2, intrinsics, cv::RANSAC, 0.999, 1.0);
                if (!lo_essential.empty()) {
                    if (lo_essential.rows != 3) {
                        lo_essential = lo_essential.rowRange(0, 3).clone();
                    }
                    const cv::Mat lo_fundamental = intrinsics.t().inv() * lo_essential * intrinsics.inv();
                    const double lo_threshold = estimate_adaptive_threshold(
                        lo_fundamental, points1, points2, max_noise_pollution);
                    const cv::Mat lo_distances = symmetric_epipolar_distance(lo_fundamental, points1, points2);
                    const double lo_fitness = mlesac_fitness(lo_distances, lo_threshold);
                    if (lo_fitness > best_fitness) {
                        best_fitness = lo_fitness;
                        best.fundamental_matrix = lo_fundamental.clone();
                        best.essential_matrix = lo_essential.clone();
                        best.inlier_mask = mask_from_distances(lo_distances, lo_threshold);
                        best.adaptive_threshold = lo_threshold;
                        threshold = lo_threshold;
                    }
                }
            }
        }
    }

    const std::vector<int> inlier_ids = mask_indices(best.inlier_mask);
    const cv::Mat inlier_points1 = subset_rows(points1, inlier_ids);
    const cv::Mat inlier_points2 = subset_rows(points2, inlier_ids);
    cv::Mat pose_mask;
    cv::Mat essential_for_pose = cv::findEssentialMat(
        inlier_points1,
        inlier_points2,
        intrinsics,
        cv::RANSAC,
        0.999,
        1.0,
        pose_mask);
    if (essential_for_pose.rows != 3) {
        essential_for_pose = essential_for_pose.rowRange(0, 3).clone();
    }
    cv::Mat cheirality_mask;
    cv::recoverPose(essential_for_pose, inlier_points1, inlier_points2, intrinsics,
                    best.rotation, best.translation, cheirality_mask);
    best.essential_matrix = essential_for_pose;
    return best;
}

cv::Mat triangulate_sparse_point_cloud(
    const cv::Mat& points1,
    const cv::Mat& points2,
    const cv::Mat& intrinsics,
    const cv::Mat& rotation,
    const cv::Mat& translation) {
    cv::Mat projection1 = cv::Mat::zeros(3, 4, CV_64F);
    intrinsics.copyTo(projection1.colRange(0, 3));

    cv::Mat pose2 = cv::Mat::zeros(3, 4, CV_64F);
    rotation.copyTo(pose2.colRange(0, 3));
    translation.copyTo(pose2.col(3));
    cv::Mat projection2 = intrinsics * pose2;

    cv::Mat homogeneous_points;
    cv::triangulatePoints(projection1, projection2, points1.t(), points2.t(), homogeneous_points);

    cv::Mat points3d(points1.rows, 3, CV_64F);
    for (int i = 0; i < points1.rows; ++i) {
        const double w = homogeneous_points.at<double>(3, i);
        points3d.at<double>(i, 0) = homogeneous_points.at<double>(0, i) / w;
        points3d.at<double>(i, 1) = homogeneous_points.at<double>(1, i) / w;
        points3d.at<double>(i, 2) = homogeneous_points.at<double>(2, i) / w;
    }
    return points3d;
}

}  // namespace food_volume_paper::calibration
