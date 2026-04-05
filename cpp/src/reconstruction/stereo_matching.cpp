#include "food_volume_paper/reconstruction/stereo_matching.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace food_volume_paper::reconstruction {

namespace {

cv::Mat compute_census_transform(const cv::Mat& image_gray, int window_size) {
    const int half = window_size / 2;
    cv::Mat padded;
    cv::copyMakeBorder(image_gray, padded, half, half, half, half, cv::BORDER_REPLICATE);

    cv::Mat census(image_gray.size(), CV_64F, cv::Scalar(0));
    for (int y = 0; y < image_gray.rows; ++y) {
        for (int x = 0; x < image_gray.cols; ++x) {
            const int center = image_gray.at<uchar>(y, x);
            std::uint64_t bits = 0;
            int bit_index = 0;
            for (int dy = -half; dy <= half; ++dy) {
                for (int dx = -half; dx <= half; ++dx) {
                    if (dx == 0 && dy == 0) {
                        continue;
                    }
                    const int neighbor = padded.at<uchar>(y + dy + half, x + dx + half);
                    if (neighbor > center) {
                        bits |= (static_cast<std::uint64_t>(1) << bit_index);
                    }
                    ++bit_index;
                }
            }
            census.at<double>(y, x) = static_cast<double>(bits);
        }
    }
    return census;
}

inline int hamming_distance(std::uint64_t a, std::uint64_t b) {
    return __builtin_popcountll(a ^ b);
}

cv::Mat compute_local_variance(const cv::Mat& image_gray, int window_size) {
    cv::Mat image_f;
    image_gray.convertTo(image_f, CV_32F);

    cv::Mat mean;
    cv::blur(image_f, mean, cv::Size(window_size, window_size));

    cv::Mat squared;
    cv::multiply(image_f, image_f, squared);
    cv::Mat mean_squared;
    cv::blur(squared, mean_squared, cv::Size(window_size, window_size));

    cv::Mat variance = mean_squared - mean.mul(mean);
    cv::max(variance, 1e-3f, variance);
    return variance;
}

cv::Mat dp_rows(const cv::Mat& census1,
                const cv::Mat& census2,
                const cv::Mat& mask,
                int min_disparity,
                int max_disparity,
                const cv::Mat& variance,
                double smoothness_weight) {
    const int rows = census1.rows;
    const int cols = census1.cols;
    const int n_disp = max_disparity - min_disparity;
    cv::Mat disparity(rows, cols, CV_32F, cv::Scalar(0));

    std::vector<float> previous(n_disp, 0.0f);
    std::vector<float> current(n_disp, 0.0f);
    std::vector<float> next(n_disp, 0.0f);
    std::vector<int> best_indices(cols, 0);

    for (int r = 0; r < rows; ++r) {
        if (cv::countNonZero(mask.row(r)) == 0) {
            continue;
        }

        std::vector<std::vector<float>> dp(cols, std::vector<float>(n_disp, std::numeric_limits<float>::infinity()));
        for (int d = 0; d < n_disp; ++d) {
            dp[0][d] = 0.0f;
        }

        for (int c = 0; c < cols; ++c) {
            if (mask.at<uchar>(r, c) == 0) {
                continue;
            }

            for (int d = 0; d < n_disp; ++d) {
                const int disparity_value = min_disparity + d;
                const int c2 = c - disparity_value;
                if (c2 < 0 || c2 >= cols) {
                    continue;
                }

                const auto code1 = static_cast<std::uint64_t>(census1.at<double>(r, c));
                const auto code2 = static_cast<std::uint64_t>(census2.at<double>(r, c2));
                const float data_cost = static_cast<float>(hamming_distance(code1, code2));

                if (c == 0) {
                    dp[c][d] = data_cost;
                    continue;
                }

                const float lambda = static_cast<float>(smoothness_weight / variance.at<float>(r, c));
                float best_prev = std::numeric_limits<float>::infinity();
                for (int pd = 0; pd < n_disp; ++pd) {
                    const float candidate = dp[c - 1][pd] + lambda * std::abs(d - pd);
                    best_prev = std::min(best_prev, candidate);
                }
                dp[c][d] = data_cost + best_prev;
            }
        }

        for (int c = 0; c < cols; ++c) {
            int best_d = 0;
            float best_cost = std::numeric_limits<float>::infinity();
            for (int d = 0; d < n_disp; ++d) {
                if (dp[c][d] < best_cost) {
                    best_cost = dp[c][d];
                    best_d = d;
                }
            }
            disparity.at<float>(r, c) = static_cast<float>(min_disparity + best_d);
        }
    }
    return disparity;
}

}  // namespace

cv::Mat resize_to_dish_area(
    const cv::Mat& image,
    const cv::Mat& dish_mask,
    cv::Mat& resized_mask,
    double& scale_factor,
    int target_area) {
    const double dish_area = static_cast<double>(cv::countNonZero(dish_mask));
    if (dish_area <= 0.0) {
        scale_factor = 1.0;
        resized_mask = dish_mask.clone();
        return image.clone();
    }

    scale_factor = std::sqrt(static_cast<double>(target_area) / dish_area);
    const cv::Size resized_size(
        std::max(1, static_cast<int>(std::round(image.cols * scale_factor))),
        std::max(1, static_cast<int>(std::round(image.rows * scale_factor))));

    cv::Mat resized_image;
    cv::resize(image, resized_image, resized_size, 0.0, 0.0, cv::INTER_LINEAR);
    cv::resize(dish_mask, resized_mask, resized_size, 0.0, 0.0, cv::INTER_NEAREST);
    return resized_image;
}

cv::Mat compute_disparity_map_sgbm_preview(
    const cv::Mat& image1_rectified,
    const cv::Mat& image2_rectified,
    const cv::Mat& dish_mask,
    int min_disparity,
    int max_disparity) {
    int num_disparities = std::max(16, ((max_disparity - min_disparity + 15) / 16) * 16);
    auto stereo = cv::StereoSGBM::create(
        std::max(0, min_disparity),
        num_disparities,
        9,
        8 * 9 * 9,
        32 * 9 * 9,
        1,
        63,
        10,
        100,
        32,
        cv::StereoSGBM::MODE_SGBM_3WAY);

    cv::Mat raw_disparity;
    stereo->compute(image1_rectified, image2_rectified, raw_disparity);
    raw_disparity.convertTo(raw_disparity, CV_32F, 1.0 / 16.0);

    cv::Mat masked(raw_disparity.size(), CV_32F, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    raw_disparity.copyTo(masked, dish_mask);
    return masked;
}

cv::Mat compute_disparity_map_hierarchical_dp(
    const cv::Mat& image1_rectified,
    const cv::Mat& image2_rectified,
    const cv::Mat& dish_mask,
    int min_disparity,
    int max_disparity,
    int levels,
    int census_window,
    double smoothness_weight) {
    std::vector<cv::Mat> pyramid1 = {image1_rectified.clone()};
    std::vector<cv::Mat> pyramid2 = {image2_rectified.clone()};
    std::vector<cv::Mat> masks = {dish_mask.clone()};

    for (int level = 1; level < levels; ++level) {
        cv::Mat down1, down2, down_mask;
        cv::pyrDown(pyramid1.back(), down1);
        cv::pyrDown(pyramid2.back(), down2);
        cv::resize(masks.back(), down_mask, down1.size(), 0.0, 0.0, cv::INTER_NEAREST);
        pyramid1.push_back(down1);
        pyramid2.push_back(down2);
        masks.push_back(down_mask);
    }

    cv::Mat disparity;
    for (int level = levels - 1; level >= 0; --level) {
        const cv::Mat& img1 = pyramid1[level];
        const cv::Mat& img2 = pyramid2[level];
        const cv::Mat& mask = masks[level];

        const int scale = 1 << level;
        int level_min = min_disparity / scale;
        int level_max = max_disparity / scale;
        if (level_max <= level_min) {
            level_max = level_min + 1;
        }

        const cv::Mat census1 = compute_census_transform(img1, census_window);
        const cv::Mat census2 = compute_census_transform(img2, census_window);
        const cv::Mat variance = compute_local_variance(img1, census_window);
        disparity = dp_rows(census1, census2, mask, level_min, level_max, variance, smoothness_weight);

        if (level > 0) {
            cv::Mat upsampled;
            cv::resize(disparity, upsampled, pyramid1[level - 1].size(), 0.0, 0.0, cv::INTER_LINEAR);
            disparity = upsampled * 2.0f;
        }
    }

    cv::Mat median_filtered;
    cv::medianBlur(disparity, median_filtered, 5);

    cv::Mat result(disparity.size(), CV_32F, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    median_filtered.copyTo(result, dish_mask);
    return result;
}

}  // namespace food_volume_paper::reconstruction
