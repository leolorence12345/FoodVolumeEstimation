#include "food_volume_paper/calibration/feature_matching.hpp"

#include <opencv2/features2d.hpp>
#include <opencv2/xfeatures2d.hpp>

#include <stdexcept>
#include <unordered_map>

namespace food_volume_paper::calibration {

namespace {

cv::Mat keypoints_to_points(const std::vector<cv::KeyPoint>& keypoints,
                            const std::vector<cv::DMatch>& matches,
                            bool use_query_indices) {
    cv::Mat points(static_cast<int>(matches.size()), 2, CV_64F);
    for (int i = 0; i < static_cast<int>(matches.size()); ++i) {
        const cv::KeyPoint& keypoint =
            use_query_indices ? keypoints[matches[i].queryIdx] : keypoints[matches[i].trainIdx];
        points.at<double>(i, 0) = keypoint.pt.x;
        points.at<double>(i, 1) = keypoint.pt.y;
    }
    return points;
}

}  // namespace

MatchData detect_and_match_surf(
    const cv::Mat& image1_gray,
    const cv::Mat& image2_gray,
    double hessian_threshold,
    double distinctiveness_ratio) {
    if (image1_gray.empty() || image2_gray.empty()) {
        throw std::runtime_error("Input images must be non-empty");
    }

    cv::Ptr<cv::Feature2D> detector = cv::xfeatures2d::SURF::create(hessian_threshold);

    MatchData data;
    cv::Mat descriptors1;
    cv::Mat descriptors2;
    detector->detectAndCompute(image1_gray, cv::noArray(), data.keypoints1, descriptors1);
    detector->detectAndCompute(image2_gray, cv::noArray(), data.keypoints2, descriptors2);

    cv::FlannBasedMatcher matcher(
        cv::makePtr<cv::flann::KDTreeIndexParams>(5),
        cv::makePtr<cv::flann::SearchParams>(50));

    std::vector<std::vector<cv::DMatch>> matches12;
    std::vector<std::vector<cv::DMatch>> matches21;
    matcher.knnMatch(descriptors1, descriptors2, matches12, 2);
    matcher.knnMatch(descriptors2, descriptors1, matches21, 2);

    const double lowe_threshold = 1.0 / distinctiveness_ratio;
    std::unordered_map<int, cv::DMatch> forward;
    std::unordered_map<int, cv::DMatch> backward;

    for (const auto& pair : matches12) {
        if (pair.size() == 2 && pair[0].distance < lowe_threshold * pair[1].distance) {
            forward[pair[0].queryIdx] = pair[0];
        }
    }
    for (const auto& pair : matches21) {
        if (pair.size() == 2 && pair[0].distance < lowe_threshold * pair[1].distance) {
            backward[pair[0].queryIdx] = pair[0];
        }
    }

    for (const auto& item : forward) {
        const cv::DMatch& match = item.second;
        auto reverse = backward.find(match.trainIdx);
        if (reverse != backward.end() && reverse->second.trainIdx == match.queryIdx) {
            data.matches.push_back(match);
        }
    }

    data.points1 = keypoints_to_points(data.keypoints1, data.matches, true);
    data.points2 = keypoints_to_points(data.keypoints2, data.matches, false);
    return data;
}

}  // namespace food_volume_paper::calibration
