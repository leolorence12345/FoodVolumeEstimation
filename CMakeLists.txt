cmake_minimum_required(VERSION 3.18)
project(FoodVolumeEstimationPaperCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d features2d xfeatures2d)

add_library(food_volume_paper
    cpp/src/calibration/feature_matching.cpp
    cpp/src/calibration/pose_estimation.cpp
    cpp/src/calibration/scale_estimation.cpp
    cpp/src/reconstruction/rectification.cpp
    cpp/src/reconstruction/stereo_matching.cpp
    cpp/src/reconstruction/point_cloud.cpp
    cpp/src/volume/volume_estimation.cpp
)

target_include_directories(food_volume_paper
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(food_volume_paper PUBLIC ${OpenCV_LIBS})

add_executable(pair_check_cpp cpp/apps/pair_check.cpp)
target_link_libraries(pair_check_cpp PRIVATE food_volume_paper)
