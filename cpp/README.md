# C++ Paper Pipeline

This directory contains the beginning of a paper-faithful C++ implementation of
"Two-view 3D Reconstruction for Food Volume Estimation".

Why C++:
- the paper reports a C++ implementation
- OpenCV SURF support is practical only in a custom NONFREE-enabled build
- the dense stereo path is performance-sensitive

Current structure:
- `cpp/src/calibration`: SURF matching and paper-style relative pose estimation
- `cpp/src/reconstruction`: radial rectification, disparity preview, point cloud
- `cpp/apps/pair_check.cpp`: simple executable for testing a stereo pair

Build requirements:
- OpenCV built with `opencv_contrib`
- `OPENCV_ENABLE_NONFREE=ON`
- CMake 3.18+

Example build:

```bash
cmake -S . -B build -DOpenCV_DIR=/path/to/opencv/build
cmake --build build -j
./build/pair_check_cpp tests/image1.jpeg tests/image2.jpeg
```

Important note:
- `SURF` is a hard requirement in this C++ path because that is what the paper used.
- Until a NONFREE-enabled OpenCV is provided, this target is expected not to compile.
