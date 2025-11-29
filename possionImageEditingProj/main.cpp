#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>

#include <chrono>   // 用于统计时间

#include "amgx_solver.h"


// 输入输出目录（确保该目录存在！）
const std::string INPUT_IMG_DIR = "E:\\z_temp_project\\possionImageEditing\\data\\1";
const std::string OUTPUT_IMG_DIR = "E:\\z_temp_project\\possionImageEditing\\data\\output";

// 构造完整路径（注意：Windows 路径中的反斜杠需转义，或用正斜杠）
std::string BACKGROUND_IMG_PATH = INPUT_IMG_DIR + "\\bg.jpg";
std::string FOREGROUND_IMG_PATH = INPUT_IMG_DIR + "\\fg.jpg";
std::string MASK_IMG_PATH = INPUT_IMG_DIR + "\\mask.jpg";

const double GRADIENT_MIX_WEIGHT = 20;

// 辅助函数：将坐标转换为索引
int getPixelIndex(cv::Point p, int width) {
    return p.y * width + p.x;
}

// 辅助函数：将索引转换为坐标
cv::Point getIndexPixel(int idx, int width) {
    return cv::Point(idx % width, idx / width);
}
int main() {
    std::chrono::steady_clock::time_point t0;
    std::chrono::steady_clock::time_point t1;
    long long ms;
    
    // -------- 1. 读取图像 -------- //
    t0 = std::chrono::high_resolution_clock::now();

    cv::Mat bg = cv::imread(BACKGROUND_IMG_PATH, cv::IMREAD_COLOR);
    cv::Mat fg = cv::imread(FOREGROUND_IMG_PATH, cv::IMREAD_COLOR);
    cv::Mat mask = cv::imread(MASK_IMG_PATH, cv::IMREAD_GRAYSCALE);  // 掩码通常为灰度图

    if (bg.empty()) {
        std::cerr << "Error: Failed to load background image: " << BACKGROUND_IMG_PATH << std::endl;
        return -1;
    }
    if (fg.empty()) {
        std::cerr << "Error: Failed to load foreground image: " << FOREGROUND_IMG_PATH << std::endl;
        return -1;
    }
    if (mask.empty()) {
        std::cerr << "Error: Failed to load mask image: " << MASK_IMG_PATH << std::endl;
        return -1;
    }

    t1 = std::chrono::high_resolution_clock::now();
    ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    printf("[Time] 1. 读取图像 elapsed: %lld ms\n", ms);

    std::cout << "All images loaded successfully." << std::endl;
    std::cout << "Background size: " << bg.size() << std::endl;
    std::cout << "Foreground size: " << fg.size() << std::endl;
    std::cout << "Mask size: " << mask.size() << std::endl;

    // 可选：检查尺寸是否一致（泊松融合要求三者同尺寸）
    if (bg.size() != fg.size() || bg.size() != mask.size()) {
        std::cerr << "Warning: Image sizes do not match! Poisson fusion requires same dimensions." << std::endl;
        // 这里可以添加 resize 逻辑（略）
    }

    // -------- 2. 预处理掩码， 将 mask 归一化为 0/1 整数矩阵 -------- //
    cv::Mat processed_mask; // 用于存储处理后的掩码
    cv::threshold(mask, processed_mask, 127, 255, cv::THRESH_BINARY);
    processed_mask = processed_mask / 255;
    // -------- 3. 获取区域内的像素下标数组, 数组中的每个元素包含两个无符号整型数值（i, j）表示行号与列号 -------- //
    std::vector<cv::Point> pixelIndexInROIVec;
    cv::findNonZero(processed_mask, pixelIndexInROIVec);

    // 创建坐标到索引的映射，用于快速查找邻居像素在ROI中的索引
    std::unordered_map<int, int> coordToIndexMap;
    for (int i = 0; i < pixelIndexInROIVec.size(); ++i) {
        cv::Point p = pixelIndexInROIVec[i];
        int coordKey = getPixelIndex(p, processed_mask.cols);
        coordToIndexMap[coordKey] = i;
    }

    // -------- 4. 构建线性方程组 Af = b -------- //
    t0 = std::chrono::high_resolution_clock::now();

    int matrixASize = pixelIndexInROIVec.size();
    std::cout << "Number of foreground pixels: " << matrixASize << std::endl;
    // ---- 4.0 初始化并预分配 CSR 格式所需内存 ---- //
    //         由于非零元素总数不会超过 5 * N。
    //       - 为此，预先为稀疏矩阵 A 的 CSR 表示分配内存：
    //              - nonZeroValueVec:      预先 reserve 5 * matrixASize 个 double 元素的空间。
    //              - columnIndexVec:预先 reserve 5 * matrixASize 个 int 元素的空间。
    //       - 初始化其他结构：
    //              - rowPointerVec: 长度为 matrixASize+1 的整型数组，初始化为 {0, 0, ..., 0}。
    //              - b:           长度为 matrixASize 的双精度浮点型数组或 vector，初始可全为 0.0。
    std::vector<double> nonZeroValueVec;
    std::vector<int> columnIndexVec;
    std::vector<int> rowPointerVec(matrixASize + 1, 0);
    std::vector<std::vector<double>> b(3); // RGB三个通道

    nonZeroValueVec.reserve(5 * matrixASize);
    columnIndexVec.reserve(5 * matrixASize);

    for (int c = 0; c < 3; ++c) {
        b[c].resize(matrixASize, 0.0);
    }
    // ---- 4.1 遍历每个前景像素点，填充矩阵 A (CSR format) 和向量 b ---- //
    //   - 遍历第 3 步得到的非零坐标数组 pixelIndexInROIVec，当前像素索引为 index (从 0 到 matrixASize-1)。
    //   - 获取当前像素在原图中的坐标 (i, j) = pixelIndexInROIVec[index]。
    for (int index = 0; index < matrixASize; ++index) {
        // 检查当前像素 (i, j) 的上(i-1,j)、下(i+1,j)、左(i,j-1)、右(i,j+1)四个邻居。
        // 若存在至少一个邻居像素 (ni, nj) 满足以下任一条件：
        //  - 超出图像边界 (ni < 0 或 ni >= height 或 nj < 0 或 nj >= width)
        //  - 在图像边界内，但 processed_mask(ni, nj) == 0 (即该邻居是背景像素)
        //    则认为当前像素 index 是泊松融合区域的边界点。
        cv::Point currentPixel = pixelIndexInROIVec[index];
        int i = currentPixel.y;
        int j = currentPixel.x;
        // 检查四个邻居
        bool isBoundaryPixel = false;
        std::vector<cv::Point> neighbors = {
            cv::Point(j, i-1),  // 上
            cv::Point(j, i+1),  // 下
            cv::Point(j-1, i),  // 左
            cv::Point(j+1, i)   // 右
        };

        // 检查是否有边界条件
        for (auto& neighbor : neighbors) {
            // 检查是否超出图像边界
            if (neighbor.x < 0 || neighbor.x >= processed_mask.cols || 
                neighbor.y < 0 || neighbor.y >= processed_mask.rows) {
                isBoundaryPixel = true;
                break;
            }
            
            // 检查是否是背景像素
            if (processed_mask.at<uchar>(neighbor) == 0) {
                isBoundaryPixel = true;
                break;
            }
        }

        if (isBoundaryPixel) {
            // 4.1.1 处理边界条件像素 (Boundary Pixels):
            // 对于此边界点 index，在 CSR 格式中进行如下操作：
            //  - 在 nonZeroValueVec 向量末尾添加值 1.0。
            //  - 在 columnIndexVec 向量末尾添加列索引 index (因为 A[index][index] = 1)。
            //  - 设置右端向量 b[index] = bg(i, j) (使用背景图像对应位置的像素值作为边界值)。
            //  - 更新行指针 rowPointerVec[index + 1] = nonZeroValueVec.size() (记录下一行的起始位置)。
            // 在 nonZeroValueVec 向量末尾添加值 1.0
            nonZeroValueVec.push_back(1.0);
            // 在 columnIndexVec 向量末尾添加列索引 index (因为 A[index][index] = 1)
            columnIndexVec.push_back(index);
            
            // 设置右端向量 b[index] = bg(i, j) (使用背景图像对应位置的像素值作为边界值)
            cv::Vec3b bgPixel = bg.at<cv::Vec3b>(i, j);
            for (int c = 0; c < 3; ++c) {
                b[c][index] = static_cast<double>(bgPixel[c]);
            }
        } else {
            // 4.1.2 处理内部像素 (Interior Pixels):
            // a) 若当前像素 index 的所有四个合法邻居 (ni, nj) 都满足 processed_mask(ni, nj) == 1 (即都是前景像素)。
            //     则认为当前像素 index 是泊松融合区域的内部点。
            // b) 对于此内部点 index，执行以下操作：
            //    i) 计算拉普拉斯梯度引导项 gradient:
            //        gradient =  fg(i-1,j) + fg(i+1,j) + fg(i,j-1) + fg(i,j+1) - 4 * fg(i,j)
            //         (注意：此处必须使用前景图像 fg 来计算梯度，这是泊松图像编辑的核心约束)。
            //    ii) 在 CSR 格式中填充矩阵 A 的第 index 行:
            //        - 在 nonZeroValueVec 向量末尾添加值 -4.0。
            //        - 在 columnIndexVec 向量末尾添加列索引 index (对应 A[index][index] = -4)。
            //        - 对于每个合法的前景邻居 (ni, nj):
            //        - 找到 (ni, nj) 在 pixelIndexInROIVec 数组中的索引 neighbor_index。
            //           (可以通过查找 pixelIndexInROIVec 数组或预先建立坐标到索引的哈希映射来加速)
            //         - 在 nonZeroValueVec 向量末尾添加值 1.0。
            //         - 在 columnIndexVec 向量末尾添加列索引 neighbor_index (对应 A[index][neighbor_index] = 1)。
            //     iii) 设置右端向量 b[index] = gradient (将计算出的梯度值赋予 b 的对应位置)。
            //     iv) 更新行指针 rowPointerVec[index + 1] = nonZeroValueVec.size()。
    
            // 在 nonZeroValueVec 向量末尾添加值 -4.0 (对应 A[index][index] = -4)
            nonZeroValueVec.push_back(-4.0);
            // 在 columnIndexVec 向量末尾添加列索引 index
            columnIndexVec.push_back(index);

            // 对于每个合法的前景邻居，添加对应的矩阵元素
            for (auto& neighbor : neighbors) {
                if (neighbor.x >= 0 && neighbor.x < processed_mask.cols && 
                    neighbor.y >= 0 && neighbor.y < processed_mask.rows && 
                    processed_mask.at<uchar>(neighbor) == 1) {
                    
                    int neighborCoordKey = getPixelIndex(neighbor, processed_mask.cols);
                    int neighborIndex = coordToIndexMap[neighborCoordKey];
                    
                    // 在 nonZeroValueVec 向量末尾添加值 1.0
                    nonZeroValueVec.push_back(1.0);
                    // 在 columnIndexVec 向量末尾添加列索引 neighbor_index
                    columnIndexVec.push_back(neighborIndex);
                }
            }

            // 设置右端向量 b[index] = gradient
            cv::Vec3d gradient(0, 0, 0);
            cv::Vec3d fgCenter = fg.at<cv::Vec3b>(i, j);

            // 直接使用 前景图计算拉普拉斯算子
            // for (auto& neighbor : neighbors) {
            //     cv::Vec3d neighborPixel(0, 0, 0);
            //     if (neighbor.x >= 0 && neighbor.x < fg.cols && 
            //         neighbor.y >= 0 && neighbor.y < fg.rows) {
            //         cv::Vec3b neighborVal = fg.at<cv::Vec3b>(neighbor);
            //         neighborPixel = cv::Vec3d(neighborVal[0], neighborVal[1], neighborVal[2]);
            //     }
            //     gradient += neighborPixel;
            // }
            // gradient -= 4 * cv::Vec3d(fgCenter[0], fgCenter[1], fgCenter[2]);

            // 混合前景图的梯度计算 梯度
            cv::Vec3d bgCenter = bg.at<cv::Vec3b>(i, j);
            for (auto& neighbor : neighbors) {
                if (neighbor.x >= 0 && neighbor.x < bg.cols && 
                    neighbor.y >= 0 && neighbor.y < bg.rows) {
                    cv::Vec3b fgNeighbor = fg.at<cv::Vec3b>(neighbor);
                    cv::Vec3b bgNeighbor = bg.at<cv::Vec3b>(neighbor);
                    cv::Vec3d fgNeighborPixel = cv::Vec3d(fgNeighbor[0], fgNeighbor[1], fgNeighbor[2]);
                    cv::Vec3d bgNeighborPixel = cv::Vec3d(bgNeighbor[0], bgNeighbor[1], bgNeighbor[2]);

                    cv::Vec3d fgGradient = fgNeighborPixel - fgCenter;
                    cv::Vec3d bgGradient = bgNeighborPixel - bgCenter;

                    cv::Vec3d mixedGradient(0, 0, 0);

                    for (int channelIndex = 0; channelIndex < 3; ++channelIndex) {
                        if (std::abs(fgGradient[channelIndex] * GRADIENT_MIX_WEIGHT) > std::abs(bgGradient[channelIndex])) {
                            mixedGradient[channelIndex] += fgGradient[channelIndex];
                        } else {
                            mixedGradient[channelIndex] += bgGradient[channelIndex];
                        }
                    }
                    gradient += mixedGradient;
                }
            }
            // -------- -------- //
            for (int c = 0; c < 3; ++c) {
                b[c][index] = gradient[c];
            }
        }
        // 更新行指针
        rowPointerVec[index + 1] = static_cast<int>(nonZeroValueVec.size());
    }

    t1 = std::chrono::high_resolution_clock::now();
    ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    printf("[Time] 4. 构建线性方程组 Af = b elapsed: %lld ms\n", ms);

    std::cout << "Linear system constructed successfully." << std::endl;
    std::cout << "Values size: " << nonZeroValueVec.size() << std::endl;
    std::cout << "Column index size: " << columnIndexVec.size() << std::endl;
    std::cout << "Row pointer size: " << rowPointerVec.size() << std::endl;

    // 输出部分矩阵信息用于验证
    std::cout << "First few elements of the linear system:" << std::endl;
    for (int i = 0; i < std::min(10, static_cast<int>(matrixASize)); ++i) {
        std::cout << "Row " << i << ": ";
        int start = rowPointerVec[i];
        int end = rowPointerVec[i + 1];
        for (int j = start; j < end; ++j) {
            std::cout << "(" << nonZeroValueVec[j] << ", col=" << columnIndexVec[j] << ") ";
        }
        std::cout << "| b_R=" << b[0][i] << ", b_G=" << b[1][i] << ", b_B=" << b[2][i] << std::endl;
    }

    // -------- 5. 使用 AMGX 求解线性方程组 -------- //
    //（对 R/G/B 三个通道分别求解）
    t0 = std::chrono::high_resolution_clock::now();

    std::vector<double> fxR(matrixASize);
    std::vector<double> fxG(matrixASize);
    std::vector<double> fxB(matrixASize);

    int nonZerosNum = static_cast<int>(nonZeroValueVec.size());    // 非零元的数量

    // 进入 amgx 求解流程, 使用多重网格法求解

    // 求解 R 通道
    int ret = solve_linear_system_amg(
        matrixASize,
        nonZerosNum,
        rowPointerVec.data(),
        columnIndexVec.data(),
        nonZeroValueVec.data(),
        b[2].data(),   // OpenCV 是 BGR 顺序！注意：b[0]=Blue, b[1]=Green, b[2]=Red
        fxR.data()
    );

    t1 = std::chrono::high_resolution_clock::now();
    ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    printf("[Time]  5. 使用 AMGX 求解线性方程组 单个通道 elapsed: %lld ms\n", ms);

    if (ret != 0) {
        std::cerr << "AMGX solver failed for Red channel, error code: " << ret << std::endl;
        return -1;
    }

    // 求解 G 通道
    ret = solve_linear_system_amg(
        matrixASize,
        nonZerosNum,
        rowPointerVec.data(),
        columnIndexVec.data(),
        nonZeroValueVec.data(),
        b[1].data(),
        fxG.data()
    );
    if (ret != 0) {
        std::cerr << "AMGX solver failed for Green channel, error code: " << ret << std::endl;
        return -1;
    }

    // 求解 B 通道
    ret = solve_linear_system_amg(
        matrixASize,
        nonZerosNum,
        rowPointerVec.data(),
        columnIndexVec.data(),
        nonZeroValueVec.data(),
        b[0].data(),
        fxB.data()
    );
    if (ret != 0) {
        std::cerr << "AMGX solver failed for Blue channel, error code: " << ret << std::endl;
        return -1;
    }

    t1 = std::chrono::high_resolution_clock::now();
    ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    printf("[Time]  5. 使用 AMGX 求解线性方程组 三个通道 elapsed: %lld ms\n", ms);

    std::cout << "All three channels solved successfully." << std::endl;
    // -------- 6. 合成结果图像 -------- //
    cv::Mat result = bg.clone(); // 初始化为背景

    t0 = std::chrono::high_resolution_clock::now();
    // 将求解结果填回对应像素位置
    for (int idx = 0; idx < matrixASize; ++idx) {
        cv::Point p = pixelIndexInROIVec[idx];
        // 限制解在 [0, 255] 范围内，并四舍五入
        uchar blue  = static_cast<uchar>(std::max(0.0, std::min(255.0, fxB[idx])));
        uchar green = static_cast<uchar>(std::max(0.0, std::min(255.0, fxG[idx])));
        uchar red   = static_cast<uchar>(std::max(0.0, std::min(255.0, fxR[idx])));

        result.at<cv::Vec3b>(p) = cv::Vec3b(blue, green, red);
    }
    
    t1 = std::chrono::high_resolution_clock::now();
    ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    printf("[Time]  6. 合成结果图像 elapsed: %lld ms\n", ms);

    // -------- 7. 将结果写入 output 目录-------- //
    bool success = true;
    success &= cv::imwrite(OUTPUT_IMG_DIR + "\\result.jpg", result);

    if (!success) {
        std::cerr << "Error: Failed to write output images!" << std::endl;
        return -1;
    }

    std::cout << "Images saved to: " << OUTPUT_IMG_DIR << std::endl;
    return 0;
}