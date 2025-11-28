#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>

// 输入输出目录（确保该目录存在！）
const std::string INPUT_IMG_DIR = "E:\\z_temp_project\\possionImageEditing\\data\\1";
const std::string OUTPUT_IMG_DIR = "E:\\z_temp_project\\possionImageEditing\\data\\output";

// 构造完整路径（注意：Windows 路径中的反斜杠需转义，或用正斜杠）
std::string BACKGROUND_IMG_PATH = INPUT_IMG_DIR + "\\bg.jpg";
std::string FOREGROUND_IMG_PATH = INPUT_IMG_DIR + "\\fg.jpg";
std::string MASK_IMG_PATH = INPUT_IMG_DIR + "\\mask.jpg";

// 辅助函数：将坐标转换为索引
int getPixelIndex(cv::Point p, int width) {
    return p.y * width + p.x;
}

// 辅助函数：将索引转换为坐标
cv::Point getIndexPixel(int idx, int width) {
    return cv::Point(idx % width, idx / width);
}
int main() {
    // -------- 1. 读取图像 -------- //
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

    // -------- 4. 构建线性系统 Af = b -------- //
    int N = pixelIndexInROIVec.size();
    std::cout << "Number of foreground pixels: " << N << std::endl;
    // ---- 4.0 初始化并预分配 CSR 格式所需内存 ---- //
    //         由于非零元素总数不会超过 5 * N。
    //       - 为此，预先为稀疏矩阵 A 的 CSR 表示分配内存：
    //              - values:      预先 reserve 5 * N 个 double 元素的空间。
    //              - column_index:预先 reserve 5 * N 个 int 元素的空间。
    //       - 初始化其他结构：
    //              - row_pointer: 长度为 N+1 的整型数组，初始化为 {0, 0, ..., 0}。
    //              - b:           长度为 N 的双精度浮点型数组或 vector，初始可全为 0.0。
    std::vector<double> values;
    std::vector<int> column_index;
    std::vector<int> row_pointer(N + 1, 0);
    std::vector<std::vector<double>> b(3); // RGB三个通道

    values.reserve(5 * N);
    column_index.reserve(5 * N);

    for (int c = 0; c < 3; ++c) {
        b[c].resize(N, 0.0);
    }
    // ---- 4.1 遍历每个前景像素点，填充矩阵 A (CSR format) 和向量 b ---- //
    //   - 遍历第 3 步得到的非零坐标数组 pixelIndexInROIVec，当前像素索引为 index (从 0 到 N-1)。
    //   - 获取当前像素在原图中的坐标 (i, j) = pixelIndexInROIVec[index]。
    for (int index = 0; index < N; ++index) {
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
            //  - 在 values 向量末尾添加值 1.0。
            //  - 在 column_index 向量末尾添加列索引 index (因为 A[index][index] = 1)。
            //  - 设置右端向量 b[index] = bg(i, j) (使用背景图像对应位置的像素值作为边界值)。
            //  - 更新行指针 row_pointer[index + 1] = values.size() (记录下一行的起始位置)。
            // 在 values 向量末尾添加值 1.0
            values.push_back(1.0);
            // 在 column_index 向量末尾添加列索引 index (因为 A[index][index] = 1)
            column_index.push_back(index);
            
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
            //    i) 计算拉普拉斯梯度引导项 g:
            //        g =  fg(i-1,j) + fg(i+1,j) + fg(i,j-1) + fg(i,j+1) - 4 * fg(i,j)
            //         (注意：此处必须使用前景图像 fg 来计算梯度，这是泊松图像编辑的核心约束)。
            //    ii) 在 CSR 格式中填充矩阵 A 的第 index 行:
            //        - 在 values 向量末尾添加值 -4.0。
            //        - 在 column_index 向量末尾添加列索引 index (对应 A[index][index] = -4)。
            //        - 对于每个合法的前景邻居 (ni, nj):
            //        - 找到 (ni, nj) 在 pixelIndexInROIVec 数组中的索引 neighbor_index。
            //           (可以通过查找 pixelIndexInROIVec 数组或预先建立坐标到索引的哈希映射来加速)
            //         - 在 values 向量末尾添加值 1.0。
            //         - 在 column_index 向量末尾添加列索引 neighbor_index (对应 A[index][neighbor_index] = 1)。
            //     iii) 设置右端向量 b[index] = g (将计算出的梯度值赋予 b 的对应位置)。
            //     iv) 更新行指针 row_pointer[index + 1] = values.size()。
            cv::Vec3d fgCenter = fg.at<cv::Vec3b>(i, j);
            cv::Vec3d g(0, 0, 0);
            
            for (auto& neighbor : neighbors) {
                cv::Vec3d neighborPixel(0, 0, 0);
                if (neighbor.x >= 0 && neighbor.x < fg.cols && 
                    neighbor.y >= 0 && neighbor.y < fg.rows) {
                    cv::Vec3b neighborVal = fg.at<cv::Vec3b>(neighbor);
                    neighborPixel = cv::Vec3d(neighborVal[0], neighborVal[1], neighborVal[2]);
                }
                g += neighborPixel;
            }
            g -= 4 * cv::Vec3d(fgCenter[0], fgCenter[1], fgCenter[2]);

            // 在 values 向量末尾添加值 -4.0 (对应 A[index][index] = -4)
            values.push_back(-4.0);
            // 在 column_index 向量末尾添加列索引 index
            column_index.push_back(index);

            // 对于每个合法的前景邻居，添加对应的矩阵元素
            for (auto& neighbor : neighbors) {
                if (neighbor.x >= 0 && neighbor.x < processed_mask.cols && 
                    neighbor.y >= 0 && neighbor.y < processed_mask.rows && 
                    processed_mask.at<uchar>(neighbor) == 1) {
                    
                    int neighborCoordKey = getPixelIndex(neighbor, processed_mask.cols);
                    int neighborIndex = coordToIndexMap[neighborCoordKey];
                    
                    // 在 values 向量末尾添加值 1.0
                    values.push_back(1.0);
                    // 在 column_index 向量末尾添加列索引 neighbor_index
                    column_index.push_back(neighborIndex);
                }
            }

            // 设置右端向量 b[index] = g
            for (int c = 0; c < 3; ++c) {
                b[c][index] = g[c];
            }
        }
        // 更新行指针
        row_pointer[index + 1] = static_cast<int>(values.size());
    }

    std::cout << "Linear system constructed successfully." << std::endl;
    std::cout << "Values size: " << values.size() << std::endl;
    std::cout << "Column index size: " << column_index.size() << std::endl;
    std::cout << "Row pointer size: " << row_pointer.size() << std::endl;

    // 输出部分矩阵信息用于验证
    std::cout << "First few elements of the linear system:" << std::endl;
    for (int i = 0; i < std::min(10, static_cast<int>(N)); ++i) {
        std::cout << "Row " << i << ": ";
        int start = row_pointer[i];
        int end = row_pointer[i + 1];
        for (int j = start; j < end; ++j) {
            std::cout << "(" << values[j] << ", col=" << column_index[j] << ") ";
        }
        std::cout << "| b_R=" << b[0][i] << ", b_G=" << b[1][i] << ", b_B=" << b[2][i] << std::endl;
    }

    // -------- 5. 使用 AMGX 求解线性系统 -------- //
    // 进入 amgx 求解流程, 使用多重网格法求解

    // -------- 6. 合成结果图像 -------- //

    // -------- 将结果写入 output 目录-------- //
    bool success = true;
    success &= cv::imwrite(OUTPUT_IMG_DIR + "\\bg_loaded.jpg", bg);
    success &= cv::imwrite(OUTPUT_IMG_DIR + "\\fg_loaded.jpg", fg);
    success &= cv::imwrite(OUTPUT_IMG_DIR + "\\mask_binary.jpg", mask);

    if (!success) {
        std::cerr << "Error: Failed to write output images!" << std::endl;
        return -1;
    }

    std::cout << "Images saved to: " << OUTPUT_IMG_DIR << std::endl;
    return 0;
}