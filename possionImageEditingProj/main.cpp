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

    // -------- 3. 构建梯度场（目标散度） -------- //
    // 对于 RGB 三个通道分别处理。这里封装一个函数, 
    
    // -------- 4. 构建线性系统 Ax = b -------- //

    // -------- 5. 使用 AMGX 求解线性系统 -------- //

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