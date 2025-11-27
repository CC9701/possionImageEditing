#include <stdio.h>
#include <stdlib.h>

#include <amgx_c.h>

int main(int argc, char** argv) {
    // 1. 初始化 AMGX
    AMGX_initialize();

    // 2. 配置 AMGX
    AMGX_config_handle cfg;
    const char* cfg_str = "{"
        "\"config_version\": 2,"
        "\"solver\": {"
        "\"solver\": \"AMG\","
        "\"max_iters\": 100,"
        "\"tolerance\": 1e-6"
        "}"
        "}";
    AMGX_config_create(&cfg, cfg_str);

    // 3. 创建资源句柄
    AMGX_resources_handle res;
    AMGX_resources_create_simple(&res, cfg);

    // 4. 创建矩阵、向量和求解器
    AMGX_matrix_handle matrix;
    AMGX_vector_handle rhs, sol;
    AMGX_solver_handle solver;

    AMGX_matrix_create(&matrix, res, AMGX_mode_dDDI);
    AMGX_vector_create(&rhs, res, AMGX_mode_dDDI);
    AMGX_vector_create(&sol, res, AMGX_mode_dDDI);
    AMGX_solver_create(&solver, res, AMGX_mode_dDDI, cfg);

    // 5. 设置简单 3x3 系统
    int n = 3;
    int nnz = 7;

    int row_offsets[] = { 0, 2, 5, 7 };
    int col_indices[] = { 0, 1, 0, 1, 2, 1, 2 };
    double values[] = { 4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0 };
    double rhs_values[] = { 1.0, 2.0, 3.0 };
    double sol_values[3] = { 0.0, 0.0, 0.0 };

    // 6. 上传矩阵数据
    AMGX_matrix_upload_all(matrix, n, nnz, 1, 1, row_offsets, col_indices, values, NULL);

    // 7. 上传向量
    AMGX_vector_upload(rhs, n, 1, rhs_values);
    AMGX_vector_upload(sol, n, 1, sol_values);

    // 8. 设置和求解
    AMGX_solver_setup(solver, matrix);
    AMGX_solver_solve(solver, rhs, sol);

    // 9. 获取迭代次数
    int iter = 0;
    AMGX_solver_get_iterations_number(solver, &iter);
    printf("Solved in %d iterations\n", iter);

    // 10. 下载解
    AMGX_vector_download(sol, sol_values);
    printf("Solution: [%f, %f, %f]\n", sol_values[0], sol_values[1], sol_values[2]);
    printf("Program completed successfully!\n");

    // 11. 清理
    AMGX_solver_destroy(solver);
    AMGX_matrix_destroy(matrix);
    AMGX_vector_destroy(rhs);
    AMGX_vector_destroy(sol);
    AMGX_resources_destroy(res);
    AMGX_config_destroy(cfg);
    AMGX_finalize();

    return 0;
}