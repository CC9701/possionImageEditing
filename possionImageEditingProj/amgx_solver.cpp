#include <stdio.h>
#include <stdlib.h>
#include <amgx_c.h>

#ifdef __cplusplus
extern "C" {
#endif

int solve_linear_system_amg(
    int n,
    int nnz,
    const int* row_offsets,
    const int* col_indices,
    const double* values,
    const double* b,
    double* x)
{
    // 1. 初始化 AMGX（注意：多次调用时应避免重复初始化）
    static int amgx_initialized = 0;
    if (!amgx_initialized) {
        AMGX_initialize();
        amgx_initialized = 1;
    }

    // 2. 创建配置
    AMGX_config_handle cfg;
    const char* cfg_str = "{"
        "\"config_version\": 2,"
        "\"solver\": {"
            "\"solver\": \"AMG\","
            "\"max_iters\": 1000,"
            "\"tolerance\": 1e-8"
        "}"
    "}";
    AMGX_RC status = AMGX_config_create(&cfg, cfg_str);
    if (status != AMGX_RC_OK) {
        fprintf(stderr, "AMGX_config_create failed\n");
        return (int)status;
    }

    // 3. 创建资源
    AMGX_resources_handle res;
    status = AMGX_resources_create_simple(&res, cfg);
    if (status != AMGX_RC_OK) {
        AMGX_config_destroy(cfg);
        fprintf(stderr, "AMGX_resources_create_simple failed\n");
        return (int)status;
    }

    // 4. 创建矩阵、向量、求解器
    AMGX_matrix_handle matrix;
    AMGX_vector_handle rhs, sol;
    AMGX_solver_handle solver;

    status = AMGX_matrix_create(&matrix, res, AMGX_mode_dDDI);
    if (status != AMGX_RC_OK) goto cleanup;

    status = AMGX_vector_create(&rhs, res, AMGX_mode_dDDI);
    if (status != AMGX_RC_OK) goto cleanup;

    status = AMGX_vector_create(&sol, res, AMGX_mode_dDDI);
    if (status != AMGX_RC_OK) goto cleanup;

    status = AMGX_solver_create(&solver, res, AMGX_mode_dDDI, cfg);
    if (status != AMGX_RC_OK) goto cleanup;

    // 5. 上传矩阵
    status = AMGX_matrix_upload_all(matrix, n, nnz, 1, 1,
                                    (int*)row_offsets,
                                    (int*)col_indices,
                                    (double*)values, NULL);
    if (status != AMGX_RC_OK) goto cleanup;

    // 6. 上传右端项和初始解（设为0）
    for (int i = 0; i < n; ++i) x[i] = 0.0; // 初始猜测为0

    status = AMGX_vector_upload(rhs, n, 1, (double*)b);
    if (status != AMGX_RC_OK) goto cleanup;

    status = AMGX_vector_upload(sol, n, 1, x);
    if (status != AMGX_RC_OK) goto cleanup;

    // 7. 求解
    status = AMGX_solver_setup(solver, matrix);
    if (status != AMGX_RC_OK) goto cleanup;

    status = AMGX_solver_solve(solver, rhs, sol);
    if (status != AMGX_RC_OK) goto cleanup;

    // 8. 下载解
    status = AMGX_vector_download(sol, x);
    if (status != AMGX_RC_OK) goto cleanup;

    // 9. 获取迭代次数（可选，用于调试）
    int iter = 0;
    AMGX_solver_get_iterations_number(solver, &iter);
    // printf("AMG solved in %d iterations.\n", iter); // 可注释掉

cleanup:
    // 清理资源（顺序很重要）
    if (solver) AMGX_solver_destroy(solver);
    if (matrix) AMGX_matrix_destroy(matrix);
    if (rhs)    AMGX_vector_destroy(rhs);
    if (sol)    AMGX_vector_destroy(sol);
    AMGX_resources_destroy(res);
    AMGX_config_destroy(cfg);

    return (int)status;
}

// 可选：提供显式 finalize 函数（如果需要在程序结束前释放全局资源）
void amgx_finalize_once(void) {
    static int finalized = 0;
    if (!finalized) {
        AMGX_finalize();
        finalized = 1;
    }
}

#ifdef __cplusplus
}
#endif