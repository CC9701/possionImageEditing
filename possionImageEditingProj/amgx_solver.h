#ifndef AMGX_SOLVER_H
#define AMGX_SOLVER_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * 使用 AMGX 的 AMG 求解器求解线性方程组 A x = b
 *
 * @param n            方程组规模（矩阵行数/列数）
 * @param nnz          矩阵非零元个数
 * @param row_offsets  CSR 行偏移数组，长度 n+1
 * @param col_indices  CSR 列索引数组，长度 nnz
 * @param values       CSR 非零值数组，长度 nnz
 * @param b            右端向量，长度 n
 * @param x            输出解向量（调用者需预先分配内存，长度 n）
 * @return             0 表示成功，非 0 表示 AMGX 错误码
 */
int solve_linear_system_amg(
    int n,
    int nnz,
    const int* row_offsets,
    const int* col_indices,
    const double* values,
    const double* b,
    double* x
);

#ifdef __cplusplus
}
#endif

#endif // AMGX_SOLVER_H