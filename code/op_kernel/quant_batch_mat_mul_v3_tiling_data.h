/*!
 * \file quant_batch_mat_mul_v3_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _QUANTBATCHMATMULV3_TILING_DATA_H_
#define _QUANTBATCHMATMULV3_TILING_DATA_H_

#include <cstdint>

struct QuantBatchMatMulV3TilingData {
    int64_t m = 0;
    int64_t n = 0;
    int64_t k = 0;

    int64_t totalOutNum = 0;     // m * n
    int64_t blockFactor = 0;     // chunks per core, each chunk = 32 BF16 elems
    int64_t scaleLen = 0;        // 1 or n

    // compatibility fields
    int64_t totalNum = 0;
    int64_t ubFactor = 0;
};

#endif