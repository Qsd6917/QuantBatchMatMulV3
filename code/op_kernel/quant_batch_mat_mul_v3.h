#ifndef QUANTBATCHMATMULV3_H
#define QUANTBATCHMATMULV3_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "quant_batch_mat_mul_v3_tiling_data.h"
#include "quant_batch_mat_mul_v3_tiling_key.h"

namespace NsQuantBatchMatMulV3 {

using namespace AscendC;

constexpr int32_t BF16_CACHELINE_ELEMS = 32;

// Bigger than 32 to reuse x1[row, kk] across more columns.
// 128 is safer than 256 for register/local pressure.
constexpr int32_t MAX_COLS_PER_RUN = 128;

class QuantBatchMatMulV3 {
public:
    __aicore__ inline QuantBatchMatMulV3() {}

    __aicore__ inline void Init(
        GM_ADDR x1,
        GM_ADDR x2,
        GM_ADDR scale,
        GM_ADDR pertokenScale,
        GM_ADDR out,
        const QuantBatchMatMulV3TilingData* tilingData)
    {
        x1GM_.SetGlobalBuffer((__gm__ int8_t*)x1);
        x2GM_.SetGlobalBuffer((__gm__ int8_t*)x2);
        scaleGM_.SetGlobalBuffer((__gm__ float*)scale);
        pertokenScaleGM_.SetGlobalBuffer((__gm__ float*)pertokenScale);

        // BF16 physical storage is 16-bit.
        outGM_.SetGlobalBuffer((__gm__ uint16_t*)out);

        m_ = static_cast<int32_t>(tilingData->m);
        n_ = static_cast<int32_t>(tilingData->n);
        k_ = static_cast<int32_t>(tilingData->k);
        totalOutNum_ = static_cast<int32_t>(tilingData->totalOutNum);
        chunksPerCore_ = static_cast<int32_t>(tilingData->blockFactor);
        scaleLen_ = static_cast<int32_t>(tilingData->scaleLen);
    }

    __aicore__ inline void Process()
    {
        const int32_t blockIdx = static_cast<int32_t>(GetBlockIdx());

        const int32_t startChunk = blockIdx * chunksPerCore_;
        const int32_t endChunk = startChunk + chunksPerCore_;

        int32_t idx = startChunk * BF16_CACHELINE_ELEMS;
        int32_t end = endChunk * BF16_CACHELINE_ELEMS;

        if (idx >= totalOutNum_) {
            return;
        }

        if (end > totalOutNum_) {
            end = totalOutNum_;
        }

        while (idx < end) {
            const int32_t row = idx / n_;
            const int32_t col = idx - row * n_;

            int32_t runLen = n_ - col;
            const int32_t remaining = end - idx;

            if (runLen > remaining) {
                runLen = remaining;
            }

            if (runLen > MAX_COLS_PER_RUN) {
                runLen = MAX_COLS_PER_RUN;
            }

            // Keep write range cacheline-safe:
            // idx is chunk-aligned globally, and runLen is multiple chunks
            // except at row/end tail.
            ComputeRowCols(row, col, runLen, idx);
            idx += runLen;
        }
    }

private:
    __aicore__ inline void ComputeRowCols(
        int32_t row,
        int32_t colStart,
        int32_t colLen,
        int32_t outStart)
    {
        int32_t acc[MAX_COLS_PER_RUN];

        for (int32_t c = 0; c < MAX_COLS_PER_RUN; ++c) {
            acc[c] = 0;
        }

        const int32_t x1Base = row * k_;

        // Reuse one x1 value across up to 128 adjacent columns.
        for (int32_t kk = 0; kk < k_; ++kk) {
            const int32_t a = static_cast<int32_t>(x1GM_.GetValue(x1Base + kk));
            const int32_t x2Base = kk * n_ + colStart;

            for (int32_t c = 0; c < colLen; ++c) {
                const int32_t b = static_cast<int32_t>(x2GM_.GetValue(x2Base + c));
                acc[c] += a * b;
            }
        }

        const float ps = pertokenScaleGM_.GetValue(row);

        if (scaleLen_ == 1) {
            const float factor = scaleGM_.GetValue(0) * ps;

            for (int32_t c = 0; c < colLen; ++c) {
                const float result = static_cast<float>(acc[c]) * factor;
                outGM_.SetValue(outStart + c, Float32ToBf16RNE(result));
            }
        } else {
            for (int32_t c = 0; c < colLen; ++c) {
                const int32_t col = colStart + c;
                const float factor = scaleGM_.GetValue(col) * ps;
                const float result = static_cast<float>(acc[c]) * factor;
                outGM_.SetValue(outStart + c, Float32ToBf16RNE(result));
            }
        }
    }

    __aicore__ inline uint16_t Float32ToBf16RNE(float value)
    {
        union FloatUint {
            float f;
            uint32_t u;
        };

        FloatUint data;
        data.f = value;

        const uint32_t lsb = (data.u >> 16) & 1U;
        const uint32_t bias = 0x7FFFU + lsb;
        const uint32_t rounded = data.u + bias;

        return static_cast<uint16_t>(rounded >> 16);
    }

private:
    GlobalTensor<int8_t> x1GM_;
    GlobalTensor<int8_t> x2GM_;
    GlobalTensor<float> scaleGM_;
    GlobalTensor<float> pertokenScaleGM_;
    GlobalTensor<uint16_t> outGM_;

    int32_t m_ = 0;
    int32_t n_ = 0;
    int32_t k_ = 0;
    int32_t totalOutNum_ = 0;
    int32_t chunksPerCore_ = 0;
    int32_t scaleLen_ = 1;
};

} // namespace NsQuantBatchMatMulV3

#endif