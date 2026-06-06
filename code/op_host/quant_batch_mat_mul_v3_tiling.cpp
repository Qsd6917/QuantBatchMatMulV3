/*!
 * \file quant_batch_mat_mul_v3_tiling.cpp
 * \brief QuantBatchMatMulV3 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/quant_batch_mat_mul_v3_tiling_data.h"
#include "../op_kernel/quant_batch_mat_mul_v3_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t BF16_CACHELINE_ELEMS = 32; // 64B / 2B

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();

    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus QuantBatchMatMulV3TilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;

    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    const gert::StorageShape* x2Shape = context->GetInputShape(1);
    const gert::StorageShape* scaleShape = context->GetInputShape(2);

    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleShape);

    const auto& x1Storage = x1Shape->GetStorageShape();
    const auto& x2Storage = x2Shape->GetStorageShape();
    const auto& scaleStorage = scaleShape->GetStorageShape();

    OP_CHECK_IF(x1Storage.GetDimNum() != 2, OP_LOGE(context, "x1 must be 2D"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(x2Storage.GetDimNum() != 2, OP_LOGE(context, "x2 must be 2D"), return ge::GRAPH_FAILED);

    const int64_t m = x1Storage.GetDim(0);
    const int64_t k1 = x1Storage.GetDim(1);
    const int64_t k2 = x2Storage.GetDim(0);
    const int64_t n = x2Storage.GetDim(1);

    OP_CHECK_IF(
        m <= 0 || n <= 0 || k1 <= 0 || k2 <= 0,
        OP_LOGE(context, "invalid shape"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(k1 != k2, OP_LOGE(context, "k mismatch"), return ge::GRAPH_FAILED);

    int64_t scaleLen = 1;
    if (scaleStorage.GetDimNum() > 0) {
        scaleLen = scaleStorage.GetDim(0);
    }

    OP_CHECK_IF(
        !(scaleLen == 1 || scaleLen == n),
        OP_LOGE(context, "scale length must be 1 or n"),
        return ge::GRAPH_FAILED);

    const int64_t totalOutNum = m * n;

    // Each chunk owns one 64B BF16 cacheline = 32 output elements.
    // This avoids multi-core SetValue cacheline overwrite.
    const int64_t totalChunks = CeilDiv(totalOutNum, BF16_CACHELINE_ELEMS);
    const int64_t blockDim = totalChunks < coreNum ? totalChunks : coreNum;
    const int64_t chunksPerCore = CeilDiv(totalChunks, blockDim);

    QuantBatchMatMulV3TilingData* tiling = context->GetTilingData<QuantBatchMatMulV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    tiling->m = m;
    tiling->n = n;
    tiling->k = k1;
    tiling->totalOutNum = totalOutNum;
    tiling->blockFactor = chunksPerCore;
    tiling->scaleLen = scaleLen;

    tiling->totalNum = totalOutNum;
    tiling->ubFactor = BF16_CACHELINE_ELEMS;

    context->SetBlockDim(blockDim);

    uint64_t tilingKey = GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForQuantBatchMatMulV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct QuantBatchMatMulV3CompileInfo {};

IMPL_OP_OPTILING(QuantBatchMatMulV3)
    .Tiling(QuantBatchMatMulV3TilingFunc)
    .TilingParse<QuantBatchMatMulV3CompileInfo>(TilingParseForQuantBatchMatMulV3);

} // namespace optiling