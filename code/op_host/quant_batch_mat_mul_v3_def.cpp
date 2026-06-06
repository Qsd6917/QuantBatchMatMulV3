// quant_batch_mat_mul_v3_def.cpp
#include "register/op_def_registry.h"

namespace ops {
class QuantBatchMatMulV3 : public OpDef {
public:
    explicit QuantBatchMatMulV3(const char* name) : OpDef(name)
    {
        this->Input("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Input("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Input("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});
        this->Input("pertokenScale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND});

        // 绑定 910B 架构
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(QuantBatchMatMulV3);
} // namespace ops