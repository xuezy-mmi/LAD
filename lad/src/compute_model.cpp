#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "pipeline_model/model_config.hpp"

using namespace pipeline_model;

int main() {
    // Config 1: Model (LLaMA-3-8B, GQA: 32 Q heads, 8 KV groups)
    ModelConfig model(
        "LLaMA-3-8B",  // name
        32,            // num_layers
        4096,          // hidden_dim
        32,            // num_q_heads
        8,             // num_kv_heads (1=MQA, 32=MHA, 8=GQA)
        128,           // head_dim
        14336,         // intermediate_dim
        128256,        // vocab_size
        true,          // is_swiglu
        true           // include_lm_head
    );

    // Config 2: WaAbKVc (e.g., W4[INT4] A8[FP8] KV4[FP4])
    QuantConfig quant(
        DType::INT, 4, // W4 (INT4)
        DType::FP,  16, // A8 (FP8)
        DType::FP,  16, // KV4 (FP4)
        false,         // quantize_lm_head
        DType::FP, 16, // lm_head precision
        false,          // prefill_attn_uses_kv_quant
        false,         // group_gqa_as_gemm
        true,          // causal_mask_skip
        true           // include_quant_ops_in_others
    );

    // Config 3: workload
    WorkloadConfig workload(1, 2048, 512); // batch_size, input_len, output_len

    AnalysisResult result = LLMComputeAnalyzer::analyze(model, quant, workload);

    // 打印函数将原 print_report 里的 .成员 同步改为 .成员() 即可直接编译运行
    std::cout << "Total Compute: " << result.total().total_ops() << " FLOPs\n";

    print_report(model, quant, workload, result);

    return 0;
}