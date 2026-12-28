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
    ModelConfig model;
    model.name             = "LLaMA-3-8B";
    model.num_layers       = 32;
    model.hidden_dim       = 4096;
    model.num_q_heads      = 32;
    model.num_kv_heads     = 8;      // 1 -> MQA, 32 -> MHA, 8 -> GQA
    model.head_dim         = 128;    // 
    model.intermediate_dim = 14336;
    model.vocab_size       = 128256;
    model.is_swiglu        = true;
    model.include_lm_head  = true;

    // Config 2: WaAbKVc (e.g., W4[INT4] A8[FP8] KV4[FP4])
    QuantConfig quant;
    quant.w_dtype  = DType::INT;  quant.w_bits  = 4;
    quant.a_dtype  = DType::FP;   quant.a_bits  = 8;
    quant.kv_dtype = DType::FP;   quant.kv_bits = 4;

    quant.quantize_lm_head            = false; // LM Head defalut FP16
    quant.prefill_attn_uses_kv_quant  = true;  // Prefill Attn use FP8-FP4 GEMM
    quant.group_gqa_as_gemm           = false; // false -> Decode Attn use FP8-FP4 GEMV; true -> use GEMM
    quant.causal_mask_skip            = true;
    quant.include_quant_ops_in_others = true;

    // Config 3: 推理负载
    WorkloadConfig workload;
    workload.batch_size = 1;
    workload.input_len  = 2048;
    workload.output_len = 512; // Prefill 出第1个词，Decode 跑 511 步

    auto result = LLMComputeAnalyzer::analyze(model, quant, workload);
    print_report(model, quant, workload, result);

    return 0;
}