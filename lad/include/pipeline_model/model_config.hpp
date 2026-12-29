#ifndef MODEL_CONFIG_HPP
#define MODEL_CONFIG_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pipeline_model {

// Define DataType
enum class DType {
    FP,
    INT,
    MXFP
};

std::string format_dtype(DType dt, int bits) {
    switch (dt) {
        case DType::FP:   return "FP" + std::to_string(bits);
        case DType::INT:  return "INT" + std::to_string(bits);
        case DType::MXFP: return "MXFP" + std::to_string(bits);
    }
    return "UNKNOWN";
}

struct QuantConfig {
    // WaAbKVc config
    DType w_dtype  = DType::INT;  int w_bits  = 4;  // a: Weight
    DType a_dtype  = DType::FP;   int a_bits  = 8;  // b: Activation
    DType kv_dtype = DType::FP;   int kv_bits = 4;  // c: KV Cache

    // LM Head precision config (default(false) FP16; if true, follow WaAb)
    bool  quantize_lm_head = false;
    DType lm_head_dtype    = DType::FP;
    int   lm_head_bits     = 16;

    // hardware execution 
    bool prefill_attn_uses_kv_quant  = true;   // true: Prefill Attn 计为 Ab-KVc; false: 计为 Ab-Ab
    bool group_gqa_as_gemm           = false;  // true: Decode GQA/MQA (g_q > 1) 视作 GEMM; false: 视作 GEMV
    bool causal_mask_skip            = true;   // true: Prefill Attn compute the lower triangle (FlashAttention)
    bool include_quant_ops_in_others = true;   // true: Categorize online quantization/dequantization under "others"

    std::string w_str()  const { return format_dtype(w_dtype, w_bits); }
    std::string a_str()  const { return format_dtype(a_dtype, a_bits); }
    std::string kv_str() const { return format_dtype(kv_dtype, kv_bits); }
    std::string lm_str() const { return format_dtype(lm_head_dtype, lm_head_bits); }

    std::string summary() const {
        std::ostringstream oss;
        oss << "W" << w_bits << "(" << w_str() << ")"
            << " A" << a_bits << "(" << a_str() << ")"
            << " KV" << kv_bits << "(" << kv_str() << ")";
        return oss.str();
    }
};

struct ModelConfig {
    std::string name        = "LLaMA-3-8B";
    int64_t num_layers      = 32;
    int64_t hidden_dim      = 4096;   // D
    // GQA config
    int64_t num_q_heads     = 32;     // H_q
    int64_t num_kv_heads    = 8;      // KV group num: 1 = MQA, num_q_heads = MHA
    int64_t head_dim        = 0;      // if head_dim = 0, default set head_dim = hidden_dim / num_q_heads
    int64_t intermediate_dim = 14336; // D_ff
    int64_t vocab_size      = 128256; // V
    bool    is_swiglu       = true;   // true: Gate+Up+Down (3 matrix); false: Up+Down (2 matrix)
    bool    include_lm_head = true;

    int64_t resolved_head_dim() const {
        return (head_dim > 0) ? head_dim : (hidden_dim / num_q_heads);
    }

    std::string attn_type() const {
        if (num_kv_heads == 1) return "MQA (group=1)";
        if (num_kv_heads == num_q_heads) return "MHA (group=" + std::to_string(num_kv_heads) + ")";
        return "GQA (kv_groups=" + std::to_string(num_kv_heads) +
               ", q_per_kv=" + std::to_string(num_q_heads / num_kv_heads) + ")";
    }

    void validate() const {
        if (num_layers <= 0 || hidden_dim <= 0 || num_q_heads <= 0 || num_kv_heads <= 0) {
            throw std::invalid_argument("Model dimensions must be positive.");
        }
        if (num_q_heads % num_kv_heads != 0) {
            throw std::invalid_argument("num_q_heads must be divisible by num_kv_heads.");
        }
        if (head_dim == 0 && (hidden_dim % num_q_heads != 0)) {
            throw std::invalid_argument("hidden_dim must be divisible by num_q_heads when head_dim=0.");
        }
    }
};

struct WorkloadConfig {
    int64_t batch_size = 1;
    int64_t input_len  = 2048; // Prefill 长度 S_in
    int64_t output_len = 512;  // 总输出长度 S_out (Prefill 产第1个，Decode 跑 S_out - 1 步)

    int64_t decode_steps() const {
        return (output_len > 1) ? (output_len - 1) : 0;
    }
};

// ============================================================
// 2. Statistics Container
// ============================================================

struct PhaseStats {
    // Categorized by "precision-precision OP" 
    // e.g., "FP8-INT4 GEMM", "FP8-FP4 GEMV", "Others"
    std::map<std::string, double> by_precision_op;
    // Categorized by "OP" 
    // e.g., "QKV_Proj", "FFN_GateUpDown", "Attn_QKT", "Others"
    std::map<std::string, double> by_operator;
    // Others details
    std::map<std::string, double> others_detail;

    double total_ops = 0.0;

    void add_matmul(const std::string& prec_op_key, const std::string& op_name, double ops) {
        if (ops <= 0.0) return;
        by_precision_op[prec_op_key] += ops;
        by_operator[op_name]         += ops;
        total_ops                    += ops;
    }

    void add_other(const std::string& sub_name, double ops) {
        if (ops <= 0.0) return;
        by_precision_op["Others"] += ops;
        by_operator["Others"]     += ops;
        others_detail[sub_name]   += ops;
        total_ops                 += ops;
    }

    void merge_from(const PhaseStats& rhs) {
        for (const auto& kv : rhs.by_precision_op) by_precision_op[kv.first] += kv.second;
        for (const auto& kv : rhs.by_operator)     by_operator[kv.first]     += kv.second;
        for (const auto& kv : rhs.others_detail)   others_detail[kv.first]   += kv.second;
        total_ops += rhs.total_ops;
    }
};

struct AnalysisResult {
    PhaseStats prefill;
    PhaseStats decode;
    PhaseStats total;
};

// ============================================================
// 3. Core Analysis
// ============================================================

class LLMComputeAnalyzer {
public:
    static AnalysisResult analyze(const ModelConfig& m,
                                  const QuantConfig& q,
                                  const WorkloadConfig& w) {
        m.validate();

        AnalysisResult res;
        analyze_prefill(m, q, w, res.prefill);
        analyze_decode(m, q, w, res.decode);

        res.total.merge_from(res.prefill);
        res.total.merge_from(res.decode);
        return res;
    }

private:
    static std::string gemm_or_gemv(int64_t m_dim) {
        return (m_dim <= 1) ? "GEMV" : "GEMM";
    }

    static std::string make_key(const std::string& left_prec,
                                const std::string& right_prec,
                                const std::string& kind) {
        return left_prec + "-" + right_prec + " " + kind;
    }

    // --------------------------------------------------------
    // Prefill 阶段计算量分析
    // --------------------------------------------------------
    static void analyze_prefill(const ModelConfig& m,
                                const QuantConfig& q,
                                const WorkloadConfig& w,
                                PhaseStats& st) {
        if (w.input_len <= 0 || w.batch_size <= 0) return;

        const double L   = static_cast<double>(m.num_layers);
        const double D   = static_cast<double>(m.hidden_dim);
        const double Hq  = static_cast<double>(m.num_q_heads);
        const double Hkv = static_cast<double>(m.num_kv_heads);
        const double d   = static_cast<double>(m.resolved_head_dim());
        const double Dff = static_cast<double>(m.intermediate_dim);
        const double B   = static_cast<double>(w.batch_size);
        const double Sin = static_cast<double>(w.input_len);

        const int64_t m_linear = w.batch_size * w.input_len;
        const std::string lin_key = make_key(q.a_str(), q.w_str(), gemm_or_gemv(m_linear));

        // 1. 线性层 (Q, K, V, O, FFN) — 1 MAC = 2 OPs
        const double tokens = B * Sin;
        const double q_proj = L * 2.0 * tokens * D * (Hq * d);
        const double k_proj = L * 2.0 * tokens * D * (Hkv * d);
        const double v_proj = L * 2.0 * tokens * D * (Hkv * d);
        const double o_proj = L * 2.0 * tokens * (Hq * d) * D;
        const double ffn_mats = m.is_swiglu ? 3.0 : 2.0;
        const double ffn_proj = L * ffn_mats * 2.0 * tokens * D * Dff;

        st.add_matmul(lin_key, "Linear_QKV_Proj", q_proj + k_proj + v_proj);
        st.add_matmul(lin_key, "Linear_O_Proj",   o_proj);
        st.add_matmul(lin_key, "Linear_FFN",      ffn_proj);

        // 2. Self-Attention (QK^T 与 PV)
        const double attn_pairs = q.causal_mask_skip
                                ? (0.5 * Sin * (Sin + 1.0))
                                : (Sin * Sin);
        const int64_t g_q = m.num_q_heads / m.num_kv_heads;
        const int64_t m_attn = q.group_gqa_as_gemm ? (w.input_len * g_q) : w.input_len;
        const std::string attn_right = q.prefill_attn_uses_kv_quant ? q.kv_str() : q.a_str();
        const std::string attn_key   = make_key(q.a_str(), attn_right, gemm_or_gemv(m_attn));

        const double qkt_ops = L * 2.0 * B * Hq * attn_pairs * d;
        const double pv_ops  = L * 2.0 * B * Hq * attn_pairs * d;

        st.add_matmul(attn_key, "Attn_QKT", qkt_ops);
        st.add_matmul(attn_key, "Attn_PV",  pv_ops);

        // 3. LM Head (Prefill 仅对每个请求的最后一个 Token 计算，故 M = B)
        if (m.include_lm_head && m.vocab_size > 0) {
            const double lm_ops = 2.0 * B * D * static_cast<double>(m.vocab_size);
            const std::string lm_key = q.quantize_lm_head
                ? make_key(q.a_str(), q.w_str(), gemm_or_gemv(w.batch_size))
                : make_key(q.lm_str(), q.lm_str(), gemm_or_gemv(w.batch_size));
            st.add_matmul(lm_key, "Linear_LM_Head", lm_ops);
        }

        // 4. Others (非线性算子与在线量化)
        const double rmsnorm_ops = (2.0 * L * tokens + B) * 4.0 * D; // 每层2个 + 末尾1个(仅末Token)
        const double rope_ops    = L * 3.0 * tokens * (Hq + Hkv) * d;
        const double softmax_ops = L * 6.0 * B * Hq * attn_pairs;
        const double act_ops     = L * (m.is_swiglu ? 5.0 : 1.0) * tokens * Dff;
        const double res_ops     = L * 2.0 * tokens * D;

        st.add_other("RMSNorm",  rmsnorm_ops);
        st.add_other("RoPE",     rope_ops);
        st.add_other("Softmax",  softmax_ops);
        st.add_other("FFN_Act",  act_ops);
        st.add_other("Residual", res_ops);

        if (q.include_quant_ops_in_others) {
            // 每层在线量化: 4次激活输入(QKV输入 D, O输入 Hq*d, FFN输入 D, Down输入 Dff) + 写入KV(2*Hkv*d)
            const double elems_per_tok = (2.0 * D + Hq * d + Dff + 2.0 * Hkv * d);
            const double quant_ops = L * 3.0 * tokens * elems_per_tok;
            st.add_other("Online_Quant", quant_ops);
        }
    }

    // --------------------------------------------------------
    // Decode 阶段计算量分析 (共 N_dec = S_out - 1 步)
    // --------------------------------------------------------
    static void analyze_decode(const ModelConfig& m,
                               const QuantConfig& q,
                               const WorkloadConfig& w,
                               PhaseStats& st) {
        const int64_t n_dec = w.decode_steps();
        if (n_dec <= 0 || w.batch_size <= 0) return;

        const double L    = static_cast<double>(m.num_layers);
        const double D    = static_cast<double>(m.hidden_dim);
        const double Hq   = static_cast<double>(m.num_q_heads);
        const double Hkv  = static_cast<double>(m.num_kv_heads);
        const double d    = static_cast<double>(m.resolved_head_dim());
        const double Dff  = static_cast<double>(m.intermediate_dim);
        const double B    = static_cast<double>(w.batch_size);
        const double Sin  = static_cast<double>(w.input_len);
        const double Ndec = static_cast<double>(n_dec);

        // 1. 线性层: 每步输入长度=1，有效左矩阵行数 M = B
        const std::string lin_key = make_key(q.a_str(), q.w_str(), gemm_or_gemv(w.batch_size));
        const double total_tokens = B * Ndec;

        const double q_proj = L * 2.0 * total_tokens * D * (Hq * d);
        const double k_proj = L * 2.0 * total_tokens * D * (Hkv * d);
        const double v_proj = L * 2.0 * total_tokens * D * (Hkv * d);
        const double o_proj = L * 2.0 * total_tokens * (Hq * d) * D;
        const double ffn_mats = m.is_swiglu ? 3.0 : 2.0;
        const double ffn_proj = L * ffn_mats * 2.0 * total_tokens * D * Dff;

        st.add_matmul(lin_key, "Linear_QKV_Proj", q_proj + k_proj + v_proj);
        st.add_matmul(lin_key, "Linear_O_Proj",   o_proj);
        st.add_matmul(lin_key, "Linear_FFN",      ffn_proj);

        // 2. Self-Attention: 第 t 步 KV 长度 L_t = S_in + t (t = 1 .. N_dec)
        // sum_{t=1}^{N_dec} (S_in + t) = N_dec * S_in + N_dec * (N_dec + 1) / 2
        const double sum_kv_len = Ndec * Sin + 0.5 * Ndec * (Ndec + 1.0);
        const int64_t g_q = m.num_q_heads / m.num_kv_heads;
        const int64_t m_attn = q.group_gqa_as_gemm ? g_q : 1; // Batch 间 KV 独立，不计入 M
        const std::string attn_key = make_key(q.a_str(), q.kv_str(), gemm_or_gemv(m_attn));

        const double qkt_ops = L * 2.0 * B * Hq * sum_kv_len * d;
        const double pv_ops  = L * 2.0 * B * Hq * sum_kv_len * d;

        st.add_matmul(attn_key, "Attn_QKT", qkt_ops);
        st.add_matmul(attn_key, "Attn_PV",  pv_ops);

        // 3. LM Head
        if (m.include_lm_head && m.vocab_size > 0) {
            const double lm_ops = 2.0 * total_tokens * D * static_cast<double>(m.vocab_size);
            const std::string lm_key = q.quantize_lm_head
                ? make_key(q.a_str(), q.w_str(), gemm_or_gemv(w.batch_size))
                : make_key(q.lm_str(), q.lm_str(), gemm_or_gemv(w.batch_size));
            st.add_matmul(lm_key, "Linear_LM_Head", lm_ops);
        }

        // 4. Others (非线性算子与在线量化)
        const double rmsnorm_ops = (2.0 * L + 1.0) * total_tokens * 4.0 * D;
        const double rope_ops    = L * 3.0 * total_tokens * (Hq + Hkv) * d;
        const double softmax_ops = L * 6.0 * B * Hq * sum_kv_len;
        const double act_ops     = L * (m.is_swiglu ? 5.0 : 1.0) * total_tokens * Dff;
        const double res_ops     = L * 2.0 * total_tokens * D;

        st.add_other("RMSNorm",  rmsnorm_ops);
        st.add_other("RoPE",     rope_ops);
        st.add_other("Softmax",  softmax_ops);
        st.add_other("FFN_Act",  act_ops);
        st.add_other("Residual", res_ops);

        if (q.include_quant_ops_in_others) {
            const double elems_per_tok = (2.0 * D + Hq * d + Dff + 2.0 * Hkv * d);
            const double quant_ops = L * 3.0 * total_tokens * elems_per_tok;
            st.add_other("Online_Quant", quant_ops);
        }
    }
};

// ============================================================
// 4. 格式化输出工具
// ============================================================

std::string format_ops(double ops) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    if (ops >= 1e12)      oss << (ops / 1e12) << " TFLOPs";
    else if (ops >= 1e9)  oss << (ops / 1e9)  << " GFLOPs";
    else if (ops >= 1e6)  oss << (ops / 1e6)  << " MFLOPs";
    else                  oss << ops          << " FLOPs";
    return oss.str();
}

void print_table(const std::string& title,
                 const std::map<std::string, double>& table,
                 double denom_total) {
    // 按计算量降序排序
    std::vector<std::pair<std::string, double>> rows(table.begin(), table.end());
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });

    std::cout << "\n--- " << title << " ---\n";
    std::cout << std::left  << std::setw(26) << "Category / Operator"
              << std::right << std::setw(18) << "Compute (FLOPs)"
              << std::right << std::setw(18) << "MACs / Raw OPs"
              << std::right << std::setw(12) << "Share (%)" << "\n";
    std::cout << std::string(74, '-') << "\n";

    for (const auto& r : rows) {
        double pct = (denom_total > 0.0) ? (100.0 * r.second / denom_total) : 0.0;
        std::ostringstream raw_oss;
        raw_oss << std::scientific << std::setprecision(3) << r.second;

        std::cout << std::left  << std::setw(26) << r.first
                  << std::right << std::setw(18) << format_ops(r.second)
                  << std::right << std::setw(18) << raw_oss.str()
                  << std::right << std::setw(11) << std::fixed << std::setprecision(2) << pct << "%\n";
    }
    std::cout << std::string(74, '-') << "\n";
    std::cout << std::left  << std::setw(26) << "TOTAL"
              << std::right << std::setw(18) << format_ops(denom_total)
              << std::right << std::setw(18) << ""
              << std::right << std::setw(11) << "100.00%\n";
}

void print_report(const ModelConfig& m,
                  const QuantConfig& q,
                  const WorkloadConfig& w,
                  const AnalysisResult& res) {
    std::cout << "==========================================================================\n";
    std::cout << " LLM Compute Analytical Report\n";
    std::cout << "==========================================================================\n";
    std::cout << "Model       : " << m.name << " | Layers=" << m.num_layers
              << ", D=" << m.hidden_dim << ", H_q=" << m.num_q_heads
              << ", head_dim=" << m.resolved_head_dim()
              << ", D_ff=" << m.intermediate_dim << "\n";
    std::cout << "Attention   : " << m.attn_type()
              << " | FFN=" << (m.is_swiglu ? "SwiGLU(3)" : "Standard(2)") << "\n";
    std::cout << "Quant Config: " << q.summary()
              << " | GQA_as_GEMM=" << (q.group_gqa_as_gemm ? "ON" : "OFF")
              << " | CausalSkip=" << (q.causal_mask_skip ? "ON" : "OFF") << "\n";
    std::cout << "Workload    : Batch=" << w.batch_size
              << ", InputLen=" << w.input_len
              << ", OutputLen=" << w.output_len
              << " (Prefill=1, DecodeSteps=" << w.decode_steps() << ")\n";
    std::cout << "Phase Split : Prefill=" << format_ops(res.prefill.total_ops)
              << " (" << std::fixed << std::setprecision(2)
              << (res.total.total_ops > 0 ? 100.0 * res.prefill.total_ops / res.total.total_ops : 0.0) << "%)"
              << " | Decode=" << format_ops(res.decode.total_ops)
              << " (" << (res.total.total_ops > 0 ? 100.0 * res.decode.total_ops / res.total.total_ops : 0.0) << "%)\n";

    // 1. 端到端总览：按精度 & GEMM/GEMV/Others 分类
    print_table("TOTAL Breakdown by Precision & Op Type",
                res.total.by_precision_op, res.total.total_ops);

    // 2. 端到端总览：按具体算子分类
    print_table("TOTAL Breakdown by Operator",
                res.total.by_operator, res.total.total_ops);

    // 3. Prefill 与 Decode 分阶段明细
    print_table("PREFILL Breakdown by Precision & Op Type",
                res.prefill.by_precision_op, res.prefill.total_ops);
    print_table("DECODE Breakdown by Precision & Op Type",
                res.decode.by_precision_op, res.decode.total_ops);

    // 4. Others 内部细项参考
    print_table("OTHERS Sub-breakdown (Share of Grand Total)",
                res.total.others_detail, res.total.total_ops);
}

} // namespace pipeline_model

#endif