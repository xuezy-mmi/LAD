#ifndef MODEL_CONFIG_HPP_
#define MODEL_CONFIG_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <memory>

namespace pipeline_model {

// Define DataType
enum class DType {
    FP,
    INT,
    MXFP
};

inline std::string format_dtype(DType dt, int bits) {
    switch (dt) {
        case DType::FP:   return "FP" + std::to_string(bits);
        case DType::INT:  return "INT" + std::to_string(bits);
        case DType::MXFP: return "MXFP" + std::to_string(bits);
    }
    return "UNKNOWN";
}


class QuantConfig {
protected:
    // WaAbKVc config
    DType w_dtype_;
    int   w_bits_; // a: Weight
    DType a_dtype_;
    int   a_bits_; // b: Activation
    DType kv_dtype_;
    int   kv_bits_; // c: KV Cache

    // LM Head precision config (default(false) FP16; if true, follow WaAb)
    bool  quantize_lm_head_;
    DType lm_head_dtype_;
    int   lm_head_bits_;

    // hardware execution 
    bool  prefill_attn_uses_kv_quant_;  // true: Prefill Attn 计为 Ab-KVc; false: 计为 Ab-Ab
    bool  group_gqa_as_gemm_;           // true: Decode GQA/MQA (g_q > 1) 视作 GEMM; false: 视作 GEMV
    bool  causal_mask_skip_;            // true: Prefill Attn compute the lower triangle (FlashAttention)
    bool  include_quant_ops_in_others_; // true: Categorize online quantization/dequantization under "others"


    public:
    explicit QuantConfig(
        DType w_dtype = DType::INT, int w_bits = 4,
        DType a_dtype = DType::FP,  int a_bits = 8,
        DType kv_dtype = DType::FP, int kv_bits = 4,
        bool  quantize_lm_head = false,
        DType lm_head_dtype = DType::FP, int lm_head_bits = 16,
        bool  prefill_attn_uses_kv_quant = true,
        bool  group_gqa_as_gemm = false,
        bool  causal_mask_skip = true,
        bool  include_quant_ops_in_others = true
    )
        : w_dtype_(w_dtype), w_bits_(w_bits),
          a_dtype_(a_dtype), a_bits_(a_bits),
          kv_dtype_(kv_dtype), kv_bits_(kv_bits),
          quantize_lm_head_(quantize_lm_head),
          lm_head_dtype_(lm_head_dtype), lm_head_bits_(lm_head_bits),
          prefill_attn_uses_kv_quant_(prefill_attn_uses_kv_quant),
          group_gqa_as_gemm_(group_gqa_as_gemm),
          causal_mask_skip_(causal_mask_skip),
          include_quant_ops_in_others_(include_quant_ops_in_others) {
        validate();
    }

    virtual ~QuantConfig() = default;

    void validate() const {
        if (w_bits_ <= 0 || a_bits_ <= 0 || kv_bits_ <= 0 || lm_head_bits_ <= 0) {
            throw std::invalid_argument("Quantization bit-widths must be positive.");
        }
    }

    DType w_dtype()  const { return w_dtype_; }
    int   w_bits()   const { return w_bits_; }
    DType a_dtype()  const { return a_dtype_; }
    int   a_bits()   const { return a_bits_; }
    DType kv_dtype() const { return kv_dtype_; }
    int   kv_bits()  const { return kv_bits_; }

    bool  quantize_lm_head()            const { return quantize_lm_head_; }
    DType lm_head_dtype()               const { return lm_head_dtype_; }
    int   lm_head_bits()                const { return lm_head_bits_; }
    bool  prefill_attn_uses_kv_quant()  const { return prefill_attn_uses_kv_quant_; }
    bool  group_gqa_as_gemm()           const { return group_gqa_as_gemm_; }
    bool  causal_mask_skip()            const { return causal_mask_skip_; }
    bool  include_quant_ops_in_others() const { return include_quant_ops_in_others_; }

    std::string w_str()  const { return format_dtype(w_dtype_, w_bits_); }
    std::string a_str()  const { return format_dtype(a_dtype_, a_bits_); }
    std::string kv_str() const { return format_dtype(kv_dtype_, kv_bits_); }
    std::string lm_str() const { return format_dtype(lm_head_dtype_, lm_head_bits_); }

    std::string summary() const {
        std::ostringstream oss;
        oss << "W" << w_bits_ << "(" << w_str() << ")"
            << " A" << a_bits_ << "(" << a_str() << ")"
            << " KV" << kv_bits_ << "(" << kv_str() << ")";
        return oss.str();
    }
};

class ModelConfig {
protected:
    std::string name_;
    int64_t     num_layers_;
    int64_t     hidden_dim_;    // D
    // GQA config
    int64_t     num_q_heads_;   // H_q
    int64_t     num_kv_heads_;  // KV group num: 1 = MQA, num_q_heads = MHA
    int64_t     head_dim_;      // if head_dim = 0, default set head_dim = hidden_dim / num_q_heads
    int64_t     intermediate_dim_;  // D_ff
    int64_t     vocab_size_;    // V
    bool        is_swiglu_;     // true: Gate+Up+Down (3 matrix); false: Up+Down (2 matrix)
    bool        include_lm_head_;

public:
    explicit ModelConfig(
        std::string name = "LLaMA-3-8B",
        int64_t num_layers = 32,
        int64_t hidden_dim = 4096,
        int64_t num_q_heads = 32,
        int64_t num_kv_heads = 8,
        int64_t head_dim = 0,
        int64_t intermediate_dim = 14336,
        int64_t vocab_size = 128256,
        bool    is_swiglu = true,
        bool    include_lm_head = true
    )
        : name_(std::move(name)),
          num_layers_(num_layers),
          hidden_dim_(hidden_dim),
          num_q_heads_(num_q_heads),
          num_kv_heads_(num_kv_heads),
          head_dim_(head_dim),
          intermediate_dim_(intermediate_dim),
          vocab_size_(vocab_size),
          is_swiglu_(is_swiglu),
          include_lm_head_(include_lm_head) {
        validate();
    }

    virtual ~ModelConfig() = default;

    void validate() const {
        if (num_layers_ <= 0 || hidden_dim_ <= 0 || num_q_heads_ <= 0 ||
            num_kv_heads_ <= 0 || intermediate_dim_ <= 0) {
            throw std::invalid_argument("Model dimensions must be positive.");
        }
        if (num_q_heads_ % num_kv_heads_ != 0) {
            throw std::invalid_argument("num_q_heads must be divisible by num_kv_heads.");
        }
        if (head_dim_ == 0 && (hidden_dim_ % num_q_heads_ != 0)) {
            throw std::invalid_argument("hidden_dim must be divisible by num_q_heads when head_dim=0.");
        }
        if (head_dim_ < 0 || vocab_size_ < 0) {
            throw std::invalid_argument("head_dim and vocab_size cannot be negative.");
        }
    }

    // Getters
    const std::string& name()             const { return name_; }
    int64_t            num_layers()       const { return num_layers_; }
    int64_t            hidden_dim()       const { return hidden_dim_; }
    int64_t            num_q_heads()      const { return num_q_heads_; }
    int64_t            num_kv_heads()     const { return num_kv_heads_; }
    int64_t            head_dim()         const { return head_dim_; }
    int64_t            intermediate_dim() const { return intermediate_dim_; }
    int64_t            vocab_size()       const { return vocab_size_; }
    bool               is_swiglu()        const { return is_swiglu_; }
    bool               include_lm_head()  const { return include_lm_head_; }

    int64_t resolved_head_dim() const {
        return (head_dim_ > 0) ? head_dim_ : (hidden_dim_ / num_q_heads_);
    }

    std::string attn_type() const {
        if (num_kv_heads_ == 1) {
            return "MQA (group=1)";
        }
        if (num_kv_heads_ == num_q_heads_) {
            return "MHA (group=" + std::to_string(num_kv_heads_) + ")";
        }
        return "GQA (kv_groups=" + std::to_string(num_kv_heads_) +
               ", q_per_kv=" + std::to_string(num_q_heads_ / num_kv_heads_) + ")";
    }
};

class WorkloadConfig {
protected:
    int64_t batch_size_;
    int64_t input_len_;
    int64_t output_len_;
    int64_t decode_steps_;

public:
    explicit WorkloadConfig(
        int64_t batch_size = 1,
        int64_t input_len = 2048,
        int64_t output_len = 512
    ):
        batch_size_(batch_size),
        input_len_(input_len),
        output_len_(output_len){
        decode_steps_ = (output_len_ > 1) ? (output_len_ - 1) : 0;
        validate();
    }
    virtual ~WorkloadConfig() = default;

    void validate() const {
        if (batch_size_ <= 0 || input_len_ < 0 || output_len_ < 0) {
            throw std::invalid_argument("Invalid workload configuration.");
        }
    }
    // Getters
    int64_t batch_size()   const { return batch_size_; }
    int64_t input_len()    const { return input_len_; }
    int64_t output_len()   const { return output_len_; }
    int64_t decode_steps() const { return decode_steps_; }
};

// ============================================================
// 2. Statistics Container
// ============================================================

class PhaseStats {
protected:
    // Categorized by "precision-precision OP" 
    // e.g., "FP8-INT4 GEMM", "FP8-FP4 GEMV", "Others"
    std::map<std::string, double> by_precision_op_;
    // Categorized by "OP" 
    // e.g., "QKV_Proj", "FFN_GateUpDown", "Attn_QKT", "Others"
    std::map<std::string, double> by_operator_;
    // Others details
    std::map<std::string, double> others_detail_;
    double total_ops_;
public:
    explicit PhaseStats(
        std::map<std::string, double> by_precision_op = {},
        std::map<std::string, double> by_operator     = {},
        std::map<std::string, double> others_detail   = {},
        double                        total_ops       = 0.0
    )
        : by_precision_op_(std::move(by_precision_op)),
        by_operator_(std::move(by_operator)),
        others_detail_(std::move(others_detail)),
        total_ops_(total_ops) {}
    virtual ~PhaseStats() = default;

    void add_matmul(const std::string& prec_op_key, const std::string& op_name, double ops) {
        if (ops <= 0.0) return;
        by_precision_op_[prec_op_key] += ops;
        by_operator_[op_name]         += ops;
        total_ops_                    += ops;
    }

    void add_other(const std::string& sub_name, double ops) {
        if (ops <= 0.0) return;
        by_precision_op_["Others"] += ops;
        by_operator_["Others"]     += ops;
        others_detail_[sub_name]   += ops;
        total_ops_                 += ops;
    }

    void merge_from(const PhaseStats& rhs) {
        for (const auto& kv : rhs.by_precision_op_) by_precision_op_[kv.first] += kv.second;
        for (const auto& kv : rhs.by_operator_)     by_operator_[kv.first]     += kv.second;
        for (const auto& kv : rhs.others_detail_)   others_detail_[kv.first]   += kv.second;
        total_ops_ += rhs.total_ops_;
    }

    // Getters
    const std::map<std::string, double>& by_precision_op() const { return by_precision_op_; }
    const std::map<std::string, double>& by_operator()     const { return by_operator_; }
    const std::map<std::string, double>& others_detail()   const { return others_detail_; }
    double                               total_ops()       const { return total_ops_; }
};

class AnalysisResult {
    protected:
        PhaseStats prefill_;
        PhaseStats decode_;
        PhaseStats total_;
    
    public:
        explicit AnalysisResult(
            PhaseStats prefill = PhaseStats(),
            PhaseStats decode  = PhaseStats()
        )
            : prefill_(std::move(prefill)),
              decode_(std::move(decode)) {
            total_.merge_from(prefill_);
            total_.merge_from(decode_);
        }
    
        virtual ~AnalysisResult() = default;
    
        // Getters
        const PhaseStats& prefill() const { return prefill_; }
        const PhaseStats& decode()  const { return decode_; }
        const PhaseStats& total()   const { return total_; }
};

// ============================================================
// 3. Core Analysis
// ============================================================

class LLMComputeAnalyzer {
public:
    static AnalysisResult analyze(const ModelConfig& m,
                                  const QuantConfig& q,
                                  const WorkloadConfig& w) {

        PhaseStats prefill;
        PhaseStats decode;
        analyze_prefill(m, q, w, prefill);
        analyze_decode(m, q, w, decode);
        return AnalysisResult(std::move(prefill), std::move(decode));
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
    // Prefill stage
    // --------------------------------------------------------
    static void analyze_prefill(const ModelConfig& m,
                                const QuantConfig& q,
                                const WorkloadConfig& w,
                                PhaseStats& st) {
        if (w.input_len() <= 0 || w.batch_size() <= 0) return;

        const double L   = static_cast<double>(m.num_layers());
        const double D   = static_cast<double>(m.hidden_dim());
        const double Hq  = static_cast<double>(m.num_q_heads());
        const double Hkv = static_cast<double>(m.num_kv_heads());
        const double d   = static_cast<double>(m.resolved_head_dim());
        const double Dff = static_cast<double>(m.intermediate_dim());
        const double B   = static_cast<double>(w.batch_size());
        const double Sin = static_cast<double>(w.input_len());

        const int64_t m_linear = w.batch_size() * w.input_len();
        const std::string lin_key = make_key(q.a_str(), q.w_str(), gemm_or_gemv(m_linear));

        // 1. linear (Q, K, V, O, FFN) — 1 MAC = 2 OPs
        const double tokens_in = B * Sin;
        const double q_proj = L * 2.0 * tokens_in * D * (Hq * d);
        const double k_proj = L * 2.0 * tokens_in * D * (Hkv * d);
        const double v_proj = L * 2.0 * tokens_in * D * (Hkv * d);
        const double o_proj = L * 2.0 * tokens_in * (Hq * d) * D;
        const double ffn_mats = m.is_swiglu() ? 3.0 : 2.0;
        const double ffn_proj = L * ffn_mats * 2.0 * tokens_in * D * Dff;

        st.add_matmul(lin_key, "Linear_QKV_Proj", q_proj + k_proj + v_proj);
        st.add_matmul(lin_key, "Linear_O_Proj",   o_proj);
        st.add_matmul(lin_key, "Linear_FFN",      ffn_proj);

        // 2. Self-Attention (QK^T and PV)
        const double attn_pairs = q.causal_mask_skip()
                                ? (0.5 * Sin * (Sin + 1.0))
                                : (Sin * Sin);
        const int64_t g_q = m.num_q_heads() / m.num_kv_heads();
        const int64_t m_attn = q.group_gqa_as_gemm() ? (w.input_len() * g_q) : w.input_len();
        const std::string attn_right = q.prefill_attn_uses_kv_quant() ? q.kv_str() : q.a_str();
        const std::string attn_key   = make_key(q.a_str(), attn_right, gemm_or_gemv(m_attn));

        const double qkt_ops = L * 2.0 * B * Hq * attn_pairs * d;
        const double pv_ops  = L * 2.0 * B * Hq * attn_pairs * d;

        st.add_matmul(attn_key, "Attn_QKT", qkt_ops);
        st.add_matmul(attn_key, "Attn_PV",  pv_ops);

        // 3. LM Head (Prefill compute last Token, so M = B)
        if (m.include_lm_head() && m.vocab_size() > 0) {
            const double lm_ops = 2.0 * B * D * static_cast<double>(m.vocab_size());
            const std::string lm_key = q.quantize_lm_head()
                ? make_key(q.a_str(), q.w_str(), gemm_or_gemv(w.batch_size()))
                : make_key(q.lm_str(), q.lm_str(), gemm_or_gemv(w.batch_size()));
            st.add_matmul(lm_key, "Linear_LM_Head", lm_ops);
        }

        // 4. Others ono-linear and quant and dequant
        const double rmsnorm_ops = (2.0 * L * tokens_in + B) * 4.0 * D; // 2 in each layer + 1 in the last
        const double rope_ops    = L * 3.0 * tokens_in * (Hq + Hkv) * d;
        const double softmax_ops = L * 6.0 * B * Hq * attn_pairs;
        const double act_ops     = L * (m.is_swiglu() ? 5.0 : 1.0) * tokens_in * Dff;
        const double res_ops     = L * 2.0 * tokens_in * D;

        st.add_other("RMSNorm",  rmsnorm_ops);
        st.add_other("RoPE",     rope_ops);
        st.add_other("Softmax",  softmax_ops);
        st.add_other("FFN_Act",  act_ops);
        st.add_other("Residual", res_ops);

        if (q.include_quant_ops_in_others()) {
            // online quant in each layer. QKV_input: S * D; O_input: Hq * S * d; FFN: S * D; Down_input: Dff;
            const double elems_per_tok = (2.0 * D + Hq * d + Dff);
            // online KV quant. KV input 2 * Hkv * d
            const bool kv_quant = q.prefill_attn_uses_kv_quant();
            const double kv_quant_per_tok = kv_quant ? 2.0 * Hkv * d : 0;
            const double quant_ops = L * 3.0 * tokens_in * (elems_per_tok + kv_quant_per_tok);
            st.add_other("Online_Quant", quant_ops);
        }
    }

    // --------------------------------------------------------
    // Decode stage (N_dec = S_out - 1)
    // --------------------------------------------------------
    static void analyze_decode(const ModelConfig& m,
                               const QuantConfig& q,
                               const WorkloadConfig& w,
                               PhaseStats& st) {
        const int64_t n_dec = w.decode_steps();
        if (n_dec <= 0 || w.batch_size() <= 0) return;

        const double L    = static_cast<double>(m.num_layers());
        const double D    = static_cast<double>(m.hidden_dim());
        const double Hq   = static_cast<double>(m.num_q_heads());
        const double Hkv  = static_cast<double>(m.num_kv_heads());
        const double d    = static_cast<double>(m.resolved_head_dim());
        const double Dff  = static_cast<double>(m.intermediate_dim());
        const double B    = static_cast<double>(w.batch_size());
        const double Sin  = static_cast<double>(w.input_len());
        const double Ndec = static_cast<double>(n_dec);

        // 1. linear: s_in = 1, left-matrix M = s_in * B = B
        const std::string lin_key = make_key(q.a_str(), q.w_str(), gemm_or_gemv(w.batch_size()));
        const double total_tokens = B * Ndec;

        const double q_proj = L * 2.0 * total_tokens * D * (Hq * d);
        const double k_proj = L * 2.0 * total_tokens * D * (Hkv * d);
        const double v_proj = L * 2.0 * total_tokens * D * (Hkv * d);
        const double o_proj = L * 2.0 * total_tokens * (Hq * d) * D;
        const double ffn_mats = m.is_swiglu() ? 3.0 : 2.0;
        const double ffn_proj = L * ffn_mats * 2.0 * total_tokens * D * Dff;

        st.add_matmul(lin_key, "Linear_QKV_Proj", q_proj + k_proj + v_proj);
        st.add_matmul(lin_key, "Linear_O_Proj",   o_proj);
        st.add_matmul(lin_key, "Linear_FFN",      ffn_proj);

        // 2. Self-Attention: 第 t 步 KV 长度 L_t = S_in + t (t = 1 .. N_dec)
        // sum_{t=1}^{N_dec} (S_in + t) = N_dec * S_in + N_dec * (N_dec + 1) / 2
        const double sum_kv_len = Ndec * Sin + 0.5 * Ndec * (Ndec + 1.0);
        const int64_t g_q = m.num_q_heads() / m.num_kv_heads();
        const int64_t m_attn = q.group_gqa_as_gemm() ? g_q : 1; // KV is independent in Batch, not include in M
        const std::string attn_key = make_key(q.a_str(), q.kv_str(), gemm_or_gemv(m_attn));

        const double qkt_ops = L * 2.0 * B * Hq * sum_kv_len * d;
        const double pv_ops  = L * 2.0 * B * Hq * sum_kv_len * d;

        st.add_matmul(attn_key, "Attn_QKT", qkt_ops);
        st.add_matmul(attn_key, "Attn_PV",  pv_ops);

        // 3. LM Head
        if (m.include_lm_head() && m.vocab_size() > 0) {
            const double lm_ops = 2.0 * total_tokens * D * static_cast<double>(m.vocab_size());
            const std::string lm_key = q.quantize_lm_head()
                ? make_key(q.a_str(), q.w_str(), gemm_or_gemv(w.batch_size()))
                : make_key(q.lm_str(), q.lm_str(), gemm_or_gemv(w.batch_size()));
            st.add_matmul(lm_key, "Linear_LM_Head", lm_ops);
        }

        // 4. Others (非线性算子与在线量化)
        const double rmsnorm_ops = (2.0 * L + 1.0) * total_tokens * 4.0 * D;
        const double rope_ops    = L * 3.0 * total_tokens * (Hq + Hkv) * d;
        const double softmax_ops = L * 6.0 * B * Hq * sum_kv_len;
        const double act_ops     = L * (m.is_swiglu() ? 5.0 : 1.0) * total_tokens * Dff;
        const double res_ops     = L * 2.0 * total_tokens * D;

        st.add_other("RMSNorm",  rmsnorm_ops);
        st.add_other("RoPE",     rope_ops);
        st.add_other("Softmax",  softmax_ops);
        st.add_other("FFN_Act",  act_ops);
        st.add_other("Residual", res_ops);

        if (q.include_quant_ops_in_others()) {
            const double elems_per_tok = (2.0 * D + Hq * d + Dff);
            const bool kv_quant = q.prefill_attn_uses_kv_quant();
            const double kv_quant_per_tok = kv_quant ? 2.0 * Hkv * d : 0;
            const double quant_ops = L * 3.0 * total_tokens * (elems_per_tok + kv_quant_per_tok);
            st.add_other("Online_Quant", quant_ops);
        }
    }
};

// ============================================================
// 4. Print Tool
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
    std::cout << "Model       : " << m.name() << " | Layers=" << m.num_layers()
              << ", D=" << m.hidden_dim() << ", H_q=" << m.num_q_heads()
              << ", head_dim=" << m.resolved_head_dim()
              << ", D_ff=" << m.intermediate_dim() << "\n";
    std::cout << "Attention   : " << m.attn_type()
              << " | FFN=" << (m.is_swiglu() ? "SwiGLU(3)" : "Standard(2)") << "\n";
    std::cout << "Quant Config: " << q.summary()
              << " | GQA_as_GEMM=" << (q.group_gqa_as_gemm() ? "ON" : "OFF")
              << " | CausalSkip=" << (q.causal_mask_skip() ? "ON" : "OFF") << "\n";
    std::cout << "Workload    : Batch=" << w.batch_size()
              << ", InputLen=" << w.input_len()
              << ", OutputLen=" << w.output_len()
              << " (Prefill=1, DecodeSteps=" << w.decode_steps() << ")\n";
    std::cout << "Phase Split : Prefill=" << format_ops(res.prefill().total_ops())
              << " (" << std::fixed << std::setprecision(2)
              << (res.total().total_ops() > 0 ? 100.0 * res.prefill().total_ops() / res.total().total_ops() : 0.0) << "%)"
              << " | Decode=" << format_ops(res.decode().total_ops())
              << " (" << (res.total().total_ops() > 0 ? 100.0 * res.decode().total_ops() / res.total().total_ops() : 0.0) << "%)\n";

    // 1. 端到端总览：按精度 & GEMM/GEMV/Others 分类
    print_table("TOTAL Breakdown by Precision & Op Type",
                res.total().by_precision_op(), res.total().total_ops());

    // 2. 端到端总览：按具体算子分类
    print_table("TOTAL Breakdown by Operator",
                res.total().by_operator(), res.total().total_ops());

    // 3. Prefill 与 Decode 分阶段明细
    print_table("PREFILL Breakdown by Precision & Op Type",
                res.prefill().by_precision_op(), res.prefill().total_ops());
    print_table("DECODE Breakdown by Precision & Op Type",
                res.decode().by_precision_op(), res.decode().total_ops());

    // 4. Others 内部细项参考
    print_table("OTHERS Sub-breakdown (Share of Grand Total)",
                res.total().others_detail(), res.total().total_ops());
}

} // namespace pipeline_model

#endif