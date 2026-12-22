// Represent the column sum in FP32, round the product, then round the add.
module figlut_scale_acc #(parameter integer MODE_I = 1,
    localparam integer SUM_W = MODE_I != 0 ? 20 : 32
)(
    input wire [SUM_W-1:0] plane_sum,
    input wire signed [7:0] unit_exp,
    input wire [31:0] coefficient, previous,
    output wire [31:0] updated
);
    import figlut_math_pkg::*;
    wire [31:0] restored;
    if (MODE_I != 0) begin : g_integer
        assign restored = int_to_fp32({{12{plane_sum[19]}},plane_sum},unit_exp);
    end else begin : g_float
        assign restored = plane_sum;
    end
    assign updated = fp_add(previous,fp_mul(restored,coefficient));
endmodule
