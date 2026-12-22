// One token's physical K segment. Ignore padded values when choosing the exponent.
module figlut_prealign #(
    parameter integer K_CAP = 64,
    parameter integer MODE_I = 1,
    localparam integer ACT_W = MODE_I != 0 ? 14 : 32
)(
    input wire [16*K_CAP-1:0] fp16,
    input wire [15:0] count,
    output wire [ACT_W*K_CAP-1:0] elements,
    output wire signed [7:0] unit_exp
);
    import figlut_math_pkg::*;
    if (MODE_I != 0) begin : g_integer
        reg signed [7:0] shared_exp;
        integer j;
        always @* begin
            shared_exp = -8'sd14;
            for (j=0; j<K_CAP; j=j+1)
                if (j < count && fp16[16*j +: 15] != 0 &&
                    $signed(half_exp(fp16[16*j +: 16])) > shared_exp)
                    shared_exp = half_exp(fp16[16*j +: 16]);
        end
        assign unit_exp = shared_exp - 8'sd12;
        for (genvar k=0; k<K_CAP; k=k+1) begin : g_element
            assign elements[k*14 +: 14] = k < count ?
                half_align(fp16[k*16 +: 16], shared_exp) : 14'b0;
        end
    end else begin : g_float
        assign unit_exp = 0;
        for (genvar k=0; k<K_CAP; k=k+1) begin : g_element
            assign elements[k*32 +: 32] = k < count ?
                half_to_fp32(fp16[k*16 +: 16]) : 32'b0;
        end
    end
endmodule
