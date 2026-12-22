module figlut_rac #(parameter integer MODE_I=1,localparam integer W=(MODE_I!=0)?16:32,P=(MODE_I!=0)?20:32)(
    input wire [3:0] key,input wire [8*W-1:0] half_table,input wire [P-1:0] west,
    output wire [P-1:0] accumulated);
    wire [2:0] addr=key[2:0]^{3{!key[3]}};
    wire [W-1:0] selected=half_table[W*addr+:W];
    if(MODE_I!=0) begin
        wire signed [P-1:0] extended={{(P-W){selected[W-1]}},selected};
        assign accumulated=key[3] ? west+extended : west-extended;
    end else begin
        wire [31:0] value={selected[31]^(!key[3]),selected[30:0]};
        assign accumulated=figlut_math_pkg::fp_add(west,value);
    end
endmodule
