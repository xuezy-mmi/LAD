module figlut_pe #(parameter integer MODE_I=1,LANES=32,
    localparam integer W=(MODE_I!=0)?16:32,P=(MODE_I!=0)?20:32)(
    input wire clk,rst_n,ce,key_we,north_valid,
    input wire [4*LANES-1:0] key_data,input wire [8*W-1:0] north,
    input wire [LANES*P-1:0] west,input wire [P-1:0] west_xsum,
    output reg [8*W-1:0] south, output reg south_valid,east_valid,
    output wire [LANES*P-1:0] east,output reg [P-1:0] east_xsum);
    reg [4*LANES-1:0] keys;
    always @(posedge clk) begin
        if(!rst_n) begin south_valid<=0; east_valid<=0; end
        else if(ce) begin south_valid<=north_valid; east_valid<=south_valid; end
        if(ce && key_we) keys<=key_data;
        if(ce && north_valid) south<=north;
    end
    for(genvar l=0;l<LANES;l=l+1) begin : g_rac
        wire [P-1:0] result;
        figlut_rac #(.MODE_I(MODE_I)) rac(.key(keys[4*l+:4]),.half_table(south),
            .west(west[l*P+:P]),.accumulated(result));
        reg [P-1:0] q;
        always @(posedge clk) if(ce && south_valid) q<=result;
        assign east[l*P+:P]=q;
    end
    wire [P-1:0] next_xsum;
    if(MODE_I!=0) assign next_xsum=west_xsum+{{(P-W){south[8*W-1]}},south[7*W+:W]};
    else assign next_xsum=figlut_math_pkg::fp_add(west_xsum,south[7*W+:W]);
    always @(posedge clk) if(ce && south_valid) east_xsum<=next_xsum;
endmodule
