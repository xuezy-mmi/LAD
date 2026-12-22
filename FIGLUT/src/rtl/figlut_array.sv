module figlut_array #(parameter integer ROWS=2,COLS=16,LANES=32,SLICES=4,MODE_I=1,
    localparam integer A=(MODE_I!=0)?14:32,W=(MODE_I!=0)?16:32,P=(MODE_I!=0)?20:32)(
    input wire clk,rst_n,ce,key_we,input wire [15:0] key_row,key_col,
    input wire [4*LANES-1:0] key_data,input wire [SLICES-1:0] in_valid,
    input wire [SLICES*COLS*4*A-1:0] in_act,output wire [SLICES*ROWS-1:0] out_valid,
    output wire [SLICES*ROWS*LANES*P-1:0] out_sum,output wire [SLICES*ROWS*P-1:0] out_xsum);
    for(genvar s=0;s<SLICES;s=s+1) begin : g_slice
        wire [P*LANES-1:0] horizontal[0:ROWS-1][0:COLS];
        wire [P-1:0] offset_link[0:ROWS-1][0:COLS];
        for(genvar r=0;r<ROWS;r=r+1) begin : g_edges
            assign horizontal[r][0]='0; assign offset_link[r][0]='0;
            assign out_sum[(s*ROWS+r)*P*LANES+:P*LANES]=horizontal[r][COLS];
            assign out_xsum[(s*ROWS+r)*P+:P]=offset_link[r][COLS];
        end
        for(genvar c=0;c<COLS;c=c+1) begin : g_col
            wire [4*A-1:0] skew[0:c]; wire [c:0] sv;
            assign skew[0]=in_act[(s*COLS+c)*4*A+:4*A]; assign sv[0]=in_valid[s];
            for(genvar d=0;d<c;d=d+1) begin : g_skew
                reg [4*A-1:0] q;reg v;
                always @(posedge clk) begin
                    if(!rst_n) v<=0; else if(ce) v<=sv[d];
                    if(ce && sv[d]) q<=skew[d];
                end
                assign skew[d+1]=q;assign sv[d+1]=v;
            end
            wire [8*W-1:0] vertical[0:ROWS]; wire [ROWS:0] vv;
            figlut_lut_gen #(.MODE_I(MODE_I)) gen_i(.clk(clk),.rst_n(rst_n),.ce(ce),
                .valid_in(sv[c]),.act(skew[c]),.half_table(vertical[0]),.valid_out(vv[0]));
            for(genvar r=0;r<ROWS;r=r+1) begin : g_pe
                wire ev;
                figlut_pe #(.LANES(LANES),.MODE_I(MODE_I)) pe(.clk(clk),.rst_n(rst_n),.ce(ce),
                    .key_we(key_we && key_row==16'(r) && key_col==16'(c)),.key_data(key_data),
                    .north_valid(vv[r]),.north(vertical[r]),.south_valid(vv[r+1]),.south(vertical[r+1]),
                    .west(horizontal[r][c]),.east(horizontal[r][c+1]),.east_valid(ev),
                    .west_xsum(offset_link[r][c]),.east_xsum(offset_link[r][c+1]));
                if(c==COLS-1) assign out_valid[s*ROWS+r]=ev;
            end
        end
    end
endmodule
