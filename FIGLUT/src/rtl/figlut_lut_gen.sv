// Figure 11. Register six reusable pair sums; PE0 captures the eight final sums.
module figlut_lut_gen #(parameter integer MODE_I=1,
    localparam integer A=(MODE_I!=0)?14:32,W=(MODE_I!=0)?16:32)(
    input wire clk,rst_n,ce,valid_in,input wire [4*A-1:0] act,
    output reg valid_out,output wire [8*W-1:0] half_table);
    import figlut_math_pkg::*;
    function automatic [W-1:0] add_word(input [W-1:0] a,b);
        if(MODE_I!=0) add_word=a+b; else add_word=W'(fp_add(32'(a),32'(b)));
    endfunction
    function automatic [W-1:0] neg_word(input [W-1:0] a);
        if(MODE_I!=0) neg_word=-a; else neg_word={~a[W-1],a[W-2:0]};
    endfunction
    wire [W-1:0] x[0:3];
    for(genvar j=0;j<4;j=j+1)
        assign x[j]={{(W-A){act[j*A+A-1]}},act[j*A+:A]};
    reg [W-1:0] u[0:1], v[0:3];
    always @(posedge clk) begin
        if(!rst_n) valid_out<=0;
        else if(ce) valid_out<=valid_in;
        if(ce && valid_in) begin
            u[0]<=add_word(x[0],neg_word(x[1])); u[1]<=add_word(x[0],x[1]);
            v[0]<=add_word(neg_word(x[2]),neg_word(x[3]));
            v[1]<=add_word(neg_word(x[2]),x[3]); v[2]<=add_word(x[2],neg_word(x[3]));
            v[3]<=add_word(x[2],x[3]);
        end
    end
    for(genvar h=0;h<8;h=h+1)
        assign half_table[h*W+:W]=add_word(u[h/4],v[h%4]);
endmodule
