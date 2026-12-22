// Direct signed-dot scoreboard independent of the half-table and its latency.
`timescale 1ns/1ps
module tb_figlut_array;
    localparam R=2,C=4,L=8,S=2,COUNT=12;
    reg clk=0,rst_n=0,ce=0,key_we=0;
    reg [15:0] key_row=0,key_col=0;
    reg [L*4-1:0] key_data=0;
    reg [S-1:0] in_valid=0;
    reg [S*C*4*14-1:0] in_act=0;
    wire [S*R-1:0] out_valid;
    wire [S*R*L*20-1:0] out_sum;
    wire [S*R*20-1:0] out_xsum;
    figlut_array #(.ROWS(R),.COLS(C),.LANES(L),.SLICES(S),.MODE_I(1)) dut(.*);
    always #5 clk=~clk;
    function automatic integer key(input integer r,c,l);
        key=(l+8*r+3*c)%16;
    endfunction
    function automatic integer act(input integer t,s,c,j);
        act=((t+1)*137+(s+1)*2753+c*157+j*793)%16381-8190;
    endfunction
    integer read_id[0:S*R-1], issued[0:S-1], stalls=0, checks=0;
    task automatic tick;
        integer s,r,l,c,j,expected,xsum,tag,sr,pattern;
        reg [S*R-1:0] oldv;
        reg [S*R*L*20-1:0] oldsum;
        reg [S*R*20-1:0] oldx;
        begin
            @(posedge clk);
            oldv=out_valid; oldsum=out_sum; oldx=out_xsum;
            if (rst_n && ce) begin
                for(s=0;s<S;s=s+1) begin
                    for(r=0;r<R;r=r+1) begin
                        sr=s*R+r;
                        if (out_valid[sr]) begin
                            tag=read_id[sr];
                            if (tag>=issued[s]) $fatal(1,"unissued token s=%0d",s);
                            for(l=0;l<L;l=l+1) begin
                                expected=0; xsum=0;
                                for(c=0;c<C;c=c+1) begin
                                    pattern=key(r,c,l);
                                    for(j=0;j<4;j=j+1) begin
                                        xsum=xsum+act(tag,s,c,j);
                                        if ((pattern>>(3-j)) & 1) expected=expected+act(tag,s,c,j);
                                        else expected=expected-act(tag,s,c,j);
                                    end
                                end
                                if ($signed(out_sum[(sr*L+l)*20+:20]) !== expected ||
                                    $signed(out_xsum[sr*20+:20]) !== xsum)
                                    $fatal(1,"array mismatch s=%0d row=%0d lane=%0d token=%0d",s,r,l,tag);
                                checks=checks+1;
                            end
                            read_id[sr]=tag+1;
                        end
                    end
                    if(in_valid[s]) issued[s]=issued[s]+1;
                end
            end
            @(negedge clk);
            if (rst_n && !ce) begin
                stalls=stalls+1;
                if (out_valid!==oldv || out_sum!==oldsum || out_xsum!==oldx)
                    $fatal(1,"payload changed while frozen");
            end
        end
    endtask
    integer r,c,l,s,j,t;
    initial begin
        for(s=0;s<S;s=s+1) issued[s]=0;
        for(r=0;r<S*R;r=r+1) read_id[r]=0;
        repeat(2) tick();
        rst_n=1; ce=1; key_we=1;
        for(r=0;r<R;r=r+1) for(c=0;c<C;c=c+1) begin
            key_row=16'(r); key_col=16'(c);
            for(l=0;l<L;l=l+1) key_data[4*l+:4]=4'(key(r,c,l));
            tick();
        end
        key_we=0;
        for(t=0;t<55;t=t+1) begin
            ce=(t%7!=2 && t%7!=3);
            for(s=0;s<S;s=s+1) begin
                in_valid[s]=(issued[s]<COUNT && (t+s)%4!=0);
                for(c=0;c<C;c=c+1) for(j=0;j<4;j=j+1)
                    in_act[((s*C+c)*4+j)*14+:14]=14'(act(issued[s],s,c,j));
            end
            tick();
        end
        in_valid=0; ce=1; repeat(12) tick();
        if (checks!=S*R*L*COUNT || stalls==0) $fatal(1,"incomplete array coverage");
        $display("PASS ARRAY checked=%0d signed lane results; freeze_cycles=%0d",checks,stalls);
        $finish;
    end
endmodule
