module tb_math_ops;
    import figlut_math_pkg::*;
    string path;
    integer fd,count=0,got_fields;
    reg [31:0] op,a,b,expected,got;
    initial begin
        if (!$value$plusargs("VECTORS=%s",path)) $fatal(1,"missing vectors");
        fd=$fopen(path,"r");
        if (!fd) $fatal(1,"cannot open math vectors");
        got_fields=$fscanf(fd,"%h %h %h %h",op,a,b,expected);
        while(got_fields==4) begin
            case(op)
                0: got=fp_add(a,b);
                1: got=fp_mul(a,b);
                2: got=half_to_fp32(a[15:0]);
                3: got={18'b0,half_align(a[15:0],$signed(b[7:0]))};
                4: got=int_to_fp32($signed(a),$signed(b[7:0]));
                5: got={24'b0,half_exp(a[15:0])};
                default: $fatal(1,"invalid opcode");
            endcase
            if (got!==expected) $fatal(1,"math op=%d a=%h b=%h got=%h expected=%h",op,a,b,got,expected);
            count=count+1;got_fields=$fscanf(fd,"%h %h %h %h",op,a,b,expected);
        end
        if (!$feof(fd) || count<10000) $fatal(1,"incomplete math vectors");
        $display("PASS MATH %0d binary comparisons",count);$finish;
    end
endmodule
