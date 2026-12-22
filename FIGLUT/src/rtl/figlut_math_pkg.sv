// Finite-input FIGLUT arithmetic. Each operation rounds once to nearest/even.
// Subnormals are preserved; any rounded zero is returned as positive zero.
// For finite operands, an overflowing result is signed IEEE infinity. Inf/NaN
// *inputs* (including feeding an overflow into another operation) are outside
// this finite-input profile. The caller is responsible for range validation.
// pack_mag rounds mag * 2^scale. All loops have fixed synthesis bounds.
package figlut_math_pkg;
function automatic [31:0] pack_mag(input logic sign_bit,input logic [63:0] mag,input integer scale);
    integer top,sh,i,exponent;
    reg [63:0] units;
    reg guard_bit,sticky;
    reg [7:0] field;
    begin
        top=0;
        for(i=0;i<64;i=i+1) if(mag[i]) top=i;
        exponent=top+scale;
        sh=(exponent < -126)?(-149-scale):(top-23);
        guard_bit=0;sticky=0;
        if(sh<=0) units=mag<<(-sh);
        else begin
            units=mag>>sh;
            for(i=0;i<64;i=i+1) begin
                if(i==sh-1) guard_bit=mag[i];
                if(i<sh-1) sticky=sticky|mag[i];
            end
            if(guard_bit && (sticky || units[0])) units=units+1'b1;
        end
        if(exponent < -126) exponent=-126;
        if(units[24]) begin units=units>>1; exponent=exponent+1; end
        field=units[23]?8'(exponent+127):8'd0;
        if(mag==0 || units==0) pack_mag=0;
        else if(exponent>127) pack_mag={sign_bit,8'hff,23'd0};
        else pack_mag={sign_bit,field,units[22:0]};
    end
endfunction
function automatic [31:0] fp_mul(input logic [31:0] a,b);
    reg [23:0] ma,mb;
    reg [47:0] prod;
    integer ea,eb;
    begin
        ma={|a[30:23],a[22:0]}; mb={|b[30:23],b[22:0]};
        ea=(|a[30:23])?int'(a[30:23])-150:-149;
        eb=(|b[30:23])?int'(b[30:23])-150:-149;
        prod=ma*mb; fp_mul=pack_mag(a[31]^b[31],{16'd0,prod},ea+eb);
    end
endfunction
function automatic [31:0] fp_add(input logic [31:0] a,b);
    reg [31:0] bigword,smallword;
    reg [63:0] x,y,magnitude,shifted;
    integer ex,ey,delta,i;
    reg sticky;
    begin
        bigword=(a[30:0]>=b[30:0])?a:b;
        smallword=(a[30:0]>=b[30:0])?b:a;
        ex=(|bigword[30:23])?int'(bigword[30:23])-150:-149;
        ey=(|smallword[30:23])?int'(smallword[30:23])-150:-149;
        x={37'd0,|bigword[30:23],bigword[22:0],3'd0};
        y={37'd0,|smallword[30:23],smallword[22:0],3'd0};
        delta=ex-ey; shifted=y>>delta; sticky=0;
        for(i=0;i<27;i=i+1) if(i<delta) sticky=sticky|y[i];
        shifted[0]=shifted[0]|sticky;
        magnitude=(bigword[31]==smallword[31])?x+shifted:x-shifted;
        fp_add=pack_mag(bigword[31],magnitude,ex-3);
    end
endfunction
function automatic signed [7:0] half_exp(input logic [15:0] h);
    half_exp=(|h[14:10])?8'(int'(h[14:10])-15):-8'sd14;
endfunction
function automatic signed [13:0] half_align(input logic [15:0] h,input logic signed [7:0] shared_exp);
    integer shift,raw,up,remn,divisor;
    begin
        raw=int'({|h[14:10],h[9:0],2'b0});
        shift=int'(shared_exp)-int'($signed(half_exp(h)));
        divisor=1<<shift;up=raw>>shift;remn=raw&(divisor-1);
        if(2*remn>divisor || (2*remn==divisor && up[0])) up=up+1;
        half_align=h[15]?-14'(up):14'(up);
    end
endfunction
function automatic [31:0] half_to_fp32(input logic [15:0] h);
    half_to_fp32=pack_mag(h[15],{53'd0,|h[14:10],h[9:0]},int'($signed(half_exp(h)))-10);
endfunction
function automatic [31:0] int_to_fp32(input logic signed [31:0] v,input logic signed [7:0] unit_exp);
    reg [31:0] absv;
    begin absv=v[31]?-v:v; int_to_fp32=pack_mag(v[31],{32'd0,absv},int'(unit_exp)); end
endfunction
endpackage
