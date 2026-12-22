// Two independently writable banks. Each logical word is packed to its compute
// read width. The scalar configuration port writes one element within a word.
module figlut_tile_buffer #(
    parameter integer ROWS=2, COLS=16, LANES=32, SLICES=4, MAX_TOKENS=32,
    localparam integer K_CAP=4*COLS, CHANNELS=ROWS*LANES
)(
    input wire clk, write_en, write_bank, read_bank,
    input wire [2:0] kind,
    input wire [31:0] addr, data,
    input wire [15:0] issue_base, tokens, key_row, key_col,
    input wire [3:0] plane,
    output wire [SLICES*K_CAP*16-1:0] fp16,
    output wire [LANES*4-1:0] key_word,
    output wire [CHANNELS*32-1:0] alpha, z
);
    reg [K_CAP*16-1:0] x_mem [0:2*MAX_TOKENS-1];
    reg [LANES*4-1:0] keys [0:2*8*ROWS*COLS-1];
    reg [CHANNELS*32-1:0] coeff [0:15];
    reg [CHANNELS*32-1:0] bias [0:1];
    wire [31:0] key_plane=addr/(CHANNELS*COLS);
    wire [31:0] key_ch=(addr/COLS)%CHANNELS;
    always @(posedge clk) begin
        if (write_en) begin
            case (kind)
              0: if (addr<MAX_TOKENS*K_CAP)
                    x_mem[write_bank*MAX_TOKENS+addr/K_CAP][16*(addr%K_CAP) +: 16] <= data[15:0];
              1: if (addr<8*CHANNELS*COLS)
                    keys[((write_bank*8+key_plane)*ROWS+key_ch/LANES)*COLS+(addr%COLS)]
                        [4*(key_ch%LANES) +: 4] <= data[3:0];
              2: if (addr<8*CHANNELS)
                    coeff[write_bank*8+addr/CHANNELS][32*(addr%CHANNELS) +: 32] <= data;
              3: if (addr<CHANNELS)
                    bias[write_bank][32*addr +: 32] <= data;
              default: ;
            endcase
        end
    end
    for (genvar s=0; s<SLICES; s=s+1) begin : g_x
        assign fp16[s*K_CAP*16 +: K_CAP*16] = int'(issue_base)+s<int'(tokens) ?
            x_mem[read_bank*MAX_TOKENS+int'(issue_base)+s] : '0;
    end
    assign key_word=keys[((read_bank*8+int'(plane))*ROWS+int'(key_row))*COLS+int'(key_col)];
    assign alpha=coeff[read_bank*8+int'(plane)];
    assign z=bias[read_bank];
endmodule
