// Each descriptor consumes one physical K segment, contained in one quantization group.
module figlut_top #(
    parameter integer ROWS=2, COLS=16, LANES=32, SLICES=4, MAX_TOKENS=32, MODE_I=1
)(
    input wire clk, rst_n,
    input wire cfg_valid, cfg_bank, output wire cfg_ready,
    input wire [2:0] cfg_kind, input wire [31:0] cfg_addr, cfg_data,
    input wire cmd_valid, cmd_bank, cmd_first, cmd_last, output wire cmd_ready,
    input wire [15:0] cmd_tokens, cmd_channels, cmd_k,
    input wire [3:0] cmd_q,
    output wire out_valid, input wire out_ready,
    output reg [15:0] out_token, out_channel, output wire [31:0] out_data,
    output reg done, error
);
    localparam integer K_CAP=4*COLS, CHANNELS=ROWS*LANES;
    localparam integer ACT_W=(MODE_I!=0)?14:32, SUM_W=(MODE_I!=0)?20:32;
    localparam integer GROUPS=(MAX_TOKENS+SLICES-1)/SLICES;
    localparam integer GROUP_W=(GROUPS>1)?$clog2(GROUPS):1;
    localparam [3:0] IDLE=0, CLEAR=1, LOAD_KEYS=2, ISSUE=3, DRAIN=4,
                     OFFSET=5, STREAM=6, FINISH=7;
    reg [3:0] state, plane, q;
    reg bank, last_segment, tile_open;
    reg [15:0] tokens, channels, k_count, key_row, key_col;
    reg [15:0] issue_base, group_index;
    wire empty_shape=(cmd_tokens==0 || cmd_channels==0);
    wire valid_desc=int'(cmd_tokens)<=MAX_TOKENS && int'(cmd_channels)<=CHANNELS &&
                    int'(cmd_k)<=K_CAP && cmd_q>=1 && cmd_q<=8 &&
                    (cmd_first || (tile_open && cmd_tokens==tokens && cmd_channels==channels)) &&
                    (!empty_shape || (cmd_first && cmd_last));
    assign cmd_ready=rst_n && state==IDLE;
    assign cfg_ready=rst_n && (state==IDLE || bank!=cfg_bank);
    wire [LANES*4-1:0] key_data;
    wire [SLICES*K_CAP*16-1:0] fp16;
    wire [CHANNELS*32-1:0] alpha, z;
    figlut_tile_buffer #(.ROWS(ROWS),.COLS(COLS),.LANES(LANES),.SLICES(SLICES),
        .MAX_TOKENS(MAX_TOKENS)) buffers(
        .clk(clk),.write_en(cfg_valid && cfg_ready),.write_bank(cfg_bank),
        .read_bank(bank),.kind(cfg_kind),.addr(cfg_addr),.data(cfg_data),
        .issue_base(issue_base),.tokens(tokens),.key_row(key_row),.key_col(key_col),
        .plane(plane),.fp16(fp16),.key_word(key_data),.alpha(alpha),.z(z));

    wire [SLICES-1:0] issue_valid;
    wire [SLICES*K_CAP*ACT_W-1:0] elements;
    wire [SLICES*ROWS-1:0] retire_valid;
    wire [SLICES*ROWS*LANES*SUM_W-1:0] sums;
    wire [SLICES*ROWS*SUM_W-1:0] x_sums;
    wire array_ce=state==LOAD_KEYS || state==ISSUE || state==DRAIN;
    figlut_array #(.ROWS(ROWS),.COLS(COLS),.LANES(LANES),.SLICES(SLICES),
        .MODE_I(MODE_I)) array_i(
        .clk(clk),.rst_n(rst_n),.ce(array_ce),.key_we(state==LOAD_KEYS),
        .key_row(key_row),.key_col(key_col),.key_data((4*int'(key_col)<int'(k_count))?key_data:{(4*LANES){1'b0}}),.in_valid(issue_valid),
        .in_act(elements),.out_valid(retire_valid),.out_sum(sums),.out_xsum(x_sums));

    // Row/slice retire order is the issue order. All physical rows take part
    // in the drain barrier, including rows whose output lanes are masked.
    wire [SLICES*ROWS-1:0] last_retirement;
    wire [SLICES*CHANNELS*32-1:0] readback;
    assign out_valid=state==STREAM;
    assign out_data=readback[32*((int'(out_token)%SLICES)*CHANNELS+int'(out_channel)) +: 32];
    for (genvar s=0; s<SLICES; s=s+1) begin : g_slice
        wire signed [7:0] exp_in;
        reg signed [7:0] exp_mem [0:GROUPS-1];
        reg [SUM_W-1:0] sum_mem [0:GROUPS-1];
        assign issue_valid[s]=state==ISSUE && int'(issue_base)+s<int'(tokens);
        figlut_prealign #(.K_CAP(K_CAP),.MODE_I(MODE_I)) setup_i(
            .fp16(fp16[s*K_CAP*16 +: K_CAP*16]),.count(k_count),
            .elements(elements[s*K_CAP*ACT_W +: K_CAP*ACT_W]),.unit_exp(exp_in));
        always @(posedge clk)
            if (issue_valid[s]) exp_mem[int'(issue_base)/SLICES] <= exp_in;
        for (genvar r=0; r<ROWS; r=r+1) begin : g_row
            localparam integer SR=s*ROWS+r;
            reg [15:0] retired;
            wire accepting=retire_valid[SR] && (state==DRAIN || state==ISSUE);
            wire [15:0] active_group=(state==OFFSET)?group_index:retired;
            wire [SUM_W-1:0] offset_sum=sum_mem[GROUP_W'(group_index)];
            assign last_retirement[SR]=accepting && r==ROWS-1 &&
                int'(retired)*SLICES+s+1==int'(tokens);
            always @(posedge clk) begin
                if (!rst_n || state==LOAD_KEYS) retired <= 0;
                else if (accepting) retired <= retired+1'b1;
            end
            if (r==0) begin : g_capture_offset
                always @(posedge clk)
                    if (accepting && plane==0)
                        sum_mem[GROUP_W'(retired)] <= x_sums[SR*SUM_W +: SUM_W];
            end
            for (genvar l=0; l<LANES; l=l+1) begin : g_lane
                localparam integer CH=r*LANES+l;
                reg [31:0] psum [0:GROUPS-1];
                wire [31:0] updated;
                wire [SUM_W-1:0] current_sum=(state==OFFSET)?offset_sum:
                    sums[(SR*LANES+l)*SUM_W +: SUM_W];
                figlut_scale_acc #(.MODE_I(MODE_I)) scale_i(
                    .plane_sum(current_sum),.unit_exp(exp_mem[GROUP_W'(active_group)]),
                    .coefficient((state==OFFSET)?z[CH*32 +: 32]:alpha[CH*32 +: 32]),
                    .previous(psum[GROUP_W'(active_group)]),.updated(updated));
                always @(posedge clk) begin
                    if (state==CLEAR) psum[GROUP_W'(group_index)] <= 0;
                    else if (CH<int'(channels) && (accepting ||
                        (state==OFFSET && int'(group_index)*SLICES+s<int'(tokens))))
                        psum[GROUP_W'(active_group)] <= updated;
                end
                assign readback[(s*CHANNELS+CH)*32 +: 32]=psum[int'(out_token)/SLICES];
            end
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state<=IDLE; bank<=0; tile_open<=0; last_segment<=0;
            tokens<=0; channels<=0; k_count<=0; q<=0; plane<=0;
            issue_base<=0; group_index<=0; key_row<=0; key_col<=0;
            out_token<=0; out_channel<=0; done<=0; error<=0;
        end else begin
            done<=0; error<=0;
            case (state)
              IDLE: if (cmd_valid) begin
                  if (!valid_desc) begin done<=1; error<=1; end
                  else begin
                      bank<=cmd_bank; tokens<=cmd_tokens; channels<=cmd_channels;
                      k_count<=cmd_k; q<=cmd_q; last_segment<=cmd_last;
                      plane<=0; key_row<=0; key_col<=0; group_index<=0; issue_base<=0;
                      out_token<=0; out_channel<=0;
                      if (empty_shape) state<=FINISH;
                      else if (cmd_first) state<=CLEAR;
                      else if (cmd_k!=0) state<=LOAD_KEYS;
                      else state<=cmd_last?STREAM:FINISH;
                  end
              end
              CLEAR: if ((int'(group_index)+1)*SLICES>=int'(tokens)) begin
                  group_index<=0;
                  if (k_count!=0) state<=LOAD_KEYS;
                  else state<=last_segment?STREAM:FINISH;
              end else group_index<=group_index+1'b1;
              LOAD_KEYS: if (int'(key_col)+1==COLS) begin
                  key_col<=0;
                  if (int'(key_row)+1==ROWS) begin
                      key_row<=0; issue_base<=0; state<=ISSUE;
                  end else key_row<=key_row+1'b1;
              end else key_col<=key_col+1'b1;
              ISSUE: if (int'(issue_base)+SLICES>=int'(tokens)) state<=DRAIN;
                     else issue_base<=16'(int'(issue_base)+SLICES);
              DRAIN: if (|last_retirement) begin
                  if (plane+1'b1==q) begin group_index<=0; state<=OFFSET; end
                  else begin plane<=plane+1'b1; state<=LOAD_KEYS; end
              end
              OFFSET: if ((int'(group_index)+1)*SLICES>=int'(tokens))
                  state<=last_segment?STREAM:FINISH;
              else group_index<=group_index+1'b1;
              STREAM: if (out_ready) begin
                  if (out_channel+1'b1==channels) begin
                      out_channel<=0;
                      if (out_token+1'b1==tokens) state<=FINISH;
                      else out_token<=out_token+1'b1;
                  end else out_channel<=out_channel+1'b1;
              end
              FINISH: begin tile_open<=!last_segment; done<=1; state<=IDLE; end
              default: begin state<=IDLE; tile_open<=0; error<=1; done<=1; end
            endcase
        end
    end
endmodule
