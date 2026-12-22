`timescale 1ns/1ps
module tb_figlut_top #(
    parameter integer ROWS=2, COLS=16, LANES=32, SLICES=4, MAX_TOKENS=32, MODE_I=1
);
    localparam integer N=ROWS*LANES;
    logic clk=0, rst_n=0;
    always #5 clk=~clk;

    logic cfg_valid, cfg_ready, cfg_bank;
    logic [2:0] cfg_kind;
    logic [31:0] cfg_addr, cfg_data;
    logic cmd_valid,cmd_ready,cmd_bank,cmd_first,cmd_last;
    logic [15:0] cmd_tokens,cmd_channels,cmd_k;
    logic [3:0] cmd_q;
    logic out_valid,out_ready,done,error;
    logic [15:0] out_token,out_channel;
    logic [31:0] out_data;
    figlut_top #(.ROWS(ROWS),.COLS(COLS),.LANES(LANES),.SLICES(SLICES),
                 .MAX_TOKENS(MAX_TOKENS),.MODE_I(MODE_I)) dut (.*);

    string filename;
    integer fd, scan, timeout_cycles, rec, i, j;
    logic [31:0] f[0:8];
    logic [31:0] gold[0:MAX_TOKENS-1][0:N-1];
    bit pending[0:MAX_TOKENS-1][0:N-1];
    integer cycles=0, configs=0, ncmd=0, nout=0, nstall=0, remain=0;
    integer errors_seen=0, rejected=0, done_seen=0, start_cycle, timeout_cmd;
    integer observed_q=0, valid_last=0, intermediate=0, resets=0, overlap_writes=0;
    integer dut_cycles=0;
    bit live, awaited_error, prev_stall, last_cfg_fire, last_cmd_fire, bank_tested, parked;
    logic [63:0] prev_payload;
    bit done_prev,error_prev, header_seen=0, bench_mode, check_affine;
    integer cfg_cycles=0, cfg_per_command=0, bench_cycles[0:8];
    real equivalent_tops;

    // Always enter and leave on falling edges. Inputs are stable at each rising
    // edge and observed before NBA updates, including back-to-back transfers.
    task automatic tick;
        begin
            @(posedge clk);
            cycles = cycles+1;
            if (cycles>timeout_cycles)
                $fatal(1,"global timeout rec=%0d cmd=%0d cycle=%0d remaining=%0d",rec,ncmd,cycles,remain);
            last_cfg_fire = cfg_valid && cfg_ready;
            last_cmd_fire = cmd_valid && cmd_ready;
            if (rst_n) begin
                if (($isunknown(out_valid) || $isunknown(done) || $isunknown(error)) || (cmd_valid && $isunknown(cmd_ready)) ||
                    (cfg_valid && $isunknown(cfg_ready))) $fatal(1,"unknown handshake cycle=%0d",cycles);
                if (prev_stall && (out_valid!==1'b1 || {out_token,out_channel,out_data}!==prev_payload))
                    $fatal(1,"output changed under backpressure cycle=%0d",cycles);
                prev_stall = out_valid && !out_ready;
                prev_payload = {out_token,out_channel,out_data};
                if (prev_stall) nstall=nstall+1;
                if (out_valid && out_ready) begin
                    if (!live || !cmd_last || awaited_error || ($isunknown(out_token) || $isunknown(out_channel) || $isunknown(out_data)))
                        $fatal(1,"unexpected output cmd=%0d cycle=%0d",ncmd,cycles);
                    if (int'(out_token)>=MAX_TOKENS || int'(out_channel)>=N)
                        $fatal(1,"out-of-range output tag (%0d,%0d)",out_token,out_channel);
                    if (!pending[out_token][out_channel] || out_data!==gold[out_token][out_channel])
                        $fatal(1,"bad/duplicate output cmd=%0d t=%0d n=%0d got=%h want=%h pending=%b cycle=%0d",
                               ncmd,out_token,out_channel,out_data,gold[out_token][out_channel],
                               pending[out_token][out_channel],cycles);
                    pending[out_token][out_channel]=0;
                    remain=remain-1;
                    nout=nout+1;
                end
                if (done) begin
                    if (!live || done_prev || remain!=0)
                        $fatal(1,"unexpected/early done cmd=%0d cycle=%0d remaining=%0d",ncmd,cycles,remain);
                    done_seen=done_seen+1;
                end
                if (error) begin
                    if (!live || !awaited_error || error_prev)
                        $fatal(1,"unexpected error cmd=%0d cycle=%0d",ncmd,cycles);
                    errors_seen=errors_seen+1;
                end
                done_prev=done;
                error_prev=error;
            end else begin
                prev_stall=0;
                done_prev=0;
                error_prev=0;
            end
            @(negedge clk);
            out_ready = bench_mode || !((cycles%11 == 3) || (cycles%11 == 4) || (cycles%11 == 5));
        end
    endtask

    task automatic reset_dut;
        begin
            if (remain!=0 || live) $fatal(1,"bad reset record");
            rst_n=0; cfg_valid=0; cmd_valid=0;
            repeat(3) tick();
            rst_n=1;
            tick();
            resets=resets+1;
        end
    endtask

    task automatic config_write;
        integer start_cfg;
        begin
            start_cfg=cycles;
            cfg_bank=f[1]; cfg_kind=f[2]; cfg_addr=f[3]; cfg_data=f[4];
            cfg_valid=1;
            do tick(); while(!last_cfg_fire);
            cfg_valid=0;
            configs=configs+1;
            cfg_cycles=cfg_cycles+cycles-start_cfg;
            cfg_per_command=cfg_per_command+cycles-start_cfg;
        end
    endtask

    task automatic run_cmd;
        integer expected_words;
        begin
            cmd_bank=f[1]; cmd_first=f[2]; cmd_last=f[3];
            cmd_tokens=f[4]; cmd_channels=f[5]; cmd_k=f[6]; cmd_q=f[7];
            awaited_error=f[8]!=0;
            expected_words=(cmd_last && !awaited_error) ? int'(cmd_tokens)*int'(cmd_channels) : 0;
            if (remain!=expected_words) $fatal(1,"vector file has %0d outputs, expected %0d",remain,expected_words);
            live=1; done_seen=0; errors_seen=0;
            cmd_valid=1;
            do tick(); while(!last_cmd_fire);
            start_cycle=cycles;
            cmd_valid=0;
            if (!bench_mode && !bank_tested && cmd_k==4*COLS && cmd_q==4 && cmd_channels==N) begin
                // Other bank can be written while busy. Hold the subsequent active-bank
                // request stable until the command completes and the write is accepted.
                cfg_valid=1; cfg_bank=!cmd_bank; cfg_kind=3; cfg_addr=0; cfg_data=0;
                tick();
                if (!last_cfg_fire) $fatal(1,"inactive bank write blocked");
                overlap_writes=overlap_writes+1;
                cfg_bank=cmd_bank;
                parked=1;
                bank_tested=1;
            end
            while(done_seen==0) begin
                tick();
                if (parked && last_cfg_fire) begin
                    if (done_seen==0) $fatal(1,"write to active bank accepted before completion");
                    cfg_valid=0;
                    parked=0;
                end
                if(cycles-start_cycle > timeout_cmd)
                    $fatal(1,"command timeout cmd=%0d q=%0d remaining=%0d",ncmd,cmd_q,remain);
            end
            if (done_seen!=1 || errors_seen != int'(awaited_error))
                $fatal(1,"completion mismatch cmd=%0d done=%0d error=%0d expected error=%b",
                       ncmd,done_seen,errors_seen,awaited_error);
            if (awaited_error) rejected=rejected+1;
            else begin
                observed_q=observed_q | (1<<cmd_q);
                if(cmd_last) valid_last=valid_last+1;
                else intermediate=intermediate+1;
            end
            $display("CMD modeI=%0d id=%0d bank=%0d first=%0d last=%0d T=%0d N=%0d K=%0d Q=%0d cycles=%0d outputs=%0d error=%0d",
                     MODE_I,ncmd,cmd_bank,cmd_first,cmd_last,cmd_tokens,cmd_channels,cmd_k,cmd_q,
                     cycles-start_cycle,expected_words,errors_seen);
            if (bench_mode) begin
                if (!(cmd_q==2 || cmd_q==4 || cmd_q==8) || awaited_error || !cmd_first || !cmd_last ||
                    cmd_tokens!=32 || cmd_channels!=64 || cmd_k!=64 || cycles<=start_cycle)
                    $fatal(1,"invalid benchmark workload or duration");
                bench_cycles[cmd_q]=cycles-start_cycle;
                equivalent_tops=(2.0*cmd_tokens*cmd_channels*cmd_k)/(10000.0*bench_cycles[cmd_q]);
                $display("BENCH T=%0d N=%0d K=%0d q=%0d cmd_cycles=%0d config_cycles=%0d outputs=%0d equivalent_TOPS_at_100MHz=%0.8f",
                    cmd_tokens,cmd_channels,cmd_k,cmd_q,bench_cycles[cmd_q],cfg_per_command,expected_words,equivalent_tops);
            end
            cfg_per_command=0;
            dut_cycles=dut_cycles+cycles-start_cycle;
            ncmd=ncmd+1;
            live=0;
            if (parked) begin
                do tick(); while(!last_cfg_fire);
                cfg_valid=0;
                parked=0;
            end
            // Check one quiet cycle after each explicitly pulsed completion.
            tick();
        end
    endtask

    initial begin : vector_done_guard
        bench_mode=$test$plusargs("BENCH");
        check_affine=$test$plusargs("CHECK_AFFINE");
        if (!$value$plusargs("VECTORS=%s", filename)) $fatal(1,"missing +VECTORS=file");
        if (!$value$plusargs("TIMEOUT=%d", timeout_cycles)) timeout_cycles=5000000;
        if (!$value$plusargs("CMD_TIMEOUT=%d", timeout_cmd)) timeout_cmd=500000;
        fd=$fopen(filename,"r");
        if(fd==0) $fatal(1,"cannot read %s",filename);
        cfg_valid=0;cfg_kind=0;cfg_addr=0;cfg_data=0;cfg_bank=0;
        cmd_valid=0;cmd_bank=0;cmd_first=0;cmd_last=0;
        cmd_k=0;cmd_q=0;cmd_tokens=0;cmd_channels=0;out_ready=0;
        for(i=0;i<MAX_TOKENS;i=i+1) for(j=0;j<N;j=j+1) pending[i][j]=0;
        rec=0;
        @(negedge clk);
        forever begin
            scan=$fscanf(fd,"%h %h %h %h %h %h %h %h %h",f[0],f[1],f[2],f[3],f[4],f[5],f[6],f[7],f[8]);
            if(scan!=9) $fatal(1,"incomplete vectors at record %0d fields=%0d",rec,scan);
            if (!header_seen && f[0]!=0) $fatal(1,"missing vector header");
            case(f[0])
                0: begin
                    if (header_seen || f[1]!=ROWS || f[2]!=COLS || f[3]!=LANES ||
                        f[4]!=SLICES || f[5]!=MAX_TOKENS || f[6]!=MODE_I || f[7]!=bench_mode)
                        $fatal(1,"vector header does not match testbench parameters");
                    header_seen=1;
                end
                1: reset_dut();
                2: config_write();
                3: begin
                    if (f[1]>=MAX_TOKENS || f[2]>=N) $fatal(1,"golden tag out of range");
                    if(pending[f[1]][f[2]]) $fatal(1,"duplicate golden entry");
                    pending[f[1]][f[2]]=1; gold[f[1]][f[2]]=f[3]; remain=remain+1;
                end
                4: run_cmd();
                5: begin
                    repeat(3) tick();
                    if(bench_mode) begin
                        if(remain || ncmd!=3 || nout!=6144 || nstall!=0 || rejected!=0 || observed_q!=32'h114)
                            $fatal(1,"benchmark coverage incomplete");
                        $display("BENCH plane_increment_2_to_4=%0.3f plane_increment_4_to_8=%0.3f config_total_cycles=%0d",
                            (bench_cycles[4]-bench_cycles[2])/2.0,
                            (bench_cycles[8]-bench_cycles[4])/4.0,cfg_cycles);
                        if(check_affine && (bench_cycles[4]<=bench_cycles[2] ||
                           (bench_cycles[8]-bench_cycles[4])!=2*(bench_cycles[4]-bench_cycles[2])))
                            $fatal(1,"cycle increment per plane differs or is nonpositive");
                    end else if(remain || !bank_tested || observed_q!=32'h1fe || !intermediate ||
                       resets<2 || !rejected || (nout>8 && !nstall)) $fatal(1,"coverage incomplete");
                    $display("PASS TOP modeI=%0d R=%0d C=%0d lanes=%0d slices=%0d tokens=%0d wall_cycles=%0d cmd_cycles=%0d commands=%0d final=%0d intermediate=%0d rejected=%0d config_writes=%0d overlap_writes=%0d outputs=%0d stall_cycles=%0d q_mask=%h resets=%0d",
                              MODE_I,ROWS,COLS,LANES,SLICES,MAX_TOKENS,cycles,dut_cycles,ncmd,valid_last,
                              intermediate,rejected,configs,overlap_writes,nout,nstall,observed_q,resets);
                    $fclose(fd); $finish;
                    disable vector_done_guard;
                end
                default: $fatal(1,"unknown opcode %h",f[0]);
            endcase
            rec=rec+1;
        end
    end
endmodule
