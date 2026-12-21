// =============================================================================
// Phase 5 Real-LLM Trace VCS Self-Checking & SAIF Testbench for `unimx_tile_4x4`
//   1. Runs deterministic all-1.0 self-check across ALL 16 DPEs (verifies every
//      PE(r,c) outputs exact 32.0 [FP4] or 16.0 [FP6/FP8/W4A8] with 0 mismatch).
//   2. Drives 2,112 cycles (64 warm-up + 2,048 active) of real Qwen2.5-7B 4x4
//      broadcast traces (`tile_trace_<mode>.hex`) across all 16 DPE-32 cores!
//   3. Verifies zero X/Z on all 16 FP32 outputs and dumps steady-state VCD
//      (cycles 64..2111) for 28nm DC & 40nm Post-Route PrimeTime PX SAIF power!
// Plusargs:
//   +MODE=<0..13>
//   +TRACE=<path/to/tile_trace_xxx.hex>
//   +VCD_OUT=<path/to/out.vcd>
// =============================================================================
`timescale 1ns/1ps

module tb_llm_trace_tile4x4;
    import unimx_pkg::*;

    parameter int FRAC_BITS       = 30;
    parameter int HEADROOM_BITS   = 9;
    parameter bit USE_RTO         = 1'b1;
    parameter bit ENABLE_DUAL_ISO = 1'b1;
    parameter bit REG_IO          = 1'b1;

    logic             clk;
    logic             rst_n;
    logic             valid_i;
    logic [3:0]       mode_i;
    logic             ch_sel_i;
    logic             acc_clear_i;
    logic             finalize_i;
    logic [4*128-1:0] w_col_flat_i;
    logic [4*8-1:0]   sw0_col_flat_i;
    logic [4*7-1:0]   sw1_col_flat_i;
    logic [4*128-1:0] a_row_flat_i;
    logic [4*8-1:0]   sa0_row_flat_i;
    logic [4*7-1:0]   sa1_row_flat_i;

    logic             out_valid_o;
    logic             out_ch_o;
    logic [16*32-1:0] out_fp32_flat_o;

    unimx_tile_4x4
`ifndef GATE_SIM
    #(
        .FRAC_BITS       (FRAC_BITS),
        .HEADROOM_BITS   (HEADROOM_BITS),
        .USE_RTO         (USE_RTO),
        .ENABLE_DUAL_ISO (ENABLE_DUAL_ISO),
        .REG_IO          (REG_IO)
    )
`endif
    u_dut (
        .clk             (clk),
        .rst_n           (rst_n),
        .valid_i         (valid_i),
        .mode_i          (mode_i),
        .ch_sel_i        (ch_sel_i),
        .acc_clear_i     (acc_clear_i),
        .finalize_i      (finalize_i),
        .w_col_flat_i    (w_col_flat_i),
        .sw0_col_flat_i  (sw0_col_flat_i),
        .sw1_col_flat_i  (sw1_col_flat_i),
        .a_row_flat_i    (a_row_flat_i),
        .sa0_row_flat_i  (sa0_row_flat_i),
        .sa1_row_flat_i  (sa1_row_flat_i),
        .out_valid_o     (out_valid_o),
        .out_ch_o        (out_ch_o),
        .out_fp32_flat_o (out_fp32_flat_o)
    );

    int half_ps;
    initial begin
        half_ps = 500; // default 1.0 GHz (1.0 ns period)
        void'($value$plusargs("HALF_PS=%d", half_ps));
        clk = 1'b0;
        forever #(half_ps * 0.001) clk = ~clk;
    end

    int    mode_arg;
    string trace_path, vcd_path;
    int    out_cnt, x_err_cnt;

    task automatic run_tile_all_ones_selfcheck(input logic [3:0] m);
        logic [127:0] wv, av;
        logic [7:0]   sw0, sa0;
        logic [6:0]   sw1, sa1;
        logic [31:0]  exp_fp32;
        int           i, got, wait_c;

        wv = 128'd0; av = 128'd0;
        sw0 = (m == MODE_NVFP4 || m == MODE_W4A8_NV_E4M3 || m == MODE_W4A8_NV_E5M2 ||
               m == MODE_W4A6_NV_E2M3 || m == MODE_W4A6_NV_E3M2) ? 8'h38 : 8'd127;
        sa0 = (m == MODE_NVFP4) ? 8'h38 : 8'd127;
        sw1 = (m == MODE_NVFP4) ? 7'h38 : 7'd0;
        sa1 = (m == MODE_NVFP4) ? 7'h38 : 7'd0;

        if (m == MODE_MXFP4 || m == MODE_NVFP4) begin
            for (i = 0; i < 32; i++) begin wv[i*4 +: 4] = 4'h2; av[i*4 +: 4] = 4'h2; end
            exp_fp32 = 32'h4200_0000; // 32.0
        end else if (m == MODE_MXFP6_E2M3) begin
            for (i = 0; i < 16; i++) begin wv[i*6 +: 6] = 6'h08; av[i*6 +: 6] = 6'h08; end
            exp_fp32 = 32'h4180_0000; // 16.0
        end else if (m == MODE_MXFP6_E3M2) begin
            for (i = 0; i < 16; i++) begin wv[i*6 +: 6] = 6'h0C; av[i*6 +: 6] = 6'h0C; end
            exp_fp32 = 32'h4180_0000;
        end else if (m == MODE_MXFP8_E4M3) begin
            for (i = 0; i < 16; i++) begin wv[i*8 +: 8] = 8'h38; av[i*8 +: 8] = 8'h38; end
            exp_fp32 = 32'h4180_0000;
        end else if (m == MODE_MXFP8_E5M2) begin
            for (i = 0; i < 16; i++) begin wv[i*8 +: 8] = 8'h3C; av[i*8 +: 8] = 8'h3C; end
            exp_fp32 = 32'h4180_0000;
        end else if (m == MODE_W4A8_MX_E4M3 || m == MODE_W4A8_NV_E4M3) begin
            for (i = 0; i < 16; i++) begin wv[i*4 +: 4] = 4'h2; av[i*8 +: 8] = 8'h38; end
            exp_fp32 = 32'h4180_0000;
        end else if (m == MODE_W4A8_MX_E5M2 || m == MODE_W4A8_NV_E5M2) begin
            for (i = 0; i < 16; i++) begin wv[i*4 +: 4] = 4'h2; av[i*8 +: 8] = 8'h3C; end
            exp_fp32 = 32'h4180_0000;
        end else begin
            for (i = 0; i < 16; i++) begin
                wv[i*4 +: 4] = 4'h2;
                av[i*6 +: 6] = (m == MODE_W4A6_MX_E3M2 || m == MODE_W4A6_NV_E3M2) ? 6'h0C : 6'h08;
            end
            exp_fp32 = 32'h4180_0000;
        end

        @(negedge clk);
        valid_i        = 1'b1;
        mode_i         = m;
        ch_sel_i       = 1'b0;
        acc_clear_i    = 1'b1;
        finalize_i     = 1'b1;
        w_col_flat_i   = {4{wv}};
        a_row_flat_i   = {4{av}};
        sw0_col_flat_i = {4{sw0}};
        sa0_row_flat_i = {4{sa0}};
        sw1_col_flat_i = {4{sw1}};
        sa1_row_flat_i = {4{sa1}};

        @(negedge clk);
        valid_i     = 1'b0;
        acc_clear_i = 1'b0;
        finalize_i  = 1'b0;

        got = 0;
        for (wait_c = 0; wait_c < 16; wait_c++) begin
            @(posedge clk);
            if (out_valid_o) begin
                for (i = 0; i < 16; i++) begin
                    if (out_fp32_flat_o[i*32 +: 32] !== exp_fp32) begin
                        $display("TILE_SELFCHECK_FAIL: mode=%0d pe=%0d got=0x%08x exp=0x%08x",
                                 m, i, out_fp32_flat_o[i*32 +: 32], exp_fp32);
                        $finish(1);
                    end
                end
                got = 1;
            end
        end
        if (!got) begin
            $display("TILE_SELFCHECK_FAIL: mode=%0d no out_valid_o received!", m);
            $finish(1);
        end
        $display("TILE_SELFCHECK_PASS: mode=%0d all 16 DPEs matched 0x%08x", m, exp_fp32);
    endtask

    initial begin
        int fd_t, r, cyc_idx;
        int v_mode, v_ch, v_clr, v_fin;
        logic [127:0] w0, w1, w2, w3, a0, a1, a2, a3;
        logic [31:0]  sw0_p, sa0_p, sw1_p, sa1_p;

        mode_arg = 0;
        void'($value$plusargs("MODE=%d", mode_arg));
        if (!$value$plusargs("TRACE=%s", trace_path)) begin
            $display("FATAL: +TRACE=<path> is required!");
            $finish(1);
        end
        if ($value$plusargs("VCD_OUT=%s", vcd_path)) begin
            $dumpfile(vcd_path);
            $dumpvars(0, u_dut);
            $dumpoff;
        end else begin
            vcd_path = "";
        end

        rst_n          = 1'b0;
        valid_i        = 1'b0;
        mode_i         = mode_arg[3:0];
        ch_sel_i       = 1'b0;
        acc_clear_i    = 1'b0;
        finalize_i     = 1'b0;
        w_col_flat_i   = '0;
        a_row_flat_i   = '0;
        sw0_col_flat_i = '0;
        sa0_row_flat_i = '0;
        sw1_col_flat_i = '0;
        sa1_row_flat_i = '0;
        out_cnt        = 0;
        x_err_cnt      = 0;

        repeat (4) @(posedge clk);
        @(negedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // 1. All-1.0 deterministic self-check across all 16 DPEs
        run_tile_all_ones_selfcheck(mode_arg[3:0]);

        // Reset clean before real-LLM trace
        @(negedge clk); rst_n = 1'b0;
        repeat (2) @(posedge clk);
        @(negedge clk); rst_n = 1'b1;
        out_cnt = 0;
        repeat (2) @(posedge clk);

        // 2. Drive real Qwen2.5-7B 4x4 tile broadcast trace
        fd_t = $fopen(trace_path, "r");
        if (fd_t == 0) begin
            $display("FATAL: Cannot open tile trace %s", trace_path);
            $finish(1);
        end

        cyc_idx = 0;
        while (!$feof(fd_t)) begin
            r = $fscanf(fd_t, "%h %d %d %d %h %h %h %h %h %h %h %h %h %h %h %h\n",
                        v_mode, v_ch, v_clr, v_fin,
                        w0, w1, w2, w3, a0, a1, a2, a3,
                        sw0_p, sa0_p, sw1_p, sa1_p);
            if (r == 16) begin
                @(negedge clk);
                if (vcd_path != "" && cyc_idx == 64) begin
                    $dumpon;
                end
                valid_i     = 1'b1;
                mode_i      = v_mode[3:0];
                ch_sel_i    = v_ch[0];
                acc_clear_i = v_clr[0];
                finalize_i  = v_fin[0];
                w_col_flat_i   = {w3, w2, w1, w0};
                a_row_flat_i   = {a3, a2, a1, a0};
                // export_llm_traces.py joins [r0, r1, r2, r3] MSB-first -> unpack accurately!
                sw0_col_flat_i = {sw0_p[7:0],  sw0_p[15:8],  sw0_p[23:16], sw0_p[31:24]};
                sa0_row_flat_i = {sa0_p[7:0],  sa0_p[15:8],  sa0_p[23:16], sa0_p[31:24]};
                sw1_col_flat_i = {sw1_p[6:0],  sw1_p[14:8],  sw1_p[22:16], sw1_p[30:24]};
                sa1_row_flat_i = {sa1_p[6:0],  sa1_p[14:8],  sa1_p[22:16], sa1_p[30:24]};
                cyc_idx++;
            end
        end
        $fclose(fd_t);

        @(negedge clk);
        if (vcd_path != "") begin
            $dumpoff;
        end
        valid_i     = 1'b0;
        acc_clear_i = 1'b0;
        finalize_i  = 1'b0;

        repeat (12) @(posedge clk);

        if (x_err_cnt > 0 || out_cnt == 0) begin
            $display("LLM_TRACE_TILE4X4_FAIL: cycs=%0d out_cnt=%0d x_err=%0d", cyc_idx, out_cnt, x_err_cnt);
            $finish(1);
        end
        $display("LLM_TRACE_TILE4X4_PASS: trace=%s cycs=%0d out_pulses=%0d x_err=0",
                 trace_path, cyc_idx, out_cnt);
        $finish(0);
    end

    always @(posedge clk) begin
        if (rst_n && out_valid_o) begin
            out_cnt++;
            if (^out_fp32_flat_o === 1'bx) begin
                $display("ERROR: X/Z on tile output at time %0t", $time);
                x_err_cnt++;
            end
        end
    end

endmodule
