// =============================================================================
// Phase 3 Realistic Gaussian-Workload SAIF Testbench for UniMX-TC (`dpe32_unimx`)
// Generates per-mode steady-state VCD (2,048 active cycles after warm-up)
// with realistic LLM K=1024 interleaved C0/C1 accumulation & finalize duty cycle.
// Plusargs:
//   +MODE=<0..13>        (unimx_pkg mode ID, default 0 = MODE_MXFP4)
//   +VCD_OUT=<filepath>  (output VCD path)
// =============================================================================
`timescale 1ns/1ps

module tb_saif_unimx;
    import unimx_pkg::*;

    logic         clk;
    logic         rst_n;
    logic         valid_i;
    logic [3:0]   mode_i;
    logic         ch_sel_i;
    logic         acc_clear_i;
    logic         finalize_i;
    logic [127:0] w_vec_i;
    logic [127:0] a_vec_i;
    logic [7:0]   sw0_i, sa0_i, sw1_i, sa1_i;
    logic         out_valid_o;
    logic         out_ch_o;
    logic [31:0]  out_fp32_o;

    dpe32_unimx #(
        .FRAC_BITS     (30),
        .HEADROOM_BITS (9)
    ) u_dut (
        .clk         (clk),
        .rst_n       (rst_n),
        .valid_i     (valid_i),
        .mode_i      (mode_i),
        .ch_sel_i    (ch_sel_i),
        .acc_clear_i (acc_clear_i),
        .finalize_i  (finalize_i),
        .w_vec_i     (w_vec_i),
        .a_vec_i     (a_vec_i),
        .sw0_i       (sw0_i),
        .sa0_i       (sa0_i),
        .sw1_i       (sw1_i),
        .sa1_i       (sa1_i),
        .out_valid_o (out_valid_o),
        .out_ch_o    (out_ch_o),
        .out_fp32_o  (out_fp32_o)
    );

    int half_ps;
    initial begin
        half_ps = 500; // default 1.0 GHz (1.0 ns period)
        void'($value$plusargs("HALF_PS=%d", half_ps));
        clk = 1'b0;
        forever #(half_ps * 0.001) clk = ~clk;
    end

    logic [63:0] rng;
    function automatic logic [63:0] next_rng(input logic [63:0] s);
        logic [63:0] x;
        x = s;
        x = x ^ (x << 13);
        x = x ^ (x >> 7);
        x = x ^ (x << 17);
        return x;
    endfunction

    function automatic logic [3:0] gen_e2m1(input logic [15:0] r);
        int sm, d;
        logic [2:0] mag;
        sm = r[2:0] + r[5:3] + r[8:6] + r[11:9];
        d  = (sm >= 14) ? (sm - 14) : (14 - sm);
        if      (d <= 1)  mag = 3'd0;
        else if (d == 2)  mag = 3'd1;
        else if (d == 3)  mag = 3'd2;
        else if (d == 4)  mag = 3'd3;
        else if (d <= 6)  mag = 3'd4;
        else if (d <= 8)  mag = 3'd5;
        else if (d <= 10) mag = 3'd6;
        else              mag = 3'd7;
        return {r[15], mag};
    endfunction

    function automatic logic [5:0] gen_e2m3(input logic [15:0] r);
        int sm;
        logic [1:0] e;
        if (r[14:11] == 4'd0) return 6'd0; // ~6% zero
        sm = r[1:0] + r[3:2];
        e  = (sm <= 1) ? 2'd0 : (sm <= 3) ? 2'd1 : (sm <= 5) ? 2'd2 : 2'd3;
        return {r[15], e, r[6:4]};
    endfunction

    function automatic logic [5:0] gen_e3m2(input logic [15:0] r);
        int sm;
        logic [2:0] e;
        if (r[14:11] == 4'd0) return 6'd0;
        sm = r[1:0] + r[3:2];
        e  = 3'(1 + sm); // 1..6 (avoiding extreme under/over)
        return {r[15], e, r[5:4]};
    endfunction

    function automatic logic [7:0] gen_e4m3(input logic [15:0] r);
        int sm;
        logic [3:0] e;
        if (r[14:11] == 4'd0) return 8'd0;
        sm = r[1:0] + r[3:2] + r[5:4]; // 0..9
        e  = 4'(4 + sm);               // 4..13 (never 15 NaN)
        return {r[15], e, r[8:6]};
    endfunction

    function automatic logic [7:0] gen_e5m2(input logic [15:0] r);
        int sm;
        logic [4:0] e;
        if (r[14:11] == 4'd0) return 8'd0;
        sm = r[1:0] + r[3:2] + r[5:4]; // 0..9
        e  = 5'(10 + sm);              // 10..19 (never 31 Inf/NaN)
        return {r[15], e, r[7:6]};
    endfunction

    function automatic logic [7:0] gen_ue8m0(input logic [7:0] r);
        return 8'd124 + {5'd0, r[2:0]};
    endfunction

    function automatic logic [7:0] gen_ue4m3(input logic [7:0] r);
        return {1'b0, (4'd5 + {2'd0, r[1:0]}), r[4:2]};
    endfunction

    int mode_arg;
    string vcd_path;
    int k_steps_per_ch;
    int out_cnt;
    int x_err_cnt;

    task automatic run_all_ones_selfcheck(input logic [3:0] m);
        logic [127:0] wv, av;
        logic [31:0] exp_fp32;
        int i, got;
        wv = 128'd0;
        av = 128'd0;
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
        valid_i     <= 1'b1;
        mode_i      <= m;
        ch_sel_i    <= 1'b0;
        acc_clear_i <= 1'b1;
        finalize_i  <= 1'b1;
        w_vec_i     <= wv;
        a_vec_i     <= av;
        if (m == MODE_NVFP4) begin
            sw0_i <= 8'h38; sa0_i <= 8'h38; sw1_i <= 8'h38; sa1_i <= 8'h38;
        end else if (m == MODE_W4A8_NV_E4M3 || m == MODE_W4A8_NV_E5M2 ||
                     m == MODE_W4A6_NV_E2M3 || m == MODE_W4A6_NV_E3M2) begin
            sw0_i <= 8'h38; sa0_i <= 8'd127; sw1_i <= 8'd0; sa1_i <= 8'd0;
        end else begin
            sw0_i <= 8'd127; sa0_i <= 8'd127; sw1_i <= 8'd0; sa1_i <= 8'd0;
        end
        @(negedge clk);
        valid_i <= 1'b0; acc_clear_i <= 1'b0; finalize_i <= 1'b0;

        got = 0;
        for (i = 0; i < 10; i++) begin
            @(posedge clk);
            #0.05;
            if (out_valid_o) begin
                if (out_fp32_o !== exp_fp32) begin
                    $fatal(1, "UNIMX_SELFCHECK_FAIL mode=%0d: got=0x%08x exp=0x%08x", m, out_fp32_o, exp_fp32);
                end
                got = 1;
            end
        end
        if (!got) $fatal(1, "UNIMX_SELFCHECK_FAIL mode=%0d: no out_valid_o!", m);
        $display("UNIMX_SELFCHECK_PASS: mode=%0d fp32=0x%08x", m, exp_fp32);
    endtask

    task automatic drive_one_cycle(input int cyc, input logic [3:0] m);
        logic [127:0] wv, av;
        int blk_idx;
        int i;
        wv = 128'd0;
        av = 128'd0;

        if (m == MODE_MXFP4 || m == MODE_NVFP4) begin
            for (i = 0; i < 32; i++) begin
                rng = next_rng(rng);
                wv[i*4 +: 4] = gen_e2m1(rng[15:0]);
                av[i*4 +: 4] = gen_e2m1(rng[31:16]);
            end
        end else if (m == MODE_MXFP6_E2M3) begin
            for (i = 0; i < 16; i++) begin
                rng = next_rng(rng);
                wv[i*6 +: 6] = gen_e2m3(rng[15:0]);
                av[i*6 +: 6] = gen_e2m3(rng[31:16]);
            end
        end else if (m == MODE_MXFP6_E3M2) begin
            for (i = 0; i < 16; i++) begin
                rng = next_rng(rng);
                wv[i*6 +: 6] = gen_e3m2(rng[15:0]);
                av[i*6 +: 6] = gen_e3m2(rng[31:16]);
            end
        end else if (m == MODE_MXFP8_E4M3) begin
            for (i = 0; i < 16; i++) begin
                rng = next_rng(rng);
                wv[i*8 +: 8] = gen_e4m3(rng[15:0]);
                av[i*8 +: 8] = gen_e4m3(rng[31:16]);
            end
        end else if (m == MODE_MXFP8_E5M2) begin
            for (i = 0; i < 16; i++) begin
                rng = next_rng(rng);
                wv[i*8 +: 8] = gen_e5m2(rng[15:0]);
                av[i*8 +: 8] = gen_e5m2(rng[31:16]);
            end
        end else if (m == MODE_W4A8_MX_E4M3 || m == MODE_W4A8_NV_E4M3) begin
            for (i = 0; i < 16; i++) begin
                rng = next_rng(rng);
                wv[i*4 +: 4] = gen_e2m1(rng[15:0]);
                av[i*8 +: 8] = gen_e4m3(rng[31:16]);
            end
        end else if (m == MODE_W4A8_MX_E5M2 || m == MODE_W4A8_NV_E5M2) begin
            for (i = 0; i < 16; i++) begin
                rng = next_rng(rng);
                wv[i*4 +: 4] = gen_e2m1(rng[15:0]);
                av[i*8 +: 8] = gen_e5m2(rng[31:16]);
            end
        end else begin
            // W4A6 modes
            for (i = 0; i < 16; i++) begin
                rng = next_rng(rng);
                wv[i*4 +: 4] = gen_e2m1(rng[15:0]);
                av[i*6 +: 6] = (m == MODE_W4A6_MX_E3M2 || m == MODE_W4A6_NV_E3M2)
                               ? gen_e3m2(rng[31:16]) : gen_e2m3(rng[31:16]);
            end
        end

        rng = next_rng(rng);
        blk_idx = (cyc >> 1) % k_steps_per_ch;

        valid_i     <= 1'b1;
        mode_i      <= m;
        ch_sel_i    <= cyc[0];
        acc_clear_i <= (blk_idx == 0);
        finalize_i  <= (blk_idx == (k_steps_per_ch - 1));
        w_vec_i     <= wv;
        a_vec_i     <= av;

        if (m == MODE_NVFP4) begin
            sw0_i <= gen_ue4m3(rng[7:0]);
            sa0_i <= gen_ue4m3(rng[15:8]);
            sw1_i <= gen_ue4m3(rng[23:16]);
            sa1_i <= gen_ue4m3(rng[31:24]);
        end else if (m == MODE_W4A8_NV_E4M3 || m == MODE_W4A8_NV_E5M2 ||
                     m == MODE_W4A6_NV_E2M3 || m == MODE_W4A6_NV_E3M2) begin
            sw0_i <= gen_ue4m3(rng[7:0]);
            sa0_i <= gen_ue8m0(rng[15:8]);
            sw1_i <= 8'd0;
            sa1_i <= 8'd0;
        end else begin
            sw0_i <= gen_ue8m0(rng[7:0]);
            sa0_i <= gen_ue8m0(rng[15:8]);
            sw1_i <= 8'd0;
            sa1_i <= 8'd0;
        end
    endtask

    always @(posedge clk) begin
        if (rst_n && out_valid_o) begin
            out_cnt <= out_cnt + 1;
            if (^out_fp32_o === 1'bx) begin
                x_err_cnt <= x_err_cnt + 1;
            end
        end
    end

    initial begin
        mode_arg = 0;
        vcd_path = "unimx_saif.vcd";
        void'($value$plusargs("MODE=%d", mode_arg));
        void'($value$plusargs("VCD_OUT=%s", vcd_path));

        // Exact K=1024 workload per output channel:
        //   32 MACs/cyc (MXFP4/NVFP4) -> 32 steps/ch (finalize 3.125%)
        //   16 MACs/cyc (FP6/W4A8/FP8) -> 64 steps/ch (finalize 1.5625%)
        k_steps_per_ch = (mode_arg == MODE_MXFP4 || mode_arg == MODE_NVFP4) ? 32 : 64;

        rng         = 64'hCAFE_BABE_1234_5678 ^ (64'(mode_arg) * 64'h9E37_79B9_7F4A_7C15);
        rst_n       = 1'b0;
        valid_i     = 1'b0;
        mode_i      = mode_arg[3:0];
        ch_sel_i    = 1'b0;
        acc_clear_i = 1'b0;
        finalize_i  = 1'b0;
        w_vec_i     = 128'd0;
        a_vec_i     = 128'd0;
        sw0_i       = 8'd127;
        sa0_i       = 8'd127;
        sw1_i       = 8'd127;
        sa1_i       = 8'd127;
        out_cnt     = 0;
        x_err_cnt   = 0;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;

        // Deterministic all-1.0 functional self-check before steady-state SAIF capture
        run_all_ones_selfcheck(mode_arg[3:0]);

        // 16-cycle pipeline warm-up before VCD capture
        for (int c = 0; c < 16; c++) begin
            @(negedge clk);
            drive_one_cycle(c, mode_arg[3:0]);
        end

        @(posedge clk);
        $dumpfile(vcd_path);
        $dumpvars(0, u_dut);

        // 2,048 steady-state cycles
        for (int c = 16; c < 2064; c++) begin
            @(negedge clk);
            drive_one_cycle(c, mode_arg[3:0]);
        end

        @(posedge clk);
        $dumpoff;
        $display("SAIF_UNIMX_DONE: mode=%0d vcd=%s out_cnt=%0d x_err=%0d",
                 mode_arg, vcd_path, out_cnt, x_err_cnt);
        if (x_err_cnt != 0) $fatal(1, "X detected on out_fp32_o!");
        $finish;
    end
endmodule
