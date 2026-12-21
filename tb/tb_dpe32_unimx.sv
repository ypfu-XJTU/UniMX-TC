// =============================================================================
// Self-Checking Cycle-by-Cycle VCS Testbench for UniMX-TC DPE-32 (v2.3)
//
// Verifies BOTH:
//   1. Every finalized FP32 output (out_valid_o, out_ch_o, out_fp32_o)
//      bit-for-bit (`===`) against `unimx_golden.py` across 120,000+ cycles!
//   2. (In RTL sim, unless `GATE_SIM` is defined): EVERY SINGLE CYCLE's
//      post-update channel bank state (Acc_40b, E_anchor_10b, Valid, NaN, Inf,
//      InfSign) — true 100% cycle-accurate 0-Mismatch Phase-2 Exit Gate!
//   3. Optional VCD/SAIF switching dump when `+DUMP_SAIF` or `+DUMP_VCD` is passed.
// =============================================================================
`timescale 1ns/1ps

module tb_dpe32_unimx;
    import unimx_pkg::*;

    localparam int FRAC_BITS     = 30;
    localparam int HEADROOM_BITS = 9;
    localparam int W_ACC         = FRAC_BITS + HEADROOM_BITS + 1;
    localparam real CLK_PERIOD   = 1.0; // 1.0 GHz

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
        .FRAC_BITS     (FRAC_BITS),
        .HEADROOM_BITS (HEADROOM_BITS)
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
        .sw1_i       (sw1_i[6:0]),
        .sa1_i       (sa1_i[6:0]),
        .out_valid_o (out_valid_o),
        .out_ch_o    (out_ch_o),
        .out_fp32_o  (out_fp32_o)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD / 2.0) clk = ~clk;

    // -------------------------------------------------------------------------
    // Exact 5-Stage Pipeline Scoreboard Queues
    //   Input driven before posedge T:
    //     - posedge T+0 -> R1
    //     - posedge T+1 -> R2
    //     - posedge T+2 -> R3
    //     - posedge T+3 -> S4_ACC updates bank[ch] & R4 latches (if finalize)
    //     - posedge T+4 -> out_valid_o & out_fp32_o valid!
    // -------------------------------------------------------------------------
    typedef struct packed {
        logic [31:0] cyc_id;
        logic [3:0]  mode;
        logic        ch_sel;
        logic [39:0] exp_acc;
        logic [9:0]  exp_e;
        logic [3:0]  exp_bflags;
    } bank_exp_t;

    typedef struct packed {
        logic [31:0] cyc_id;
        logic [3:0]  mode;
        logic        ch_sel;
        logic [31:0] exp_fp32;
    } fp32_exp_t;

    bank_exp_t bank_q [$];
    fp32_exp_t fp32_q [$];

    // Delay trackers aligned to pipeline stages
    logic [3:0] valid_d;
    logic [3:0] fin_d;

    int unsigned bank_checked    = 0;
    int unsigned bank_mismatches = 0;
    int unsigned fp32_checked    = 0;
    int unsigned fp32_mismatches = 0;
    int unsigned mode_fp32_pass [0:13];
    int unsigned total_cycles_driven = 0;

    // Cycle-accurate bank & FP32 output checker
    always @(posedge clk) begin
        if (!rst_n) begin
            valid_d <= 4'b0;
            fin_d   <= 4'b0;
        end else begin
            // Shift pipeline validity trackers
            valid_d <= {valid_d[2:0], valid_i};
            fin_d   <= {fin_d[2:0],   (valid_i && finalize_i)};

            // Check right after NBA updates settle (#0.05ns)
            #0.05;

`ifndef GATE_SIM
            // Check Stage-4 bank state after posedge T+3 (valid_d[3] == 1 after NBA!)
            if (valid_d[3]) begin
                bank_exp_t be;
                logic [39:0] got_acc;
                logic [9:0]  got_e;
                logic [3:0]  got_bf;
                be      = bank_q.pop_front();
                got_acc = u_dut.u_dgdn_acc.bank_acc[be.ch_sel];
                got_e   = u_dut.u_dgdn_acc.bank_e_anchor[be.ch_sel];
                got_bf  = {
                    u_dut.u_dgdn_acc.bank_valid[be.ch_sel],
                    u_dut.u_dgdn_acc.bank_is_nan[be.ch_sel],
                    u_dut.u_dgdn_acc.bank_is_inf[be.ch_sel],
                    u_dut.u_dgdn_acc.bank_inf_sign[be.ch_sel]
                };
                bank_checked++;
                // Compare flags always; compare acc & e_anchor when valid & finite
                if ((got_bf !== be.exp_bflags) ||
                    (be.exp_bflags[3] && !be.exp_bflags[2] && !be.exp_bflags[1] &&
                     ((got_acc !== be.exp_acc) || (got_e !== be.exp_e)))) begin
                    bank_mismatches++;
                    if (bank_mismatches <= 20) begin
                        $display("[BANK MISMATCH] cyc=%0d mode=%0d ch=%0d | got acc=%010x e=%03x bf=%01x | exp acc=%010x e=%03x bf=%01x",
                                 be.cyc_id, be.mode, be.ch_sel, got_acc, got_e, got_bf, be.exp_acc, be.exp_e, be.exp_bflags);
                    end
                end
            end
`endif

            // Check Stage-5 finalized FP32 output (when out_valid_o == 1)
            if (out_valid_o) begin
                fp32_exp_t fe;
                if (fp32_q.size() == 0) begin
                    fp32_mismatches++;
                    $display("[FP32 MISMATCH] Unexpected out_valid_o=1 with empty expected queue!");
                end else begin
                    fe = fp32_q.pop_front();
                    fp32_checked++;
                    if ((out_ch_o !== fe.ch_sel) || (out_fp32_o !== fe.exp_fp32)) begin
                        fp32_mismatches++;
                        if (fp32_mismatches <= 20) begin
                            $display("[FP32 MISMATCH] cyc=%0d mode=%0d | got ch=%0d fp32=0x%08x | exp ch=%0d fp32=0x%08x",
                                     fe.cyc_id, fe.mode, out_ch_o, out_fp32_o, fe.ch_sel, fe.exp_fp32);
                        end
                    end else begin
                        mode_fp32_pass[fe.mode]++;
                    end
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // Main Stimulus Driver (reads `vcs_vectors.hex`)
    // -------------------------------------------------------------------------
    string vec_file;
    int    fd, rc;
    int    max_cycles;
    logic [7:0]   r_ctrl;
    logic [127:0] r_w, r_a;
    logic [7:0]   r_sw0, r_sa0, r_sw1, r_sa1;
    logic [39:0]  r_acc;
    logic [11:0]  r_e12;
    logic [3:0]   r_bf;
    logic [31:0]  r_fp32;

    initial begin
        for (int m = 0; m < 14; m++) mode_fp32_pass[m] = 0;

        if (!$value$plusargs("VEC_FILE=%s", vec_file))
            vec_file = "vcs_vectors.hex";
        if (!$value$plusargs("MAX_CYCLES=%d", max_cycles))
            max_cycles = 0; // 0 = run all vectors in file

        if ($test$plusargs("DUMP_VCD")) begin
            $dumpfile("dpe32_unimx.vcd");
            $dumpvars(0, u_dut);
        end

        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FATAL: Cannot open vector file %s", vec_file);
            $finish(1);
        end

        // Reset sequence
        rst_n       = 1'b0;
        valid_i     = 1'b0;
        mode_i      = 4'd0;
        ch_sel_i    = 1'b0;
        acc_clear_i = 1'b0;
        finalize_i  = 1'b0;
        w_vec_i     = '0;
        a_vec_i     = '0;
        sw0_i = 8'd0; sa0_i = 8'd0; sw1_i = 8'd0; sa1_i = 8'd0;

        repeat (5) @(negedge clk);
        rst_n = 1'b1;
        @(negedge clk);

        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h\n",
                         r_ctrl, r_w, r_a, r_sw0, r_sa0, r_sw1, r_sa1,
                         r_acc, r_e12, r_bf, r_fp32);
            if (rc != 11) break;

            valid_i     = 1'b1;
            acc_clear_i = r_ctrl[6];
            finalize_i  = r_ctrl[5];
            ch_sel_i    = r_ctrl[4];
            mode_i      = r_ctrl[3:0];
            w_vec_i     = r_w;
            a_vec_i     = r_a;
            sw0_i       = r_sw0;
            sa0_i       = r_sa0;
            sw1_i       = r_sw1;
            sa1_i       = r_sa1;

            // Push golden expectations into scoreboard queues
            begin
                bank_exp_t be;
                be.cyc_id     = total_cycles_driven;
                be.mode       = mode_i;
                be.ch_sel     = ch_sel_i;
                be.exp_acc    = r_acc;
                be.exp_e      = r_e12[9:0];
                be.exp_bflags = r_bf;
                bank_q.push_back(be);
            end
            if (finalize_i) begin
                fp32_exp_t fe;
                fe.cyc_id   = total_cycles_driven;
                fe.mode     = mode_i;
                fe.ch_sel   = ch_sel_i;
                fe.exp_fp32 = r_fp32;
                fp32_q.push_back(fe);
            end

            total_cycles_driven++;
            @(negedge clk);

            if ((max_cycles > 0) && (total_cycles_driven >= max_cycles)) break;
        end

        // Drain 5-stage pipeline cleanly
        valid_i     = 1'b0;
        acc_clear_i = 1'b0;
        finalize_i  = 1'b0;
        repeat (10) @(negedge clk);
        $fclose(fd);

        $display("======================================================================");
        $display("UniMX-TC (v2.3) VCS Bit-Exact Verification Summary");
        $display("======================================================================");
        $display("  Total stimulus cycles driven : %0d", total_cycles_driven);
`ifndef GATE_SIM
        $display("  Per-cycle bank checks        : %0d (mismatches: %0d, leftover_q: %0d)",
                 bank_checked, bank_mismatches, bank_q.size());
`endif
        $display("  Finalized FP32 checks        : %0d (mismatches: %0d, leftover_q: %0d)",
                 fp32_checked, fp32_mismatches, fp32_q.size());
        for (int m = 0; m < 14; m++) begin
            $display("    Mode %2d FP32 PASS count    : %0d", m, mode_fp32_pass[m]);
        end
        $display("======================================================================");

        if ((bank_mismatches == 0) && (fp32_mismatches == 0) && (fp32_q.size() == 0)
`ifndef GATE_SIM
            && (bank_q.size() == 0) && (bank_checked == total_cycles_driven)
`endif
        ) begin
            $display("PHASE2_VCS_PASS: 0 MISMATCH across %0d cycles and %0d FP32 dot products!",
                     total_cycles_driven, fp32_checked);
            $finish(0);
        end else begin
            $display("PHASE2_VCS_FAIL: mismatches detected!");
            $finish(1);
        end
    end

endmodule
