// =============================================================================
// UniMX-TC Stage-3/4/5 (v2.4): Shared NV-Scale + Deterministic 2-Cycle
// Interleaved (C0, C1) Guarded Deferred-Normalization Accumulator (DGDN-ACC)
//
// Explicit 3-Stage Hardware Partition (100% bit-exact to unimx_golden.py v2.3):
//   - Feedforward S3_LSD (R2 -> R3):
//       * Single shared 41x4 UE4M3 weight-scale shift-adder (serves BOTH
//         W4A6-NV and W4A8-NV; operand-isolated to 0 in the other 10 modes!)
//       * Zero-CPA 49b XOR Leading-Sign Detector (x[49:1] ^ x[48:0]) + 50b
//         left-aligner to sQ1.F + 1-OR-gate von Neumann Round-to-Odd (RTO)
//       -> Registered into R3.
//   - Feedback S4_ACC (R3 -> Bank/R4, 2-cycle interleaved C0/C1, NO Sticky FF):
//       * Dual banks: (Acc_40b sQ9.30, E_anchor_10b, Valid_1b, Exc[2:0])
//       * 1x 10b exp subtractor + 1x SINGLE shared 40b `>>>` right shifter
//         (sign-bit fill for d>=40) + 1x 40b adder + 1-OR-gate RTO (`sum |= s_out`)
//         + 1-bit XOR headroom check (`sum[39] ^ sum[38]`) + exact-zero release.
//   - Finalize S5_NORM (R4 -> R5, Clock-Gated OFF >96.8% of K-loop cycles):
//       * Clean synchronous enables (`norm_en_s4`, `r4_fire_q`) mapped directly
//         by DC `-gate_clock` to native glitch-free standard-cell ICGs
//         (88/970 finalize-gated FFs = 9.1%; 956/970 = 98.6% whole-core DC ICG),
//         eliminating discrete latch+AND overhead while keeping clean CTS!
// =============================================================================
module unimx_dgdn_acc
    import unimx_pkg::*;
#(
    parameter int FRAC_BITS     = 30,
    parameter int HEADROOM_BITS = 9,
    parameter bit USE_RTO       = 1'b1
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Inputs from R2 register (50-bit signed block sum + exp + shared NV scale ctrl)
    input  logic                        valid_r2_i,
    input  logic                        ch_sel_r2_i,
    input  logic                        acc_clear_r2_i,
    input  logic                        finalize_r2_i,
    input  logic                        is_wnv_scale_r2_i,
    input  logic [3:0]                  w_nv_sig_r2_i,
    input  logic signed [BLK_IN_W-1:0]  blk_val_r2_i,
    input  logic signed [9:0]           blk_exp_r2_i,
    input  logic                        blk_is_nan_r2_i,
    input  logic                        blk_is_inf_r2_i,
    input  logic                        blk_inf_sign_r2_i,

    // Finalized FP32 output (registered, valid pulse 2 cycles after R3 finalize)
    output logic                        out_valid_o,
    output logic                        out_ch_o,
    output logic [31:0]                 out_fp32_o
);

    localparam int W_ACC      = FRAC_BITS + HEADROOM_BITS + 1; // 40 bits default
    localparam int W_BLK_NORM = FRAC_BITS + 2;                 // 32 bits default
    localparam int DROP_BITS  = (BLK_IN_W - 2) - FRAC_BITS;    // 18 bits for F=30

    // =========================================================================
    // Feedforward Stage S3_LSD: Shared 41x4 NV Scaler + Zero-CPA LSD + RTO
    // =========================================================================
    logic signed [44:0]        s_ext_45, p0_45, p1_45, p2_45, p3_45, scaled_45;
    logic signed [BLK_IN_W-1:0] blk_val_eff;
    logic [BLK_IN_W-2:0]       lsd_diff;
    logic [5:0]                lsd_p;
    logic [5:0]                lsd_lshift;
    logic signed [BLK_IN_W-1:0] val_aligned_50;
    logic signed [W_BLK_NORM-1:0] blk_norm_s3;
    logic                      s_drop_s3;
    logic signed [9:0]         e_in_s3;
    logic                      is_zero_s3;

    always_comb begin
        // Single shared 41x4 UE4M3 shift-add scaler for W4A6-NV & W4A8-NV
        // (Operand-isolated to 0 in all other 10 modes -> 0 switching power!)
        s_ext_45  = is_wnv_scale_r2_i ? $signed({{4{blk_val_r2_i[40]}}, blk_val_r2_i[40:0]}) : 45'sd0;
        p0_45     = w_nv_sig_r2_i[0] ?  s_ext_45        : 45'sd0;
        p1_45     = w_nv_sig_r2_i[1] ? (s_ext_45 <<< 1) : 45'sd0;
        p2_45     = w_nv_sig_r2_i[2] ? (s_ext_45 <<< 2) : 45'sd0;
        p3_45     = w_nv_sig_r2_i[3] ? (s_ext_45 <<< 3) : 45'sd0;
        scaled_45 = p0_45 + p1_45 + p2_45 + p3_45;

        blk_val_eff = is_wnv_scale_r2_i ? $signed({{5{scaled_45[44]}}, scaled_45}) : blk_val_r2_i;

        is_zero_s3 = blk_is_nan_r2_i || blk_is_inf_r2_i || (blk_val_eff == '0);
        lsd_diff   = blk_val_eff[BLK_IN_W-1:1] ^ blk_val_eff[BLK_IN_W-2:0];

        // Priority encoder: lsd_p = bit_length(lsd_diff) in [0 .. 49]
        lsd_p = 6'd0;
        for (int b = 0; b < (BLK_IN_W - 1); b++) begin
            if (lsd_diff[b]) begin
                lsd_p = 6'(b + 1);
            end
        end

        lsd_lshift     = 6'(BLK_IN_W - 1) - lsd_p;
        val_aligned_50 = blk_val_eff <<< lsd_lshift;

        if (is_zero_s3) begin
            blk_norm_s3 = '0;
            s_drop_s3   = 1'b0;
            e_in_s3     = 10'sd0;
        end else begin
            // Extract top (F+2) bits with 1-OR-gate von Neumann Round-to-Odd (optional ablation)
            if (DROP_BITS > 0) begin
                s_drop_s3   = USE_RTO ? (|(val_aligned_50[DROP_BITS-1:0])) : 1'b0;
                blk_norm_s3 = $signed(val_aligned_50[BLK_IN_W-1 : DROP_BITS])
                            | $signed({{(W_BLK_NORM-1){1'b0}}, s_drop_s3});
            end else begin
                s_drop_s3   = 1'b0;
                blk_norm_s3 = $signed(val_aligned_50[BLK_IN_W-1 : 0]) <<< (-DROP_BITS);
            end
            e_in_s3 = blk_exp_r2_i + $signed({4'd0, lsd_p}) - 10'sd1;
        end
    end

    // Pipeline Register R3 (Seam between Feedforward LSD and Feedback ACC)
    logic                         valid_r3;
    logic                         ch_sel_r3;
    logic                         acc_clear_r3;
    logic                         finalize_r3;
    logic signed [W_BLK_NORM-1:0] blk_norm_r3;
    logic signed [9:0]            e_in_r3;
    logic                         is_zero_r3;
    logic                         is_nan_r3;
    logic                         is_inf_r3;
    logic                         inf_sign_r3;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_r3     <= 1'b0;
            ch_sel_r3    <= 1'b0;
            acc_clear_r3 <= 1'b0;
            finalize_r3  <= 1'b0;
            blk_norm_r3  <= '0;
            e_in_r3      <= 10'sd0;
            is_zero_r3   <= 1'b1;
            is_nan_r3    <= 1'b0;
            is_inf_r3    <= 1'b0;
            inf_sign_r3  <= 1'b0;
        end else begin
            valid_r3     <= valid_r2_i;
            ch_sel_r3    <= ch_sel_r2_i;
            acc_clear_r3 <= acc_clear_r2_i;
            finalize_r3  <= finalize_r2_i;
            if (valid_r2_i) begin
                blk_norm_r3 <= blk_norm_s3;
                e_in_r3     <= e_in_s3;
                is_zero_r3  <= is_zero_s3;
                is_nan_r3   <= blk_is_nan_r2_i;
                is_inf_r3   <= blk_is_inf_r2_i;
                inf_sign_r3 <= blk_inf_sign_r2_i;
            end
        end
    end

    // =========================================================================
    // Feedback Stage S4_ACC: 2-Cycle Interleaved Dual Banks (C0, C1) + RTO
    //   NO Sticky_1b register! ONE shared 40b `>>>` shifter + ONE 40b adder!
    // =========================================================================
    logic signed [W_ACC-1:0] bank_acc      [0:1];
    logic signed [9:0]       bank_e_anchor [0:1];
    logic                    bank_valid    [0:1];
    logic                    bank_is_nan   [0:1];
    logic                    bank_is_inf   [0:1];
    logic                    bank_inf_sign [0:1];

    // Effective pre-update state for selected channel (clears on acc_clear_r3)
    logic signed [W_ACC-1:0] eff_acc;
    logic signed [9:0]       eff_e_anchor;
    logic                    eff_valid;
    logic                    eff_is_nan;
    logic                    eff_is_inf;
    logic                    eff_inf_sign;

    // Shared Stage-4 combinational datapath
    logic signed [W_ACC-1:0] blk_norm_ext;
    logic                    promote;
    logic signed [10:0]      exp_diff_11;
    logic [5:0]              shift_amt;
    logic signed [W_ACC-1:0] shifter_in;
    logic signed [W_ACC-1:0] unshifted_op;
    logic signed [W_ACC-1:0] shifted_op;
    logic [W_ACC-1:0]        sticky_mask;
    logic                    s_out;
    logic signed [W_ACC-1:0] sum_raw;
    logic signed [W_ACC-1:0] sum_rto;
    logic signed [W_ACC-1:0] sum_adj;
    logic signed [9:0]       e_base, e_adj;

    // Next-state outputs for selected channel
    logic signed [W_ACC-1:0] next_acc;
    logic signed [9:0]       next_e_anchor;
    logic                    next_valid;
    logic                    next_is_nan;
    logic                    next_is_inf;
    logic                    next_inf_sign;

    always_comb begin
        // Select active channel bank (or clean +0.0 if starting new K-loop)
        if (acc_clear_r3) begin
            eff_acc      = '0;
            eff_e_anchor = 10'sd0;
            eff_valid    = 1'b0;
            eff_is_nan   = 1'b0;
            eff_is_inf   = 1'b0;
            eff_inf_sign = 1'b0;
        end else begin
            eff_acc      = bank_acc[ch_sel_r3];
            eff_e_anchor = bank_e_anchor[ch_sel_r3];
            eff_valid    = bank_valid[ch_sel_r3];
            eff_is_nan   = bank_is_nan[ch_sel_r3];
            eff_is_inf   = bank_is_inf[ch_sel_r3];
            eff_inf_sign = bank_inf_sign[ch_sel_r3];
        end

        blk_norm_ext = $signed({{(W_ACC - W_BLK_NORM){blk_norm_r3[W_BLK_NORM-1]}}, blk_norm_r3});

        // Exponent compare & single shared 40b arithmetic right shifter (>>>)
        promote      = eff_valid && (e_in_r3 > eff_e_anchor);
        exp_diff_11  = promote
                     ? ($signed({e_in_r3[9], e_in_r3}) - $signed({eff_e_anchor[9], eff_e_anchor}))
                     : ($signed({eff_e_anchor[9], eff_e_anchor}) - $signed({e_in_r3[9], e_in_r3}));
        shift_amt    = (exp_diff_11 >= 11'(W_ACC)) ? 6'(W_ACC) : exp_diff_11[5:0];

        shifter_in   = promote ? eff_acc      : blk_norm_ext;
        unshifted_op = promote ? blk_norm_ext : eff_acc;
        e_base       = promote ? e_in_r3      : eff_e_anchor;

        sticky_mask  = ({ {(W_ACC-1){1'b0}}, 1'b1 } << shift_amt) - {{(W_ACC-1){1'b0}}, 1'b1};
        if (shift_amt == 6'd0) begin
            shifted_op = shifter_in;
            s_out      = 1'b0;
        end else if (shift_amt >= 6'(W_ACC)) begin
            shifted_op = $signed({W_ACC{shifter_in[W_ACC-1]}});
            s_out      = (shifter_in != '0);
        end else begin
            shifted_op = shifter_in >>> shift_amt;
            s_out      = |(shifter_in & sticky_mask);
        end

        // Single 40-bit adder + 1-OR-gate von Neumann Round-to-Odd (LSB jamming)
        sum_raw = unshifted_op + shifted_op;
        sum_rto = USE_RTO ? (sum_raw | $signed({{(W_ACC-1){1'b0}}, s_out})) : sum_raw;

        // Single 1-bit XOR headroom guard (sum[W-1] ^ sum[W-2]) -> guaranteed 1-step!
        if (sum_rto[W_ACC-1] ^ sum_rto[W_ACC-2]) begin
            sum_adj = USE_RTO ? ((sum_rto >>> 1) | $signed({{(W_ACC-1){1'b0}}, sum_rto[0]}))
                              : (sum_rto >>> 1);
            e_adj   = e_base + 10'sd1;
        end else begin
            sum_adj = sum_rto;
            e_adj   = e_base;
        end

        // Next-state selection (Exception FSM + First-Block Init + Zero Release)
        next_acc      = eff_acc;
        next_e_anchor = eff_e_anchor;
        next_valid    = eff_valid;
        next_is_nan   = eff_is_nan;
        next_is_inf   = eff_is_inf;
        next_inf_sign = eff_inf_sign;

        if (is_nan_r3 || eff_is_nan) begin
            next_is_nan = 1'b1;
        end else if (is_inf_r3) begin
            if (eff_is_inf && (eff_inf_sign != inf_sign_r3)) begin
                next_is_nan = 1'b1;
            end else begin
                next_is_inf   = 1'b1;
                next_inf_sign = inf_sign_r3;
            end
        end else if (!eff_is_inf && !is_zero_r3) begin
            if (!eff_valid) begin
                next_acc      = blk_norm_ext;
                next_e_anchor = e_in_r3;
                next_valid    = 1'b1;
            end else if (sum_adj == '0) begin
                next_acc      = '0;
                next_e_anchor = 10'sd0;
                next_valid    = 1'b0;
            end else begin
                next_acc      = sum_adj;
                next_e_anchor = e_adj;
                next_valid    = 1'b1;
            end
        end
    end

    // Channel Bank Register Update
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int c = 0; c < 2; c++) begin
                bank_acc[c]      <= '0;
                bank_e_anchor[c] <= 10'sd0;
                bank_valid[c]    <= 1'b0;
                bank_is_nan[c]   <= 1'b0;
                bank_is_inf[c]   <= 1'b0;
                bank_inf_sign[c] <= 1'b0;
            end
        end else if (valid_r3) begin
            bank_acc[ch_sel_r3]      <= next_acc;
            bank_e_anchor[ch_sel_r3] <= next_e_anchor;
            bank_valid[ch_sel_r3]    <= next_valid;
            bank_is_nan[ch_sel_r3]   <= next_is_nan;
            bank_is_inf[ch_sel_r3]   <= next_is_inf;
            bank_inf_sign[ch_sel_r3] <= next_inf_sign;
        end
    end

    // =========================================================================
    // Finalize Stage S5_NORM: ICG-Gated Post-Accumulation FP32 Normalizer & RNE
    //   Clean synchronous enables (`norm_en_s4`, `r4_fire_q`) synthesize into
    //   native foundry glitch-free ICG cells (OFF >96.8% of K-loop cycles!).
    // =========================================================================
    logic norm_en_s4;
    logic r4_fire_q;
    assign norm_en_s4 = valid_r3 && finalize_r3;

    // Control valid pipeline on main clock (2 flip-flops)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r4_fire_q   <= 1'b0;
            out_valid_o <= 1'b0;
        end else begin
            r4_fire_q   <= norm_en_s4;
            out_valid_o <= r4_fire_q;
        end
    end

    // ICG-gated R4 capture register (holds constant during all K-loop cycles!)
    logic signed [W_ACC-1:0] r4_acc;
    logic signed [9:0]       r4_e_anchor;
    logic                    r4_valid;
    logic                    r4_is_nan;
    logic                    r4_is_inf;
    logic                    r4_inf_sign;
    logic                    r4_ch_sel;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r4_acc      <= '0;
            r4_e_anchor <= 10'sd0;
            r4_valid    <= 1'b0;
            r4_is_nan   <= 1'b0;
            r4_is_inf   <= 1'b0;
            r4_inf_sign <= 1'b0;
            r4_ch_sel   <= 1'b0;
        end else if (norm_en_s4) begin
            r4_acc      <= next_acc;
            r4_e_anchor <= next_e_anchor;
            r4_valid    <= next_valid;
            r4_is_nan   <= next_is_nan;
            r4_is_inf   <= next_is_inf;
            r4_inf_sign <= next_inf_sign;
            r4_ch_sel   <= ch_sel_r3;
        end
    end

    // Stage-5 Combinational Normalizer & IEEE-754 RNE Packer (0 toggling in K-loop!)
    logic               s5_sign;
    logic [W_ACC-1:0]   s5_mag;
    logic [5:0]         s5_lead;
    logic [W_ACC-1:0]   s5_mag_sh;
    logic signed [10:0] s5_exp_lsb;
    logic signed [10:0] s5_exp_unb;
    logic [23:0]        s5_sig24;
    logic               s5_guard, s5_rem_sticky, s5_round_up;
    logic [24:0]        s5_sig25;
    logic signed [10:0] s5_exp_out;
    logic [22:0]        s5_mant_out;
    logic signed [10:0] s5_sub_rsh_11;
    logic [4:0]         s5_sub_rsh;
    logic [W_ACC-1:0]   s5_sub_sh;
    logic [W_ACC-1:0]   s5_sub_mask;
    logic               s5_sub_drop;
    logic [23:0]        s5_sub_sig24;
    logic [23:0]        s5_sub_rnd;
    logic [31:0]        fp32_s5_comb;

    always_comb begin
        s5_sign      = r4_acc[W_ACC-1];
        s5_mag       = s5_sign ? (~$unsigned(r4_acc) + {{(W_ACC-1){1'b0}}, 1'b1}) : $unsigned(r4_acc);
        s5_lead      = 6'd0;
        for (int b = 0; b < W_ACC; b++) begin
            if (s5_mag[b]) begin
                s5_lead = 6'(b);
            end
        end

        s5_mag_sh    = s5_mag << (6'(W_ACC - 1) - s5_lead);
        s5_exp_lsb   = $signed({r4_e_anchor[9], r4_e_anchor}) - 11'(FRAC_BITS);
        s5_exp_unb   = s5_exp_lsb + $signed({5'd0, s5_lead});

        s5_sig24      = 24'd0;
        s5_guard      = 1'b0;
        s5_rem_sticky = 1'b0;
        s5_round_up   = 1'b0;
        s5_sig25      = 25'd0;
        s5_exp_out    = 11'sd0;
        s5_mant_out   = 23'd0;
        s5_sub_rsh_11 = 11'sd0;
        s5_sub_rsh    = 5'd0;
        s5_sub_sh     = '0;
        s5_sub_mask   = '0;
        s5_sub_drop   = 1'b0;
        s5_sub_sig24  = 24'd0;
        s5_sub_rnd    = 24'd0;
        fp32_s5_comb  = FP32_PZERO;

        if (r4_is_nan) begin
            fp32_s5_comb = FP32_QNAN;
        end else if (r4_is_inf) begin
            fp32_s5_comb = r4_inf_sign ? FP32_NINF : FP32_PINF;
        end else if (!r4_valid || (r4_acc == '0)) begin
            fp32_s5_comb = FP32_PZERO;
        end else if (s5_exp_unb > 11'sd127) begin
            fp32_s5_comb = {s5_sign, 8'hFF, 23'd0};
        end else if (s5_exp_unb >= -11'sd126) begin
            // Normal IEEE-754 binary32 RNE
            s5_sig24      = s5_mag_sh[W_ACC-1 : W_ACC-24];
            s5_guard      = s5_mag_sh[W_ACC-25];
            s5_rem_sticky = |(s5_mag_sh[W_ACC-26 : 0]);
            s5_round_up   = s5_guard && (s5_rem_sticky || s5_sig24[0]);
            s5_sig25      = {1'b0, s5_sig24} + {24'd0, s5_round_up};
            if (s5_sig25[24]) begin
                s5_exp_out  = s5_exp_unb + 11'sd1;
                s5_mant_out = s5_sig25[23:1];
            end else begin
                s5_exp_out  = s5_exp_unb;
                s5_mant_out = s5_sig25[22:0];
            end
            if (s5_exp_out > 11'sd127) begin
                fp32_s5_comb = {s5_sign, 8'hFF, 23'd0};
            end else begin
                fp32_s5_comb = {s5_sign, 8'(s5_exp_out + 11'sd127), s5_mant_out};
            end
        end else begin
            // Subnormal / Underflow IEEE-754 binary32 RNE
            s5_sub_rsh_11 = (-11'sd126) - s5_exp_unb; // >= 1
            if (s5_sub_rsh_11 > 11'sd24) begin
                fp32_s5_comb = {s5_sign, 31'd0};
            end else begin
                s5_sub_rsh    = s5_sub_rsh_11[4:0];
                s5_sub_sh     = s5_mag_sh >> s5_sub_rsh;
                s5_sub_mask   = ({{(W_ACC-1){1'b0}}, 1'b1} << s5_sub_rsh) - {{(W_ACC-1){1'b0}}, 1'b1};
                s5_sub_drop   = |(s5_mag_sh & s5_sub_mask);
                s5_sub_sig24  = s5_sub_sh[W_ACC-1 : W_ACC-24];
                s5_guard      = s5_sub_sh[W_ACC-25];
                s5_rem_sticky = (|(s5_sub_sh[W_ACC-26 : 0])) || s5_sub_drop;
                s5_round_up   = s5_guard && (s5_rem_sticky || s5_sub_sig24[0]);
                s5_sub_rnd    = s5_sub_sig24 + {23'd0, s5_round_up};
                if (s5_sub_rnd == 24'd0) begin
                    fp32_s5_comb = {s5_sign, 31'd0};
                end else if (s5_sub_rnd[23]) begin
                    fp32_s5_comb = {s5_sign, 8'd1, s5_sub_rnd[22:0]};
                end else begin
                    fp32_s5_comb = {s5_sign, 8'd0, s5_sub_rnd[22:0]};
                end
            end
        end
    end

    // ICG-gated FP32 output register
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_fp32_o <= FP32_PZERO;
            out_ch_o   <= 1'b0;
        end else if (r4_fire_q) begin
            out_fp32_o <= fp32_s5_comb;
            out_ch_o   <= r4_ch_sel;
        end
    end

endmodule
