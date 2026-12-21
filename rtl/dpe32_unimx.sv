// =============================================================================
// UniMX-TC DPE-32 Top-Level Processing Element (v2.6 RTL-Faithful Balanced)
//
// 5-Stage Pipelined Architecture (II = 1, deterministic 5-cycle latency):
//   Stage 1 (R1): 16x Sub-Byte Reconfigurable 4x4 Fabric (256 atoms)
//                 + balanced 2-level FP max-exp pre-reduction (`e_max_l2[0:3]`)
//                 (R1 holds Stage-2 FP inputs at constant 0 during INT modes!)
//   Stage 2 (R2): Bifurcated Dual-Domain Reduction (0.0000 mW mutual shutdown!):
//                   * INT: Dual 16x10b Split-Slice CSA + NVFP4 2x(13x8) + 50b Zero-LZC
//                   * FP : Final 4-to-1 e_max + 16x(8b->36b) expanding funnel
//                          shifters + 36b unsigned CSA + 5b upper sign-fold
//   Stage 3 (R3): Shared 41x4 UE4M3 NV-weight shift-add (W4A6-NV & W4A8-NV)
//                 + Feedforward Zero-CPA 2's-Complement LSD + 32b sQ1.30 Align + RTO
//   Stage 4 (R4): 2-Cycle Interleaved (C0, C1) DGDN-ACC Feedback + RTO (no Sticky FF)
//   Stage 5 (R5): Native-ICG-Gated Post-Accumulation FP32 Normalizer & RNE
// =============================================================================
module dpe32_unimx
    import unimx_pkg::*;
#(
    parameter int FRAC_BITS       = 30,
    parameter int HEADROOM_BITS   = 9,
    parameter bit USE_RTO         = 1'b1,
    parameter bit ENABLE_DUAL_ISO = 1'b1,
    parameter bit NV_NAIVE_LZC    = 1'b0
) (
    input  logic         clk,
    input  logic         rst_n,

    input  logic         valid_i,
    input  logic [3:0]   mode_i,
    input  logic         ch_sel_i,
    input  logic         acc_clear_i,
    input  logic         finalize_i,
    input  logic [127:0] w_vec_i,
    input  logic [127:0] a_vec_i,
    input  logic [7:0]   sw0_i,
    input  logic [7:0]   sa0_i,
    input  logic [6:0]   sw1_i,
    input  logic [6:0]   sa1_i,

    output logic         out_valid_o,
    output logic         out_ch_o,
    output logic [31:0]  out_fp32_o
);

    // -------------------------------------------------------------------------
    // Stage 1: 16x Sub-Byte Reconfigurable 4x4 Fabric + 2-Level FP Max-Exp
    // -------------------------------------------------------------------------
    logic               s1_is_int_mode;
    logic               s1_is_fp4_dual;
    logic               s1_is_wnv_scale;
    logic signed [8:0]  s1_fp4_prod   [0:31];
    logic signed [18:0] s1_int16_prod [0:15];
    logic signed [9:0]  s1_int_blk_exp;
    logic [3:0]         s1_w_nv_sig;
    logic [7:0]         s1_nv_sf_m0, s1_nv_sf_m1;
    logic signed [6:0]  s1_nv_e0, s1_nv_e1;
    logic [15:0]        s1_fp_lane_nz;
    logic [15:0]        s1_fp_sign;
    logic [7:0]         s1_fp_sig_norm [0:15];
    logic [5:0]         s1_fp_exp_p    [0:15];
    logic [5:0]         s1_fp_emax_l2  [0:3];
    logic signed [9:0]  s1_fp_base_exp;
    logic               s1_blk_is_nan, s1_blk_is_inf, s1_blk_inf_sign;

    unimx_fabric_4x4 #(
        .ENABLE_DUAL_ISO (ENABLE_DUAL_ISO)
    ) u_fabric (
        .mode_i         (mode_i),
        .w_vec_i        (w_vec_i),
        .a_vec_i        (a_vec_i),
        .sw0_i          (sw0_i),
        .sa0_i          (sa0_i),
        .sw1_i          (sw1_i),
        .sa1_i          (sa1_i),
        .is_int_mode_o  (s1_is_int_mode),
        .is_fp4_dual_o  (s1_is_fp4_dual),
        .is_wnv_scale_o (s1_is_wnv_scale),
        .fp4_prod_o     (s1_fp4_prod),
        .int16_prod_o   (s1_int16_prod),
        .int_blk_exp_o  (s1_int_blk_exp),
        .w_nv_sig_o     (s1_w_nv_sig),
        .nv_sf_m0_o     (s1_nv_sf_m0),
        .nv_sf_m1_o     (s1_nv_sf_m1),
        .nv_e0_o        (s1_nv_e0),
        .nv_e1_o        (s1_nv_e1),
        .fp_lane_nz_o   (s1_fp_lane_nz),
        .fp_sign_o      (s1_fp_sign),
        .fp_sig_norm_o  (s1_fp_sig_norm),
        .fp_exp_p_o     (s1_fp_exp_p),
        .fp_emax_l2_o   (s1_fp_emax_l2),
        .fp_base_exp_o  (s1_fp_base_exp),
        .blk_is_nan_o   (s1_blk_is_nan),
        .blk_is_inf_o   (s1_blk_is_inf),
        .blk_inf_sign_o (s1_blk_inf_sign)
    );

    // Register Stage R1:
    //   - Shared 304-bit INT payload (`16 x 19b`): packs 32x9b FP4 OR 16x19b FP6/W4A6
    //   - Dedicated FP payload: held constant (0.0000 mW dynamic) during all 8 INT modes!
    logic               valid_r1, ch_sel_r1, acc_clear_r1, finalize_r1;
    logic [3:0]         mode_r1;
    logic               is_int_r1, is_fp4_dual_r1, is_wnv_scale_r1;
    logic [18:0]        int_shared_r1 [0:15];
    logic signed [9:0]  int_blk_exp_r1;
    logic [3:0]         w_nv_sig_r1;
    logic [7:0]         nv_sf_m0_r1, nv_sf_m1_r1;
    logic signed [6:0]  nv_e0_r1, nv_e1_r1;
    logic [15:0]        fp_lane_nz_r1;
    logic [15:0]        fp_sign_r1;
    logic [7:0]         fp_sig_norm_r1 [0:15];
    logic [5:0]         fp_exp_p_r1    [0:15];
    logic [5:0]         fp_emax_l2_r1  [0:3];
    logic signed [9:0]  fp_base_exp_r1;
    logic               blk_is_nan_r1, blk_is_inf_r1, blk_inf_sign_r1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_r1        <= 1'b0;
            ch_sel_r1       <= 1'b0;
            acc_clear_r1    <= 1'b0;
            finalize_r1     <= 1'b0;
            mode_r1         <= 4'd0;
            is_int_r1       <= 1'b1;
            is_fp4_dual_r1  <= 1'b1;
            is_wnv_scale_r1 <= 1'b0;
            int_blk_exp_r1  <= 10'sd0;
            w_nv_sig_r1     <= 4'd0;
            nv_sf_m0_r1     <= 8'd0;
            nv_sf_m1_r1     <= 8'd0;
            nv_e0_r1        <= 7'sd0;
            nv_e1_r1        <= 7'sd0;
            fp_lane_nz_r1   <= 16'd0;
            fp_sign_r1      <= 16'd0;
            fp_base_exp_r1  <= 10'sd0;
            blk_is_nan_r1   <= 1'b0;
            blk_is_inf_r1   <= 1'b0;
            blk_inf_sign_r1 <= 1'b0;
            for (int i = 0; i < 16; i++) begin
                int_shared_r1[i]  <= 19'd0;
                fp_sig_norm_r1[i] <= 8'd0;
                fp_exp_p_r1[i]    <= 6'd0;
            end
            for (int j = 0; j < 4; j++) begin
                fp_emax_l2_r1[j]  <= 6'd0;
            end
        end else begin
            valid_r1     <= valid_i;
            ch_sel_r1    <= ch_sel_i;
            acc_clear_r1 <= acc_clear_i;
            finalize_r1  <= finalize_i;
            if (valid_i) begin
                mode_r1         <= mode_i;
                is_int_r1       <= s1_is_int_mode;
                is_fp4_dual_r1  <= s1_is_fp4_dual;
                is_wnv_scale_r1 <= s1_is_wnv_scale;
                w_nv_sig_r1     <= s1_w_nv_sig;
                blk_is_nan_r1   <= s1_blk_is_nan;
                blk_is_inf_r1   <= s1_blk_is_inf;
                blk_inf_sign_r1 <= s1_blk_inf_sign;

                if (s1_is_int_mode || !ENABLE_DUAL_ISO) begin
                    int_blk_exp_r1 <= s1_int_blk_exp;
                    if (s1_is_fp4_dual) begin
                        for (int i = 0; i < 16; i++) begin
                            int_shared_r1[i] <= {1'b0, s1_fp4_prod[16 + i], s1_fp4_prod[i]};
                        end
                        nv_sf_m0_r1 <= s1_nv_sf_m0;
                        nv_sf_m1_r1 <= s1_nv_sf_m1;
                        nv_e0_r1    <= s1_nv_e0;
                        nv_e1_r1    <= s1_nv_e1;
                    end else begin
                        for (int i = 0; i < 16; i++) begin
                            int_shared_r1[i] <= $unsigned(s1_int16_prod[i]);
                        end
                    end
                end
                if (!s1_is_int_mode || !ENABLE_DUAL_ISO) begin
                    fp_lane_nz_r1  <= s1_fp_lane_nz;
                    fp_sign_r1     <= s1_fp_sign;
                    fp_base_exp_r1 <= s1_fp_base_exp;
                    for (int i = 0; i < 16; i++) begin
                        fp_sig_norm_r1[i] <= s1_fp_sig_norm[i];
                        fp_exp_p_r1[i]    <= s1_fp_exp_p[i];
                    end
                    for (int j = 0; j < 4; j++) begin
                        fp_emax_l2_r1[j]  <= s1_fp_emax_l2[j];
                    end
                end
            end
        end
    end

    // Zero-gate wire unpacking of shared 304-bit INT payload into Stage-1 INT
    logic signed [8:0]  fp4_prod_r1   [0:31];
    logic signed [18:0] int16_prod_r1 [0:15];
    always_comb begin
        for (int i = 0; i < 16; i++) begin
            fp4_prod_r1[i]      = $signed(int_shared_r1[i][8:0]);
            fp4_prod_r1[16 + i] = $signed(int_shared_r1[i][17:9]);
            int16_prod_r1[i]    = $signed(int_shared_r1[i]);
        end
    end

    // -------------------------------------------------------------------------
    // Stage 2: Dual-Domain Reduction (Stage-1 INT || Stage-2 FP -> R2)
    // -------------------------------------------------------------------------
    logic signed [BLK_IN_W-1:0] int_blk_val, fp_blk_val;
    logic signed [9:0]          int_blk_exp, fp_blk_exp;

    unimx_stage1_int #(
        .ENABLE_DUAL_ISO (ENABLE_DUAL_ISO),
        .NV_NAIVE_LZC    (NV_NAIVE_LZC)
    ) u_stage1_int (
        .mode_i        (mode_r1),
        .is_int_mode_i (is_int_r1),
        .is_fp4_dual_i (is_fp4_dual_r1),
        .fp4_prod_i    (fp4_prod_r1),
        .int16_prod_i  (int16_prod_r1),
        .int_blk_exp_i (int_blk_exp_r1),
        .nv_sf_m0_i    (nv_sf_m0_r1),
        .nv_sf_m1_i    (nv_sf_m1_r1),
        .nv_e0_i       (nv_e0_r1),
        .nv_e1_i       (nv_e1_r1),
        .blk_val_o     (int_blk_val),
        .blk_exp_o     (int_blk_exp)
    );

    unimx_stage2_fp #(
        .ENABLE_DUAL_ISO (ENABLE_DUAL_ISO)
    ) u_stage2_fp (
        .is_int_mode_i (is_int_r1),
        .fp_lane_nz_i  (fp_lane_nz_r1),
        .fp_sign_i     (fp_sign_r1),
        .fp_sig_norm_i (fp_sig_norm_r1),
        .fp_exp_p_i    (fp_exp_p_r1),
        .fp_emax_l2_i  (fp_emax_l2_r1),
        .fp_base_exp_i (fp_base_exp_r1),
        .blk_val_o     (fp_blk_val),
        .blk_exp_o     (fp_blk_exp)
    );

    // Register Stage R2
    logic                       valid_r2, ch_sel_r2, acc_clear_r2, finalize_r2;
    logic                       is_wnv_scale_r2;
    logic [3:0]                 w_nv_sig_r2;
    logic signed [BLK_IN_W-1:0] blk_val_r2;
    logic signed [9:0]          blk_exp_r2;
    logic                       blk_is_nan_r2, blk_is_inf_r2, blk_inf_sign_r2;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_r2        <= 1'b0;
            ch_sel_r2       <= 1'b0;
            acc_clear_r2    <= 1'b0;
            finalize_r2     <= 1'b0;
            is_wnv_scale_r2 <= 1'b0;
            w_nv_sig_r2     <= 4'd0;
            blk_val_r2      <= '0;
            blk_exp_r2      <= 10'sd0;
            blk_is_nan_r2   <= 1'b0;
            blk_is_inf_r2   <= 1'b0;
            blk_inf_sign_r2 <= 1'b0;
        end else begin
            valid_r2     <= valid_r1;
            ch_sel_r2    <= ch_sel_r1;
            acc_clear_r2 <= acc_clear_r1;
            finalize_r2  <= finalize_r1;
            if (valid_r1) begin
                is_wnv_scale_r2 <= is_wnv_scale_r1;
                w_nv_sig_r2     <= w_nv_sig_r1;
                blk_val_r2      <= is_int_r1 ? int_blk_val : fp_blk_val;
                blk_exp_r2      <= is_int_r1 ? int_blk_exp : fp_blk_exp;
                blk_is_nan_r2   <= blk_is_nan_r1;
                blk_is_inf_r2   <= blk_is_inf_r1;
                blk_inf_sign_r2 <= blk_inf_sign_r1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 3/4/5: Shared 41x4 NV Scaler + DGDN-ACC (LSD -> C0/C1 ACC -> NORM)
    // -------------------------------------------------------------------------
    unimx_dgdn_acc #(
        .FRAC_BITS     (FRAC_BITS),
        .HEADROOM_BITS (HEADROOM_BITS),
        .USE_RTO       (USE_RTO)
    ) u_dgdn_acc (
        .clk               (clk),
        .rst_n             (rst_n),
        .valid_r2_i        (valid_r2),
        .ch_sel_r2_i       (ch_sel_r2),
        .acc_clear_r2_i    (acc_clear_r2),
        .finalize_r2_i     (finalize_r2),
        .is_wnv_scale_r2_i (is_wnv_scale_r2),
        .w_nv_sig_r2_i     (w_nv_sig_r2),
        .blk_val_r2_i      (blk_val_r2),
        .blk_exp_r2_i      (blk_exp_r2),
        .blk_is_nan_r2_i   (blk_is_nan_r2),
        .blk_is_inf_r2_i   (blk_is_inf_r2),
        .blk_inf_sign_r2_i (blk_inf_sign_r2),
        .out_valid_o       (out_valid_o),
        .out_ch_o          (out_ch_o),
        .out_fp32_o        (out_fp32_o)
    );

endmodule
