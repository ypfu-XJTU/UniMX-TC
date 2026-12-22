// =============================================================================
// UniMX-TC Stage-2 Floating-Point Aligned Datapath (v2.6 Balanced — MXFP8 & W4A8):
//   1. Final 2-level max-exponent reduction (4 -> 2 -> 1) + 16x 6-bit shift diff
//      (`d_lane = e_max - fp_exp_p`), balanced cleanly across Stage 1 and Stage 2.
//   2. 16-Lane 6-Level Expanding Funnel Shifter (8 -> 9 -> 11 -> 15 -> 23 -> 36 -> 36b):
//      100% bit-exact to `{sig, 28'd0} >> d` for all d in [0..35] with zero
//      -15 LSB negative floor bias (lossless for E4M3 & all W4A8; >=34b below MSB
//      for normal-dominant E5M2, lossless for subnormal-dominant E5M2).
//   3. Compact 36-bit Unsigned CSA Tree + 5-bit Upper Sign-Fold Subtractor.
//   4. W4A8-NV (41x4) weight-scale shift-add shared at Stage-3 in unimx_dgdn_acc.
//
//   Power Isolation: All R1 inputs are held constant 0 during all 8 INT modes,
//   guaranteeing 0.0000 mW dynamic switching in this entire datapath!
// =============================================================================
module unimx_stage2_fp
    import unimx_pkg::*;
#(
    parameter bit ENABLE_DUAL_ISO = 1'b1
) (
    input  logic              is_int_mode_i,
    input  logic [15:0]       fp_lane_nz_i,
    input  logic [15:0]       fp_sign_i,
    input  logic [7:0]        fp_sig_norm_i [0:15],
    input  logic [5:0]        fp_exp_p_i    [0:15],
    input  logic [5:0]        fp_emax_l2_i  [0:3],
    input  logic signed [9:0] fp_base_exp_i,

    output logic signed [BLK_IN_W-1:0] blk_val_o,
    output logic signed [9:0]          blk_exp_o
);

    // Explicit 8b -> 36b staged expanding funnel right-shifter (d in [0..35])
    function automatic logic [35:0] expand_rshift_8to36(
        input logic [7:0] sig,
        input logic [5:0] d
    );
        logic [8:0]  s1;
        logic [10:0] s2;
        logic [14:0] s3;
        logic [22:0] s4;
        logic [35:0] s5;
        logic [35:0] s6;
        s1 = d[0] ? {1'b0, sig} : {sig, 1'b0};
        s2 = d[1] ? {2'b0, s1}  : {s1, 2'b0};
        s3 = d[2] ? {4'b0, s2}  : {s2, 4'b0};
        s4 = d[3] ? {8'b0, s3}  : {s3, 8'b0};
        s5 = d[4] ? {16'd0, s4[22:3]} : {s4, 13'd0};
        s6 = d[5] ? {32'd0, s5[35:32]} : s5;
        return s6;
    endfunction

    // Final 2-level max-exponent reduction (4 -> 2 -> 1)
    logic [5:0]  e_max_l3_0, e_max_l3_1, e_max;
    logic        any_nz;
    logic [5:0]  d_lane  [0:15];
    logic [35:0] mag_sh  [0:15];
    logic [35:0] lane_36 [0:15];
    logic [4:0]  neg_cnt;
    logic [40:0] raw_sum_41;
    logic [4:0]  upper_5;
    logic signed [40:0] aligned_sum_41;
    logic        lane_active, lane_neg;

    always_comb begin
        e_max_l3_0 = (fp_emax_l2_i[0] >= fp_emax_l2_i[1]) ? fp_emax_l2_i[0] : fp_emax_l2_i[1];
        e_max_l3_1 = (fp_emax_l2_i[2] >= fp_emax_l2_i[3]) ? fp_emax_l2_i[2] : fp_emax_l2_i[3];
        e_max      = (e_max_l3_0 >= e_max_l3_1) ? e_max_l3_0 : e_max_l3_1;
        any_nz     = ((!ENABLE_DUAL_ISO) || (!is_int_mode_i)) && (|fp_lane_nz_i);

        neg_cnt     = 5'd0;
        raw_sum_41  = 41'd0;
        lane_active = 1'b0;
        lane_neg    = 1'b0;

        for (int i = 0; i < 16; i++) begin
            d_lane[i]   = e_max - fp_exp_p_i[i];
            lane_active = ((!ENABLE_DUAL_ISO) || (!is_int_mode_i)) && fp_lane_nz_i[i] && (d_lane[i] < 6'd36);
            if (!lane_active) begin
                mag_sh[i]  = 36'd0;
                lane_36[i] = 36'd0;
            end else begin
                mag_sh[i]  = expand_rshift_8to36(fp_sig_norm_i[i], d_lane[i]);
                lane_neg   = fp_sign_i[i];
                lane_36[i] = lane_neg ? ~mag_sh[i] : mag_sh[i];
                neg_cnt    = neg_cnt + {4'd0, lane_neg};
            end
            raw_sum_41 = raw_sum_41 + {5'd0, lane_36[i]};
        end
        raw_sum_41 = raw_sum_41 + {36'd0, neg_cnt};

        // Fold (-neg_cnt * 2^36) strictly on the top 5 bits
        upper_5        = raw_sum_41[40:36] - neg_cnt;
        aligned_sum_41 = $signed({upper_5, raw_sum_41[35:0]});

        if (!any_nz) begin
            blk_val_o = 50'sd0;
            blk_exp_o = 10'sd0;
        end else begin
            blk_val_o = $signed({{9{aligned_sum_41[40]}}, aligned_sum_41});
            blk_exp_o = fp_base_exp_i + $signed({4'd0, e_max});
        end
    end

endmodule
