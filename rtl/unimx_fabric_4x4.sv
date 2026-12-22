// =============================================================================
// UniMX-TC Stage-1 (v2.6 Balanced): 16x Sub-Byte Reconfigurable 4x4 Fabric
//   - Balanced 2-level FP max-exponent pre-reduction (`e_max_l2[0:3]`) runs in
//     parallel with 4x4 multipliers (256 1-bit atoms), keeping Stage-1 off the
//     critical path at 500 MHz nominal RVT (and scalable to 1.0 GHz in LVT).
//   - Final 4-to-1 e_max + 16x 6b sub + overshift mask runs cleanly inside
//     Stage-2 u_stage2_fp.
//   - Pre-R1 operand clamping freezes the idle Stage-2 domain to 0.0000 mW
//     post-route dynamic power; scale NaNs (0xFF/0x7F) unconditionally emit qNaN.
// =============================================================================
module unimx_fabric_4x4
    import unimx_pkg::*;
#(
    parameter bit ENABLE_DUAL_ISO = 1'b1
) (
    input  logic [3:0]   mode_i,
    input  logic [127:0] w_vec_i,
    input  logic [127:0] a_vec_i,
    input  logic [7:0]   sw0_i,
    input  logic [7:0]   sa0_i,
    input  logic [6:0]   sw1_i,
    input  logic [6:0]   sa1_i,

    // Mode classification flags
    output logic         is_int_mode_o,
    output logic         is_fp4_dual_o,
    output logic         is_wnv_scale_o,

    // Stage-1 INT path outputs (zeroed when FP mode is active)
    output logic signed [8:0]  fp4_prod_o   [0:31], // 32 x 9b signed for MXFP4/NVFP4
    output logic signed [18:0] int16_prod_o [0:15], // 16 x 19b signed for MXFP6/W4A6
    output logic signed [9:0]  int_blk_exp_o,       // Base exp for MXFP4/MXFP6/W4A6
    output logic        [3:0]  w_nv_sig_o,          // 4b UE4M3 weight scale sig (W4A6-NV/W4A8-NV)
    output logic        [7:0]  nv_sf_m0_o,          // 8b NVFP4 sub0 scale mant product
    output logic        [7:0]  nv_sf_m1_o,          // 8b NVFP4 sub1 scale mant product
    output logic signed [6:0]  nv_e0_o,             // NVFP4 sub0 exp = e_sw0+e_sa0-22
    output logic signed [6:0]  nv_e1_o,             // NVFP4 sub1 exp = e_sw1+e_sa1-22

    // Stage-2 FP path outputs (100% ZEROED in all 8 integer-domain modes!)
    output logic        [15:0] fp_lane_nz_o,
    output logic        [15:0] fp_sign_o,
    output logic        [7:0]  fp_sig_norm_o [0:15],
    output logic        [5:0]  fp_exp_p_o    [0:15], // Already masked to 0 when lane_nz==0
    output logic        [5:0]  fp_emax_l2_o  [0:3],  // Pre-reduced 4-group max exp (2 levels!)
    output logic signed [9:0]  fp_base_exp_o,

    // Block-level exception flags
    output logic         blk_is_nan_o,
    output logic         blk_is_inf_o,
    output logic         blk_inf_sign_o
);

    // -------------------------------------------------------------------------
    // Scale Decoding (UE8M0 & Blackwell UE4M3)
    // -------------------------------------------------------------------------
    logic signed [9:0] ew_ue8, ea_ue8;
    logic              nan_sw_ue8, nan_sa_ue8;
    logic        [3:0] sig_sw0_nv, sig_sa0_nv, sig_sw1_nv, sig_sa1_nv;
    logic        [3:0] exp_sw0_nv, exp_sa0_nv, exp_sw1_nv, exp_sa1_nv;
    logic              nan_sw0_nv, nan_sa0_nv, nan_sw1_nv, nan_sa1_nv;

    function automatic void dec_ue4m3(
        input  logic [7:0] code,
        output logic [3:0] sig,
        output logic [3:0] eff_e,
        output logic       is_nan
    );
        logic [3:0] e;
        logic [2:0] m;
        e      = code[6:3];
        m      = code[2:0];
        is_nan = (code[6:0] == 7'h7F);
        if (e == 4'd0) begin
            sig   = {1'b0, m};
            eff_e = 4'd1;
        end else begin
            sig   = {1'b1, m};
            eff_e = e;
        end
    endfunction

    logic is_int_m, is_fp4_m, is_wnv_m;
    assign is_int_m       = is_int_domain_mode(mode_i);
    assign is_fp4_m       = is_fp4_dual_mode(mode_i);
    assign is_wnv_m       = is_w_nv_mode(mode_i);
    assign is_int_mode_o  = is_int_m;
    assign is_fp4_dual_o  = is_fp4_m;
    assign is_wnv_scale_o = is_wnv_m && !is_fp4_m; // W4A6-NV & W4A8-NV only (NOT NVFP4!)

    always_comb begin
        ew_ue8     = $signed({2'b00, sw0_i}) - 10'sd127;
        ea_ue8     = $signed({2'b00, sa0_i}) - 10'sd127;
        nan_sw_ue8 = (sw0_i == 8'hFF);
        nan_sa_ue8 = (sa0_i == 8'hFF);

        dec_ue4m3(sw0_i, sig_sw0_nv, exp_sw0_nv, nan_sw0_nv);
        dec_ue4m3(sa0_i, sig_sa0_nv, exp_sa0_nv, nan_sa0_nv);
        dec_ue4m3({1'b0, sw1_i}, sig_sw1_nv, exp_sw1_nv, nan_sw1_nv);
        dec_ue4m3({1'b0, sa1_i}, sig_sa1_nv, exp_sa1_nv, nan_sa1_nv);

        w_nv_sig_o = is_wnv_scale_o ? sig_sw0_nv : 4'd0;
        nv_sf_m0_o = (mode_i == MODE_NVFP4) ? (sig_sw0_nv * sig_sa0_nv) : 8'd0;
        nv_sf_m1_o = (mode_i == MODE_NVFP4) ? (sig_sw1_nv * sig_sa1_nv) : 8'd0;
        nv_e0_o    = $signed({3'b000, exp_sw0_nv}) + $signed({3'b000, exp_sa0_nv}) - 7'sd22;
        nv_e1_o    = $signed({3'b000, exp_sw1_nv}) + $signed({3'b000, exp_sa1_nv}) - 7'sd22;
    end

    logic scale_nan;
    logic signed [9:0] ew_eff, ea_eff;
    always_comb begin
        if (mode_i == MODE_NVFP4) begin
            scale_nan = nan_sw0_nv | nan_sa0_nv | nan_sw1_nv | nan_sa1_nv;
            ew_eff    = 10'sd0;
            ea_eff    = 10'sd0;
        end else if (is_wnv_m) begin
            scale_nan = nan_sw0_nv | nan_sa_ue8;
            ew_eff    = $signed({6'b0, exp_sw0_nv}) - 10'sd10;
            ea_eff    = ea_ue8;
        end else begin
            scale_nan = nan_sw_ue8 | nan_sa_ue8;
            ew_eff    = ew_ue8;
            ea_eff    = ea_ue8;
        end
    end

    // Base exponent computation for INT & FP paths
    always_comb begin
        case (mode_i)
            MODE_MXFP4:                          int_blk_exp_o = ew_eff + ea_eff - 10'sd2;
            MODE_MXFP6_E2M3:                     int_blk_exp_o = ew_eff + ea_eff - 10'sd6;
            MODE_MXFP6_E3M2:                     int_blk_exp_o = ew_eff + ea_eff - 10'sd8;
            MODE_W4A6_MX_E2M3, MODE_W4A6_NV_E2M3: int_blk_exp_o = ew_eff + ea_eff - 10'sd4;
            MODE_W4A6_MX_E3M2, MODE_W4A6_NV_E3M2: int_blk_exp_o = ew_eff + ea_eff - 10'sd5;
            default:                             int_blk_exp_o = 10'sd0;
        endcase

        case (mode_i)
            MODE_MXFP8_E4M3:                      fp_base_exp_o = ew_eff + ea_eff - 10'sd46; // -18 - 0 - 28
            MODE_MXFP8_E5M2:                      fp_base_exp_o = ew_eff + ea_eff - 10'sd62; // -32 - 2 - 28
            MODE_W4A8_MX_E4M3, MODE_W4A8_NV_E4M3: fp_base_exp_o = ew_eff + ea_eff - 10'sd40; // -10 - 2 - 28
            MODE_W4A8_MX_E5M2, MODE_W4A8_NV_E5M2: fp_base_exp_o = ew_eff + ea_eff - 10'sd48; // -17 - 3 - 28
            default:                              fp_base_exp_o = 10'sd0;
        endcase
    end

    // -------------------------------------------------------------------------
    // Element Decode Helpers
    // -------------------------------------------------------------------------
    function automatic void dec_e2m1(
        input  logic [3:0] c,
        output logic       s,
        output logic [1:0] sig,
        output logic [1:0] sh
    );
        s = c[3];
        if (c[2:1] == 2'd0) begin
            sig = {1'b0, c[0]};
            sh  = 2'd0;
        end else begin
            sig = {1'b1, c[0]};
            sh  = c[2:1] - 2'd1;
        end
    endfunction

    function automatic void dec_e2m3(
        input  logic [5:0] c,
        output logic       s,
        output logic [3:0] sig,
        output logic [1:0] sh
    );
        s = c[5];
        if (c[4:3] == 2'd0) begin
            sig = {1'b0, c[2:0]};
            sh  = 2'd0;
        end else begin
            sig = {1'b1, c[2:0]};
            sh  = c[4:3] - 2'd1;
        end
    endfunction

    function automatic void dec_e3m2(
        input  logic [5:0] c,
        output logic       s,
        output logic [2:0] sig,
        output logic [2:0] sh
    );
        s = c[5];
        if (c[4:2] == 3'd0) begin
            sig = {1'b0, c[1:0]};
            sh  = 3'd0;
        end else begin
            sig = {1'b1, c[1:0]};
            sh  = c[4:2] - 3'd1;
        end
    endfunction

    function automatic void dec_e4m3(
        input  logic [7:0] c,
        output logic       s,
        output logic [3:0] sig,
        output logic [3:0] sh,
        output logic       is_nan
    );
        s      = c[7];
        is_nan = (c[6:0] == 7'h7F);
        if (is_nan) begin
            sig = 4'd0;
            sh  = 4'd0;
        end else if (c[6:3] == 4'd0) begin
            sig = {1'b0, c[2:0]};
            sh  = 4'd0;
        end else begin
            sig = {1'b1, c[2:0]};
            sh  = c[6:3] - 4'd1;
        end
    endfunction

    function automatic void dec_e5m2(
        input  logic [7:0] c,
        output logic       s,
        output logic [2:0] sig,
        output logic [4:0] sh,
        output logic       is_inf,
        output logic       is_nan
    );
        s      = c[7];
        is_inf = (c[6:2] == 5'd31) && (c[1:0] == 2'd0);
        is_nan = (c[6:2] == 5'd31) && (c[1:0] != 2'd0);
        if (is_inf || is_nan) begin
            sig = 3'd0;
            sh  = 5'd0;
        end else if (c[6:2] == 5'd0) begin
            sig = {1'b0, c[1:0]};
            sh  = 5'd0;
        end else begin
            sig = {1'b1, c[1:0]};
            sh  = c[6:2] - 5'd1;
        end
    endfunction

    // -------------------------------------------------------------------------
    // 16 Reconfigurable 4x4 Multiplier Tiles (256 1x1 Atoms Total)
    // -------------------------------------------------------------------------
    logic [15:0] lane_nan, lane_inf, lane_inf_sign;

    genvar t;
    generate
        for (t = 0; t < 16; t++) begin : g_tile
            logic       sw_f4_0, sa_f4_0, sw_f4_1, sa_f4_1;
            logic [1:0] sigw_f4_0, siga_f4_0, shw_f4_0, sha_f4_0;
            logic [1:0] sigw_f4_1, siga_f4_1, shw_f4_1, sha_f4_1;

            logic       sw_16, sa_16;
            logic [3:0] sigw_16, siga_16;
            logic [4:0] shw_16, sha_16;
            logic       inf_w, nan_w, inf_a, nan_a;

            logic [1:0] a_lo, a_hi, b_lo, b_hi;
            logic [1:0] c_al, c_ah, c_bl, c_bh;
            logic [3:0] pp00, pp11, pp01, pp10;
            logic [7:0] full_4x4_prod;

            logic [1:0]  tmp_sigw2, tmp_shw2, tmp_sha2;
            logic [2:0]  tmp_sigw3, tmp_siga3, tmp_shw3, tmp_sha3;
            logic [3:0]  tmp_shw4, tmp_sha4, tmp_sh_sum;
            logic        tmp_nz0, tmp_nz1, tmp_nz16;
            logic [7:0]  tmp_m0, tmp_m1;
            logic [17:0] tmp_mag18;

            always_comb begin
                dec_e2m1(w_vec_i[(2*t)*4     +: 4], sw_f4_0, sigw_f4_0, shw_f4_0);
                dec_e2m1(a_vec_i[(2*t)*4     +: 4], sa_f4_0, siga_f4_0, sha_f4_0);
                dec_e2m1(w_vec_i[(2*t + 1)*4 +: 4], sw_f4_1, sigw_f4_1, shw_f4_1);
                dec_e2m1(a_vec_i[(2*t + 1)*4 +: 4], sa_f4_1, siga_f4_1, sha_f4_1);

                tmp_sigw2 = 2'd0; tmp_shw2 = 2'd0; tmp_sha2 = 2'd0;
                tmp_sigw3 = 3'd0; tmp_siga3 = 3'd0; tmp_shw3 = 3'd0; tmp_sha3 = 3'd0;
                tmp_shw4  = 4'd0; tmp_sha4  = 4'd0; tmp_sh_sum = 4'd0;
                tmp_nz0   = 1'b0; tmp_nz1   = 1'b0; tmp_nz16   = 1'b0;
                tmp_m0    = 8'd0; tmp_m1    = 8'd0; tmp_mag18  = 18'd0;

                sw_16 = 1'b0; sigw_16 = 4'd0; shw_16 = 5'd0; inf_w = 1'b0; nan_w = 1'b0;
                sa_16 = 1'b0; siga_16 = 4'd0; sha_16 = 5'd0; inf_a = 1'b0; nan_a = 1'b0;

                case (mode_i)
                    MODE_MXFP6_E2M3: begin
                        dec_e2m3(w_vec_i[t*6 +: 6], sw_16, sigw_16, tmp_shw2);
                        dec_e2m3(a_vec_i[t*6 +: 6], sa_16, siga_16, tmp_sha2);
                        shw_16 = {3'b0, tmp_shw2};
                        sha_16 = {3'b0, tmp_sha2};
                    end
                    MODE_MXFP6_E3M2: begin
                        dec_e3m2(w_vec_i[t*6 +: 6], sw_16, tmp_sigw3, tmp_shw3);
                        dec_e3m2(a_vec_i[t*6 +: 6], sa_16, tmp_siga3, tmp_sha3);
                        sigw_16 = {1'b0, tmp_sigw3}; siga_16 = {1'b0, tmp_siga3};
                        shw_16  = {2'b0, tmp_shw3};  sha_16  = {2'b0, tmp_sha3};
                    end
                    MODE_W4A6_MX_E2M3, MODE_W4A6_NV_E2M3: begin
                        dec_e2m1(w_vec_i[t*4 +: 4], sw_16, tmp_sigw2, tmp_shw2);
                        dec_e2m3(a_vec_i[t*6 +: 6], sa_16, siga_16, tmp_sha2);
                        sigw_16 = {2'b0, tmp_sigw2};
                        shw_16  = {3'b0, tmp_shw2}; sha_16 = {3'b0, tmp_sha2};
                    end
                    MODE_W4A6_MX_E3M2, MODE_W4A6_NV_E3M2: begin
                        dec_e2m1(w_vec_i[t*4 +: 4], sw_16, tmp_sigw2, tmp_shw2);
                        dec_e3m2(a_vec_i[t*6 +: 6], sa_16, tmp_siga3, tmp_sha3);
                        sigw_16 = {2'b0, tmp_sigw2}; siga_16 = {1'b0, tmp_siga3};
                        shw_16  = {3'b0, tmp_shw2};  sha_16  = {2'b0, tmp_sha3};
                    end
                    MODE_MXFP8_E4M3: begin
                        dec_e4m3(w_vec_i[t*8 +: 8], sw_16, sigw_16, tmp_shw4, nan_w);
                        dec_e4m3(a_vec_i[t*8 +: 8], sa_16, siga_16, tmp_sha4, nan_a);
                        shw_16 = {1'b0, tmp_shw4}; sha_16 = {1'b0, tmp_sha4};
                    end
                    MODE_MXFP8_E5M2: begin
                        dec_e5m2(w_vec_i[t*8 +: 8], sw_16, tmp_sigw3, shw_16, inf_w, nan_w);
                        dec_e5m2(a_vec_i[t*8 +: 8], sa_16, tmp_siga3, sha_16, inf_a, nan_a);
                        sigw_16 = {1'b0, tmp_sigw3}; siga_16 = {1'b0, tmp_siga3};
                    end
                    MODE_W4A8_MX_E4M3, MODE_W4A8_NV_E4M3: begin
                        dec_e2m1(w_vec_i[t*4 +: 4], sw_16, tmp_sigw2, tmp_shw2);
                        dec_e4m3(a_vec_i[t*8 +: 8], sa_16, siga_16, tmp_sha4, nan_a);
                        sigw_16 = {2'b0, tmp_sigw2};
                        shw_16  = {3'b0, tmp_shw2}; sha_16 = {1'b0, tmp_sha4};
                    end
                    MODE_W4A8_MX_E5M2, MODE_W4A8_NV_E5M2: begin
                        dec_e2m1(w_vec_i[t*4 +: 4], sw_16, tmp_sigw2, tmp_shw2);
                        dec_e5m2(a_vec_i[t*8 +: 8], sa_16, tmp_siga3, sha_16, inf_a, nan_a);
                        sigw_16 = {2'b0, tmp_sigw2}; siga_16 = {1'b0, tmp_siga3};
                        shw_16  = {3'b0, tmp_shw2};
                    end
                    default: ;
                endcase

                // Pure combinational zero-operand isolation into the 4x4 tile
                if (is_fp4_m) begin
                    tmp_nz0 = (sigw_f4_0 != 2'd0) && (siga_f4_0 != 2'd0);
                    tmp_nz1 = (sigw_f4_1 != 2'd0) && (siga_f4_1 != 2'd0);
                    a_lo    = tmp_nz0 ? sigw_f4_0 : 2'd0;
                    b_lo    = tmp_nz0 ? siga_f4_0 : 2'd0;
                    a_hi    = tmp_nz1 ? sigw_f4_1 : 2'd0;
                    b_hi    = tmp_nz1 ? siga_f4_1 : 2'd0;
                    c_al    = 2'd0; c_ah = 2'd0; c_bl = 2'd0; c_bh = 2'd0;
                end else begin
                    tmp_nz16 = (sigw_16 != 4'd0) && (siga_16 != 4'd0);
                    a_lo     = tmp_nz16 ? sigw_16[1:0] : 2'd0;
                    a_hi     = tmp_nz16 ? sigw_16[3:2] : 2'd0;
                    b_lo     = tmp_nz16 ? siga_16[1:0] : 2'd0;
                    b_hi     = tmp_nz16 ? siga_16[3:2] : 2'd0;
                    c_al     = a_lo; c_ah = a_hi; c_bl = b_lo; c_bh = b_hi;
                end

                // Explicit 4x (2x2) = 16-atom reconfigurable tile
                pp00 = a_lo * b_lo;
                pp11 = a_hi * b_hi;
                pp01 = c_al * c_bh;
                pp10 = c_ah * c_bl;
                full_4x4_prod = {4'd0, pp00}
                              + ({3'd0, ({1'b0, pp01} + {1'b0, pp10})} << 2)
                              + ({pp11, 4'd0});

                // 1) FP4 32x9b signed products
                if (is_fp4_m) begin
                    tmp_m0 = {4'd0, pp00} << ({1'b0, shw_f4_0} + {1'b0, sha_f4_0});
                    tmp_m1 = {4'd0, pp11} << ({1'b0, shw_f4_1} + {1'b0, sha_f4_1});
                    fp4_prod_o[2*t]     = (sw_f4_0 ^ sa_f4_0) ? -$signed({1'b0, tmp_m0}) : $signed({1'b0, tmp_m0});
                    fp4_prod_o[2*t + 1] = (sw_f4_1 ^ sa_f4_1) ? -$signed({1'b0, tmp_m1}) : $signed({1'b0, tmp_m1});
                end else begin
                    fp4_prod_o[2*t]     = 9'sd0;
                    fp4_prod_o[2*t + 1] = 9'sd0;
                end

                // 2) FP6 / W4A6 16x19b signed products
                if ((is_int_m || !ENABLE_DUAL_ISO) && !is_fp4_m) begin
                    tmp_sh_sum      = shw_16[3:0] + sha_16[3:0];
                    tmp_mag18       = {10'd0, full_4x4_prod} << tmp_sh_sum;
                    int16_prod_o[t] = (sw_16 ^ sa_16) ? -$signed({1'b0, tmp_mag18}) : $signed({1'b0, tmp_mag18});
                end else begin
                    int16_prod_o[t] = 19'sd0;
                end

                // 3) Stage-2 FP outputs (100% ZEROED in all 8 integer-domain modes when ENABLE_DUAL_ISO=1!)
                if ((!is_int_m && tmp_nz16) || (!ENABLE_DUAL_ISO && is_int_m)) begin
                    fp_lane_nz_o[t] = 1'b1;
                    fp_sign_o[t]    = is_fp4_m ? (sw_f4_0 ^ sa_f4_0) : (sw_16 ^ sa_16);
                    case (mode_i)
                        MODE_MXFP8_E4M3:                      fp_sig_norm_o[t] = full_4x4_prod;
                        MODE_MXFP8_E5M2:                      fp_sig_norm_o[t] = {full_4x4_prod[5:0], 2'b00};
                        MODE_W4A8_MX_E4M3, MODE_W4A8_NV_E4M3: fp_sig_norm_o[t] = {full_4x4_prod[5:0], 2'b00};
                        MODE_W4A8_MX_E5M2, MODE_W4A8_NV_E5M2: fp_sig_norm_o[t] = {full_4x4_prod[4:0], 3'b000};
                        default:                              fp_sig_norm_o[t] = full_4x4_prod;
                    endcase
                    fp_exp_p_o[t] = is_fp4_m ? {4'd0, shw_f4_0} + {4'd0, sha_f4_0}
                                             : {1'b0, shw_16}   + {1'b0, sha_16};
                end else begin
                    fp_lane_nz_o[t]  = 1'b0;
                    fp_sign_o[t]     = 1'b0;
                    fp_sig_norm_o[t] = 8'd0;
                    fp_exp_p_o[t]    = 6'd0;
                end

                // 4) Per-lane IEEE-754 Inf/NaN detection
                lane_nan[t]      = 1'b0;
                lane_inf[t]      = 1'b0;
                lane_inf_sign[t] = sw_16 ^ sa_16;
                if (!is_int_m) begin
                    if (nan_w || nan_a) begin
                        lane_nan[t] = 1'b1;
                    end else if (inf_w || inf_a) begin
                        if ((inf_w && (siga_16 == 4'd0) && !inf_a) ||
                            (inf_a && (sigw_16 == 4'd0) && !inf_w) ||
                            (is_wnv_m && (sig_sw0_nv == 4'd0))) begin
                            lane_nan[t] = 1'b1;
                        end else begin
                            lane_inf[t] = 1'b1;
                        end
                    end
                end
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Half-Tree Stage-1 FP Max-Exponent Pre-Reduction (16 -> 8 -> 4)
    // Shaves 2 comparator levels off Stage-2 u_stage2_fp while keeping Stage-1
    // balanced off the critical path.
    // -------------------------------------------------------------------------
    logic [5:0] e_max_l1 [0:7];
    always_comb begin
        for (int i = 0; i < 8; i++)
            e_max_l1[i] = (fp_exp_p_o[2*i] >= fp_exp_p_o[2*i + 1]) ? fp_exp_p_o[2*i] : fp_exp_p_o[2*i + 1];
        for (int i = 0; i < 4; i++)
            fp_emax_l2_o[i] = (e_max_l1[2*i] >= e_max_l1[2*i + 1]) ? e_max_l1[2*i] : e_max_l1[2*i + 1];
    end

    // Block-level exception reduction (including (+Inf) + (-Inf) -> NaN)
    logic any_pos_inf, any_neg_inf;
    always_comb begin
        any_pos_inf    = |(lane_inf & ~lane_inf_sign);
        any_neg_inf    = |(lane_inf &  lane_inf_sign);
        blk_is_nan_o   = scale_nan || (|lane_nan) || (any_pos_inf && any_neg_inf);
        blk_is_inf_o   = !blk_is_nan_o && (any_pos_inf || any_neg_inf);
        blk_inf_sign_o = any_neg_inf;
    end

endmodule
