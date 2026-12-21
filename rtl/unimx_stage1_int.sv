// =============================================================================
// UniMX-TC Stage-1 Integer-Domain Reduction Unit (v2.5):
//   1. Zero-Redundancy Dual Symmetric 16x10b Signed Split-Slice CSA Trees
//      (Tree_A, Tree_B + single 14-bit splice adder; ZERO pre-tree shifters!):
//        - FP4 dual mode (MXFP4/NVFP4): Tree_A sums lanes 0..15 -> P0 (13b),
//          Tree_B sums lanes 16..31 -> P1 (13b), MXFP4 total = P0 + P1 (14b)
//        - FP6/W4A6 mode (16x19b): using exact identity
//          x = 2^9 * signed(x[18:9]) + unsigned(x[8:0]):
//          Tree_A sums {1'b0, x[8:0]} -> sum_a (14b signed >=0)
//          Tree_B sums x[18:9]        -> sum_b (14b signed)
//          Splice: total[8:0] = sum_a[8:0]; total[22:9] = sum_b + sum_a[13:9]
//   2. NVFP4 2x (13x8) Local Scale Multipliers + Zero-LZC Lossless 50-bit
//      Sub-Block Combiner (5b exp diff + 21b->49b left shift + 22b upper adder)
//   3. W4A6-NV (23x4) unified with W4A8-NV (41x4) inside Stage-3 unimx_dgdn_acc!
// =============================================================================
module unimx_stage1_int
    import unimx_pkg::*;
#(
    parameter bit ENABLE_DUAL_ISO = 1'b1,
    parameter bit NV_NAIVE_LZC    = 1'b0
) (
    input  logic [3:0]         mode_i,
    input  logic               is_int_mode_i,
    input  logic               is_fp4_dual_i,
    input  logic signed [8:0]  fp4_prod_i   [0:31],
    input  logic signed [18:0] int16_prod_i [0:15],
    input  logic signed [9:0]  int_blk_exp_i,
    input  logic        [7:0]  nv_sf_m0_i,
    input  logic        [7:0]  nv_sf_m1_i,
    input  logic signed [6:0]  nv_e0_i,
    input  logic signed [6:0]  nv_e1_i,

    output logic signed [BLK_IN_W-1:0] blk_val_o,
    output logic signed [9:0]          blk_exp_o
);

    // -------------------------------------------------------------------------
    // Dual Symmetric 16x10b Signed CSA Trees (Tree_A, Tree_B)
    // -------------------------------------------------------------------------
    logic signed [9:0]  tree_a_in [0:15];
    logic signed [9:0]  tree_b_in [0:15];
    logic signed [13:0] sum_a, sum_b;

    always_comb begin
        for (int i = 0; i < 16; i++) begin
            if (ENABLE_DUAL_ISO && !is_int_mode_i) begin
                tree_a_in[i] = 10'sd0;
                tree_b_in[i] = 10'sd0;
            end else if (is_fp4_dual_i) begin
                tree_a_in[i] = $signed({fp4_prod_i[i][8],      fp4_prod_i[i]});
                tree_b_in[i] = $signed({fp4_prod_i[16 + i][8], fp4_prod_i[16 + i]});
            end else begin
                tree_a_in[i] = $signed({1'b0, int16_prod_i[i][8:0]});
                tree_b_in[i] = $signed(int16_prod_i[i][18:9]);
            end
        end

        sum_a = 14'sd0;
        sum_b = 14'sd0;
        for (int i = 0; i < 16; i++) begin
            sum_a = sum_a + $signed({{4{tree_a_in[i][9]}}, tree_a_in[i]});
            sum_b = sum_b + $signed({{4{tree_b_in[i][9]}}, tree_b_in[i]});
        end
    end

    // Splice combiner (1x 14-bit adder; low 9 bits pass straight through)
    logic signed [13:0] splice_upper_14;
    logic signed [22:0] split_total_23;
    logic signed [13:0] mxfp4_total_14;

    always_comb begin
        splice_upper_14 = sum_b + $signed({9'd0, sum_a[13:9]});
        split_total_23  = $signed({splice_upper_14, sum_a[8:0]});
        mxfp4_total_14  = sum_a + sum_b;
    end

    // -------------------------------------------------------------------------
    // NVFP4 2x (13x8) Local Scale Multipliers + Zero-LZC Lossless 50b Combiner
    // -------------------------------------------------------------------------
    logic signed [12:0] p0_13, p1_13;
    logic signed [21:0] v0_full, v1_full;
    logic signed [20:0] v0, v1;
    logic signed [49:0] nv_comb_50;
    logic signed [9:0]  nv_exp_10;

    always_comb begin
        p0_13   = (mode_i == MODE_NVFP4) ? $signed(sum_a[12:0]) : 13'sd0;
        p1_13   = (mode_i == MODE_NVFP4) ? $signed(sum_b[12:0]) : 13'sd0;
        v0_full = p0_13 * $signed({1'b0, nv_sf_m0_i});
        v1_full = p1_13 * $signed({1'b0, nv_sf_m1_i});
        v0      = $signed(v0_full[20:0]);
        v1      = $signed(v1_full[20:0]);
    end

    generate
        if (!NV_NAIVE_LZC) begin : g_nv_zero_lzc
            logic               e0_ge_e1;
            logic signed [20:0] v_hi, v_lo;
            logic signed [6:0]  e_hi, e_lo;
            logic        [4:0]  exp_diff, sh_lo;
            logic signed [48:0] v_lo_sh;
            logic signed [21:0] nv_upper_22;

            always_comb begin
                e0_ge_e1    = (nv_e0_i >= nv_e1_i);
                v_hi        = e0_ge_e1 ? v0      : v1;
                e_hi        = e0_ge_e1 ? nv_e0_i : nv_e1_i;
                v_lo        = e0_ge_e1 ? v1      : v0;
                e_lo        = e0_ge_e1 ? nv_e1_i : nv_e0_i;
                exp_diff    = 5'(e_hi - e_lo);
                sh_lo       = (exp_diff <= 5'd28) ? (5'd28 - exp_diff) : 5'd0;
                v_lo_sh     = $signed({{28{v_lo[20]}}, v_lo}) <<< sh_lo;
                nv_upper_22 = $signed({v_hi[20], v_hi}) + $signed({v_lo_sh[48], v_lo_sh[48:28]});
                nv_comb_50  = $signed({nv_upper_22, v_lo_sh[27:0]});
                nv_exp_10   = {{3{e_hi[6]}}, e_hi} - 10'sd28;
            end
        end else begin : g_nv_naive_lzc
            // Ablation-only: Naive dual-abs + dual-21b-LZC + dual-36b barrel shifter combiner
            logic [20:0]        abs_v0, abs_v1;
            logic [4:0]         lzc_v0, lzc_v1;
            logic signed [6:0]  e_norm0, e_norm1, e_max_nl, d0_nl, d1_nl;
            logic [35:0]        sh_m0, sh_m1;
            logic signed [36:0] s_m0, s_m1, sum_nl;

            always_comb begin
                abs_v0   = v0[20] ? (~$unsigned(v0) + 21'd1) : $unsigned(v0);
                abs_v1   = v1[20] ? (~$unsigned(v1) + 21'd1) : $unsigned(v1);
                lzc_v0   = 5'd0;
                lzc_v1   = 5'd0;
                for (int b = 0; b < 21; b++) begin
                    if (abs_v0[b]) lzc_v0 = 5'(b);
                    if (abs_v1[b]) lzc_v1 = 5'(b);
                end
                e_norm0  = (abs_v0 == 21'd0) ? -7'sd64 : (nv_e0_i + $signed({2'b0, lzc_v0}));
                e_norm1  = (abs_v1 == 21'd0) ? -7'sd64 : (nv_e1_i + $signed({2'b0, lzc_v1}));
                e_max_nl = (e_norm0 >= e_norm1) ? e_norm0 : e_norm1;
                d0_nl    = e_max_nl - e_norm0;
                d1_nl    = e_max_nl - e_norm1;
                sh_m0    = (d0_nl < 7'sd36) ? (({abs_v0, 15'd0} << (5'd20 - lzc_v0)) >> d0_nl[5:0]) : 36'd0;
                sh_m1    = (d1_nl < 7'sd36) ? (({abs_v1, 15'd0} << (5'd20 - lzc_v1)) >> d1_nl[5:0]) : 36'd0;
                s_m0     = v0[20] ? -$signed({1'b0, sh_m0}) : $signed({1'b0, sh_m0});
                s_m1     = v1[20] ? -$signed({1'b0, sh_m1}) : $signed({1'b0, sh_m1});
                sum_nl   = s_m0 + s_m1;
                nv_comb_50 = $signed({{13{sum_nl[36]}}, sum_nl});
                nv_exp_10  = {{3{e_max_nl[6]}}, e_max_nl} - 10'sd35;
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Output Multiplexer (Sign-Extended to 50b Unified Block Bus)
    // (W4A6-NV passes unscaled 23b split_total_23 to shared Stage-3 41x4 scaler)
    // -------------------------------------------------------------------------
    always_comb begin
        case (mode_i)
            MODE_MXFP4: begin
                blk_val_o = $signed({{36{mxfp4_total_14[13]}}, mxfp4_total_14});
                blk_exp_o = int_blk_exp_i;
            end
            MODE_NVFP4: begin
                blk_val_o = nv_comb_50;
                blk_exp_o = nv_exp_10;
            end
            default: begin
                // MXFP6_E2M3, MXFP6_E3M2, W4A6_MX_*, W4A6_NV_* (unscaled)
                blk_val_o = $signed({{27{split_total_23[22]}}, split_total_23});
                blk_exp_o = int_blk_exp_i;
            end
        endcase
    end

endmodule
