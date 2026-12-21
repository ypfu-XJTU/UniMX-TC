// =============================================================================
// Micro-Benchmark A (UniMX-TC v2.3 Chosen Design):
//   2x Local (13x8) Scale Multipliers + Zero-LZC Lossless 50-bit Combiner
//   (Allows 100% operand-isolation shutdown of 16-lane FP8 aligner & wide CSA)
// =============================================================================
module nv_scale_local_13x8 (
    input  logic               clk,
    input  logic               rst_n,
    input  logic signed [12:0] p0_i,
    input  logic signed [12:0] p1_i,
    input  logic        [7:0]  sf_m0_i,
    input  logic        [7:0]  sf_m1_i,
    input  logic signed [5:0]  e0_i,
    input  logic signed [5:0]  e1_i,
    output logic signed [49:0] comb_o,
    output logic signed [6:0]  exp_o
);
    logic signed [12:0] p0_r, p1_r;
    logic        [7:0]  sf_m0_r, sf_m1_r;
    logic signed [5:0]  e0_r, e1_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p0_r    <= '0; p1_r    <= '0;
            sf_m0_r <= '0; sf_m1_r <= '0;
            e0_r    <= '0; e1_r    <= '0;
        end else begin
            p0_r    <= p0_i;    p1_r    <= p1_i;
            sf_m0_r <= sf_m0_i; sf_m1_r <= sf_m1_i;
            e0_r    <= e0_i;    e1_r    <= e1_i;
        end
    end

    // 2x compact 13b signed x 8b unsigned -> 21b signed (exact, 0 truncation)
    logic signed [21:0] v0_full, v1_full;
    logic signed [20:0] v0, v1;
    assign v0_full = p0_r * $signed({1'b0, sf_m0_r});
    assign v1_full = p1_r * $signed({1'b0, sf_m1_r});
    assign v0      = v0_full[20:0];
    assign v1      = v1_full[20:0];

    // Zero-LZC Lossless 50-bit Combiner:
    //   5b exp diff d = |e0 - e1| <= 28 -> single 21b->49b left shift + single 22b upper adder
    logic               e0_ge_e1;
    logic signed [20:0] v_hi, v_lo;
    logic signed [5:0]  e_hi, e_lo;
    logic        [4:0]  exp_diff, sh_lo;
    logic signed [48:0] v_lo_sh;
    logic signed [21:0] upper_sum;
    logic signed [49:0] comb_next;
    logic signed [6:0]  exp_next;

    always_comb begin
        e0_ge_e1  = (e0_r >= e1_r);
        v_hi      = e0_ge_e1 ? v0   : v1;
        e_hi      = e0_ge_e1 ? e0_r : e1_r;
        v_lo      = e0_ge_e1 ? v1   : v0;
        e_lo      = e0_ge_e1 ? e1_r : e0_r;
        exp_diff  = 5'(e_hi - e_lo);
        sh_lo     = (exp_diff <= 5'd28) ? (5'd28 - exp_diff) : 5'd0;
        v_lo_sh   = $signed({{28{v_lo[20]}}, v_lo}) << sh_lo;
        // Low 28 bits pass straight through (0 adder gates); upper 22 bits use 1x 22b adder
        upper_sum = $signed({v_hi[20], v_hi}) + $signed({v_lo_sh[48], v_lo_sh[48:28]});
        comb_next = {upper_sum, v_lo_sh[27:0]};
        exp_next  = {e_hi[5], e_hi} - 7'sd28;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            comb_o <= '0;
            exp_o  <= '0;
        end else begin
            comb_o <= comb_next;
            exp_o  <= exp_next;
        end
    end
endmodule
