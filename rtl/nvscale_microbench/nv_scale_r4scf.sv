// =============================================================================
// Micro-Benchmark B (Abandoned v1.0 R4-SCF Alternative):
//   Radix-4 Booth Decomposition of 2x (13x8) into 8 Signed Partial Products
//   Feeding 8 Wide Shifters + 8-Input 50-bit Adder Tree
// =============================================================================
module nv_scale_r4scf (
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

    // Radix-4 digit decomposition of unsigned 8-bit sf_m into 4 digits in {0,1,2,3}
    // -> 8 partial products of 15b signed, each shifted into the 50-bit alignment bus
    logic               e0_ge_e1;
    logic signed [5:0]  e_hi;
    logic        [4:0]  d0, d1;
    logic signed [14:0] pp [0:7];
    logic        [5:0]  sh [0:7];
    logic signed [49:0] aligned [0:7];
    logic signed [49:0] comb_next;
    logic signed [6:0]  exp_next;

    function automatic logic signed [14:0] mul_2b_digit(
        input logic signed [12:0] p,
        input logic        [1:0]  dig
    );
        logic signed [14:0] p_ext;
        p_ext = {{2{p[12]}}, p};
        unique case (dig)
            2'd0: mul_2b_digit = 15'sd0;
            2'd1: mul_2b_digit = p_ext;
            2'd2: mul_2b_digit = p_ext <<< 1;
            2'd3: mul_2b_digit = (p_ext <<< 1) + p_ext;
        endcase
    endfunction

    always_comb begin
        e0_ge_e1 = (e0_r >= e1_r);
        e_hi     = e0_ge_e1 ? e0_r : e1_r;
        d0       = 5'(e_hi - e0_r);
        d1       = 5'(e_hi - e1_r);

        for (int k = 0; k < 4; k++) begin
            pp[k]     = mul_2b_digit(p0_r, sf_m0_r[2*k +: 2]);
            sh[k]     = 6'(28 - d0 + 2*k);
            pp[4 + k] = mul_2b_digit(p1_r, sf_m1_r[2*k +: 2]);
            sh[4 + k] = 6'(28 - d1 + 2*k);
        end

        comb_next = 50'sd0;
        for (int j = 0; j < 8; j++) begin
            aligned[j] = $signed({{35{pp[j][14]}}, pp[j]}) <<< sh[j];
            comb_next  = comb_next + aligned[j];
        end
        exp_next = {e_hi[5], e_hi} - 7'sd28;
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
