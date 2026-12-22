// =============================================================================
// UniMX-TC 4x4 Tensor Core Tile (`unimx_tile_4x4`, 16x DPE-32)
// =============================================================================
// Pure Standard-Cell Sub-Byte & Asymmetric-Native Microscaling Tensor Core Tile:
//   - 4 Activation Broadcast Rows x 4 Weight Broadcast Columns = 16x dpe32_unimx
//   - Peak Throughput @ 500 MHz nominal RVT (2 OPs/MAC):
//       * MXFP4 / NVFP4         : 512 MACs/cyc (0.512 TOPS; 0.504 TOPS @ 493 MHz post-route)
//       * MXFP6 / MXFP8 / W4A8  : 256 MACs/cyc (0.256 TOPS; 0.252 TOPS @ 493 MHz post-route)
//   - 32 Interleaved FP32 Output Accumulator Channels (16 DPEs x C0/C1)
//   - Clean Packed 1D Top-Level Bus Ports (ICC2 / StarRC / Formality / Calibre LVS
//     friendly — zero escaped 2D array bus pins!)
//   - Optional Registered Broadcast Input Boundary (`REG_IO=1` default for ASIC
//     macro P&R timing closure; latency = 6 cycles with REG_IO=1, II = 1)
// =============================================================================
module unimx_tile_4x4
    import unimx_pkg::*;
#(
    parameter int FRAC_BITS       = 30,
    parameter int HEADROOM_BITS   = 9,
    parameter bit USE_RTO         = 1'b1,
    parameter bit ENABLE_DUAL_ISO = 1'b1,
    parameter bit REG_IO          = 1'b1
) (
    input  logic             clk,
    input  logic             rst_n,

    // Shared Tile Control
    input  logic             valid_i,
    input  logic [3:0]       mode_i,
    input  logic             ch_sel_i,
    input  logic             acc_clear_i,
    input  logic             finalize_i,

    // 4 Weight Broadcast Columns (packed 1D: col c occupies [c*W +: W])
    input  logic [4*128-1:0] w_col_flat_i,
    input  logic [4*8-1:0]   sw0_col_flat_i,
    input  logic [4*7-1:0]   sw1_col_flat_i,

    // 4 Activation Broadcast Rows (packed 1D: row r occupies [r*W +: W])
    input  logic [4*128-1:0] a_row_flat_i,
    input  logic [4*8-1:0]   sa0_row_flat_i,
    input  logic [4*7-1:0]   sa1_row_flat_i,

    // 16 Finalized FP32 Outputs (row-major idx = r*4 + c, [idx*32 +: 32])
    output logic             out_valid_o,
    output logic             out_ch_o,
    output logic [16*32-1:0] out_fp32_flat_o
);

    // -------------------------------------------------------------------------
    // Broadcast Input Register Stage (Clean Macro Boundary for ICC2 P&R)
    // -------------------------------------------------------------------------
    logic             valid_b;
    logic [3:0]       mode_b;
    logic             ch_sel_b;
    logic             acc_clear_b;
    logic             finalize_b;
    logic [4*128-1:0] w_col_b;
    logic [4*8-1:0]   sw0_col_b;
    logic [4*7-1:0]   sw1_col_b;
    logic [4*128-1:0] a_row_b;
    logic [4*8-1:0]   sa0_row_b;
    logic [4*7-1:0]   sa1_row_b;

    generate
        if (REG_IO) begin : g_reg_io
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    valid_b     <= 1'b0;
                    mode_b      <= 4'd0;
                    ch_sel_b    <= 1'b0;
                    acc_clear_b <= 1'b0;
                    finalize_b  <= 1'b0;
                    w_col_b     <= '0;
                    sw0_col_b   <= '0;
                    sw1_col_b   <= '0;
                    a_row_b     <= '0;
                    sa0_row_b   <= '0;
                    sa1_row_b   <= '0;
                end else begin
                    valid_b     <= valid_i;
                    ch_sel_b    <= ch_sel_i;
                    acc_clear_b <= acc_clear_i;
                    finalize_b  <= finalize_i;
                    if (valid_i) begin
                        mode_b    <= mode_i;
                        w_col_b   <= w_col_flat_i;
                        sw0_col_b <= sw0_col_flat_i;
                        sw1_col_b <= sw1_col_flat_i;
                        a_row_b   <= a_row_flat_i;
                        sa0_row_b <= sa0_row_flat_i;
                        sa1_row_b <= sa1_row_flat_i;
                    end
                end
            end
        end else begin : g_bypass_io
            assign valid_b     = valid_i;
            assign mode_b      = mode_i;
            assign ch_sel_b    = ch_sel_i;
            assign acc_clear_b = acc_clear_i;
            assign finalize_b  = finalize_i;
            assign w_col_b     = w_col_flat_i;
            assign sw0_col_b   = sw0_col_flat_i;
            assign sw1_col_b   = sw1_col_flat_i;
            assign a_row_b     = a_row_flat_i;
            assign sa0_row_b   = sa0_row_flat_i;
            assign sa1_row_b   = sa1_row_flat_i;
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 4x4 Array of UniMX-TC DPE-32 Cores (16x DPE-32)
    // -------------------------------------------------------------------------
    logic [15:0] dpe_out_valid;
    logic [15:0] dpe_out_ch;

    genvar r, c;
    generate
        for (r = 0; r < 4; r++) begin : g_row
            for (c = 0; c < 4; c++) begin : g_col
                localparam int IDX = r * 4 + c;
                dpe32_unimx #(
                    .FRAC_BITS       (FRAC_BITS),
                    .HEADROOM_BITS   (HEADROOM_BITS),
                    .USE_RTO         (USE_RTO),
                    .ENABLE_DUAL_ISO (ENABLE_DUAL_ISO),
                    .NV_NAIVE_LZC    (1'b0)
                ) u_dpe (
                    .clk         (clk),
                    .rst_n       (rst_n),
                    .valid_i     (valid_b),
                    .mode_i      (mode_b),
                    .ch_sel_i    (ch_sel_b),
                    .acc_clear_i (acc_clear_b),
                    .finalize_i  (finalize_b),
                    .w_vec_i     (w_col_b   [c*128 +: 128]),
                    .a_vec_i     (a_row_b   [r*128 +: 128]),
                    .sw0_i       (sw0_col_b [c*8   +: 8]),
                    .sa0_i       (sa0_row_b [r*8   +: 8]),
                    .sw1_i       (sw1_col_b [c*7   +: 7]),
                    .sa1_i       (sa1_row_b [r*7   +: 7]),
                    .out_valid_o (dpe_out_valid[IDX]),
                    .out_ch_o    (dpe_out_ch[IDX]),
                    .out_fp32_o  (out_fp32_flat_o[IDX*32 +: 32])
                );
            end
        end
    endgenerate

    // All 16 DPEs operate in lockstep; drive tile valid/ch from PE(0,0)
    assign out_valid_o = dpe_out_valid[0];
    assign out_ch_o    = dpe_out_ch[0];

endmodule
