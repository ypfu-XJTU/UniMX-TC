// =============================================================================
// Glitch-Free Integrated Clock Gating (ICG) Cell
// Follows XJTU EDA Playbook Pitfall 3:
//   Uses synthesizable negative-level-sensitive always_latch + AND gate so
//   Synopsys DC `compile_ultra -gate_clock` maps cleanly to the native 28nm/40nm
//   ICG library cell while preserving 100% RTL-to-Gate hierarchy isomorphism
//   for >98% `read_saif` annotation coverage.
// =============================================================================
module icg_cell (
    input  logic clk_i,
    input  logic en_i,
    input  logic te_i,
    output logic clk_o
);
    logic en_lat;

    always_latch begin
        if (!clk_i) begin
            en_lat = en_i | te_i;
        end
    end

    assign clk_o = clk_i & en_lat;
endmodule
