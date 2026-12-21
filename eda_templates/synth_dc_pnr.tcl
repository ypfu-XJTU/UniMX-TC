# =============================================================================
# Phase 5C: Clean 28-nm 0.9 V RVT DC Synthesis for Post-Route ICC2 P&R & Formality
#   - Strictly NDA-clean: library & ref-cell names injected via env vars!
#   - Auto-measures exact 1-GE (2-input NAND) cell area -> ge_28nm_um2.txt
#   - Eliminates Verilog `assign`/feedthroughs for clean ICC2 & Calibre LVS
#   - Preserves DPE/submodule hierarchy for clean CTS, Formality & die layout map
# =============================================================================

set LIB_28NM    $env(LIB_28NM)
set DESIGN_TAG  $env(DESIGN_TAG)
set TOP_MOD     $env(TOP_MOD)
set CLK_PORT    $env(CLK_PORT)
set CLK_NS      $env(CLK_NS)
set RTL_LIST    [split $env(RTL_FILES) " "]
set OUT_DIR     $env(OUT_DIR)
set GE_REF_CELL $env(GE_REF_CELL_28NM)
set GE_OUT_FILE $env(GE_OUT_FILE)

set target_library [list $LIB_28NM]
set link_library   [list "*" $LIB_28NM]
set_host_options -max_cores 16

file mkdir $OUT_DIR
define_design_lib WORK -path "${OUT_DIR}/work_dc_${DESIGN_TAG}"

# Enable Formality SVF guidance BEFORE analyze/elaborate
set_svf "${OUT_DIR}/${DESIGN_TAG}.svf"

analyze -format sverilog $RTL_LIST
elaborate $TOP_MOD
link
uniquify

# Auto-measure exact 1-GE (2-input NAND) cell area in um^2
set ge_cell [get_lib_cells -quiet "*/${GE_REF_CELL}"]
if {[sizeof_collection $ge_cell] > 0} {
    set ge_area [get_attribute [index_collection $ge_cell 0] area]
    puts "MEASURED_GE_28NM_UM2: ${ge_area} (${GE_REF_CELL})"
    set fp_ge [open $GE_OUT_FILE w]
    puts $fp_ge $ge_area
    close $fp_ge
} else {
    puts "WARN_GE_28NM: Reference cell ${GE_REF_CELL} not found!"
}

# Disable pessimistic synthetic top-level wireload (real parasitics come from ICC2 TLUPlus)
set auto_wire_load_selection false
set_wire_load_mode segmented

# Preserve top functional boundaries (keeps DPEs & 4 submodules identifiable in DEF layout!)
if {$TOP_MOD eq "dpe32_unimx"} {
    foreach sub {u_fabric u_stage1_int u_stage2_fp u_dgdn_acc} {
        set sc [get_cells -quiet $sub]
        if {[sizeof_collection $sc] > 0} { set_ungroup $sc false }
    }
} elseif {$TOP_MOD eq "unimx_tile_4x4"} {
    set dpes [get_cells -quiet -hierarchical -filter "ref_name =~ dpe32_unimx*"]
    if {[sizeof_collection $dpes] > 0} { set_ungroup $dpes false }
}

# Clean P&R timing constraints (5% uncertainty, 15% symmetric I/O delay)
create_clock -name clk -period $CLK_NS [get_ports $CLK_PORT]
set_clock_uncertainty [expr {$CLK_NS * 0.05}] [get_clocks clk]
set_input_delay  [expr {$CLK_NS * 0.15}] -clock clk [remove_from_collection [all_inputs] [get_ports $CLK_PORT]]
set_output_delay [expr {$CLK_NS * 0.15}] -clock clk [all_outputs]
set_max_transition [expr {$CLK_NS * 0.12}] [current_design]

# Clean netlist hygiene (zero `assign` / zero multi-port shorts)
set high_fanout_net_pin_capacitance 0.001
set_ideal_network [get_ports $CLK_PORT]
set verilogout_no_tri true
set_fix_multiple_port_nets -all -buffer_constants

set_clock_gating_style -sequential_cell latch -positive_edge_logic {integrated} -control_point before
compile_ultra -gate_clock

change_names -rules verilog -hierarchy
check_design > "${OUT_DIR}/${DESIGN_TAG}_dc_check.txt"
report_area -hierarchy > "${OUT_DIR}/${DESIGN_TAG}_dc_area.txt"
report_timing -max_paths 5 -delay_type max -nosplit > "${OUT_DIR}/${DESIGN_TAG}_dc_timing.txt"
report_clock_gating > "${OUT_DIR}/${DESIGN_TAG}_dc_clkgate.txt"

write -format verilog -hierarchy -output "${OUT_DIR}/${DESIGN_TAG}_syn.v"
write -format ddc     -hierarchy -output "${OUT_DIR}/${DESIGN_TAG}_syn.ddc"
write_sdc "${OUT_DIR}/${DESIGN_TAG}_syn.sdc"
set_svf -off

puts "PHASE5C_DC_SYN_DONE: ${DESIGN_TAG}"
exit
