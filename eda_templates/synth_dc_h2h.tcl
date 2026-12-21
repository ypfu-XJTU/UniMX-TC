# =============================================================================
# Phase 3 Iso-Library / Iso-Corner 28nm CMOS Synthesis Script (Synopsys DC)
# Technology-agnostic synthesis template (supply target .db via $env(LIB_28NM)).
#   - NDA-clean: commercial 28-nm .db path injected strictly via $env(LIB_28NM)
#   - High-fanout & ICG clock-network hygiene: high_fanout_net_pin_capacitance 0.001 +
#     symmetric post-compile set_ideal_network on root clk AND ALL leaf ICG
#     outputs (is_hierarchical==false && is_integrated_clock_gating_cell==true)
#   - Parameterized elaboration note: NO `current_design` after `elaborate -parameters`; no `-design`
#   - Single-session SAIF mapping flow: single-session `saif_map -start` -> `compile_ultra`
#     -> per-mode `reset_switching_activity` + `read_saif -auto_map_names` +
#        plain `report_power` + `report_power -hierarchy` + `report_saif -hier`
#        (exact T-2022.03-SP2 sequence, ALL BEFORE change_names!)
# =============================================================================

if {![info exists env(LIB_28NM)] || $env(LIB_28NM) eq ""} {
    puts "ERROR: LIB_28NM environment variable must point to target 28nm .db"
    exit 1
}
set LIB_28NM $env(LIB_28NM)
set target_library [list $LIB_28NM]
set link_library   [list "*" $LIB_28NM]
set_host_options -max_cores 16

set DESIGN_TAG  $env(DESIGN_TAG)
set TOP_MOD     $env(TOP_MOD)
set CLK_PORT    $env(CLK_PORT)
set CLK_NS      $env(CLK_NS)
set RETIME      $env(RETIME)
set RTL_LIST    [split $env(RTL_FILES) " "]
set RPT_DIR     $env(RPT_DIR)
set SAIF_INST   $env(SAIF_INST)
set SAIF_SPECS  [split $env(SAIF_SPECS) " "]

set INC_DIR ""
if {[info exists env(INC_DIR)]} { set INC_DIR $env(INC_DIR) }
set DC_DEFINES ""
if {[info exists env(DC_DEFINES)]} { set DC_DEFINES $env(DC_DEFINES) }
set ELAB_PARAMS ""
if {[info exists env(ELAB_PARAMS)]} { set ELAB_PARAMS $env(ELAB_PARAMS) }

if {$INC_DIR ne ""} {
    set search_path [concat $search_path [split $INC_DIR " "]]
}

file mkdir $RPT_DIR
define_design_lib WORK -path "${RPT_DIR}/work_${DESIGN_TAG}"

# SAIF mapping: start saif_map BEFORE analyze/elaborate in the same DC session
saif_map -start

if {$DC_DEFINES ne ""} {
    analyze -format sverilog -define [split $DC_DEFINES " "] $RTL_LIST
} else {
    analyze -format sverilog $RTL_LIST
}

# Parameterized elaboration note: never call `current_design $TOP_MOD` after `elaborate -parameters`
if {$ELAB_PARAMS ne ""} {
    elaborate $TOP_MOD -parameters $ELAB_PARAMS
} else {
    elaborate $TOP_MOD
}

link
check_design > "${RPT_DIR}/${DESIGN_TAG}_check.txt"

# Preserve UniMX-TC top 4 submodule boundaries for exact Table 3/4 breakdown (RETIME=0)
if {$RETIME == 0 && $DESIGN_TAG eq "unimx_dpe32"} {
    foreach sub {u_fabric u_stage1_int u_stage2_fp u_dgdn_acc} {
        set sc [get_cells -quiet $sub]
        if {[sizeof_collection $sc] > 0} {
            set_ungroup $sc false
        }
    }
}

# Unified iso-corner timing constraints across all compared architectures
create_clock -name clk -period $CLK_NS [get_ports $CLK_PORT]
set_clock_uncertainty 0.05 [get_clocks clk]
set_input_delay  [expr {$CLK_NS * 0.15}] -clock clk [remove_from_collection [all_inputs] [get_ports $CLK_PORT]]
set_output_delay [expr {$CLK_NS * 0.15}] -clock clk [all_outputs]

# Ideal root clock & low high-fanout cap for fair pre-CTS power comparison
set high_fanout_net_pin_capacitance 0.001
set_ideal_network [get_ports $CLK_PORT]

# Uniform integrated latch-based clock gating across all compared designs
set_clock_gating_style -sequential_cell latch -positive_edge_logic {integrated} -control_point before

if {$RETIME == 1} {
    set_optimize_registers true
    compile_ultra -gate_clock -retime
} else {
    compile_ultra -gate_clock
}

# Symmetric ICG clock handling: Post-compile symmetric ideal clock network on ALL leaf ICG outputs
set leaf_icg [get_cells -quiet -hierarchical -filter "is_hierarchical == false && (is_integrated_clock_gating_cell == true || full_name =~ *clk_gate* || full_name =~ *u_icg*)"]
if {[sizeof_collection $leaf_icg] > 0} {
    set leaf_icg_out [get_pins -quiet -of_objects $leaf_icg -filter "direction == out"]
    if {[sizeof_collection $leaf_icg_out] > 0} {
        set_ideal_network $leaf_icg_out
        puts "INFO_IDEAL_ICG(${DESIGN_TAG}): set_ideal_network on [sizeof_collection $leaf_icg_out] leaf ICG output pins"
    }
}

# Area, Timing, QoR, and Clock-Gating Reports
report_area -hierarchy > "${RPT_DIR}/${DESIGN_TAG}_area.txt"
report_timing -max_paths 10 -delay_type max -nosplit > "${RPT_DIR}/${DESIGN_TAG}_timing.txt"
report_qor > "${RPT_DIR}/${DESIGN_TAG}_qor.txt"
report_clock_gating > "${RPT_DIR}/${DESIGN_TAG}_clk_gating.txt"

# Multi-Mode SAIF-Driven Power Evaluation (MUST run BEFORE change_names!)
# Exact production-proven DC T-2022.03-SP2 flow:
#   reset_switching_activity -> read_saif -> report_power -> report_power -hier -> report_saif -hier
foreach spec $SAIF_SPECS {
    if {$spec eq ""} { continue }
    set parts [split $spec ":"]
    set mname [lindex $parts 0]
    set sfile [lindex $parts 1]
    if {![file exists $sfile]} {
        puts "WARN_MISSING_SAIF: ${DESIGN_TAG} mode=${mname} file=${sfile}"
        continue
    }
    reset_switching_activity
    set ok_saif [read_saif -auto_map_names -input $sfile -instance_name $SAIF_INST -verbose]
    if {!$ok_saif} {
        puts "WARN_READ_SAIF_FAIL: ${DESIGN_TAG} mode=${mname} file=${sfile}"
    }
    # Pitfall 5: plain `report_power` for reliable mW/uW parsing + `-hierarchy` breakdown
    report_power > "${RPT_DIR}/${DESIGN_TAG}_power_${mname}.txt"
    report_power -hierarchy > "${RPT_DIR}/${DESIGN_TAG}_power_hier_${mname}.txt"
    # Run report_saif -hier AFTER report_power so post-propagation coverage is logged
    report_saif -hier > "${RPT_DIR}/${DESIGN_TAG}_saif_${mname}.txt"
}

# Save synthesized gate-level netlist for UniMX-TC AFTER SAIF power reporting
if {$DESIGN_TAG eq "unimx_dpe32"} {
    change_names -rules verilog -hierarchy
    write -format verilog -hierarchy -output "${RPT_DIR}/${DESIGN_TAG}_28nm_netlist.v"
    write -format ddc -hierarchy -output "${RPT_DIR}/${DESIGN_TAG}_28nm.ddc"
}

puts "PHASE3_DC_DONE: ${DESIGN_TAG}"
exit
