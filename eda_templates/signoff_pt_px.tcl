# =============================================================================
# Phase 5C: Commercial 28-nm Post-Route Sign-Off PrimeTime STA & PrimeTime PX
# Tool: Synopsys PrimeTime (`pt_shell T-2022.03`)
# Strictly NDA-clean: all library/SPEF/SAIF paths injected via env vars!
# Supports Multi-Voltage Sign-Off (0.9 V Nominal + 0.8 V / SSG 0.72 V Iso-MFSA)
# without overwriting reports across corners (`${TAG}_pt_${CORNER}_power_*.txt`).
# =============================================================================

set_host_options -max_cores 16

set TAG        $env(DESIGN_TAG)
set TOP_MOD    $env(TOP_MOD)
set CLK_PORT   $env(CLK_PORT)
set CLK_NS     $env(CLK_NS)
set CORNER     $env(CORNER_TAG)
set LIB_DB     $env(LIB_DB)
set NETLIST_V  $env(NETLIST_V)
set SPEF_FILE  $env(SPEF_FILE)
set OUT_DIR    $env(OUT_DIR)
set SAIF_INST  ""
set SAIF_SPECS {}
if {[info exists env(SAIF_INST)]}  { set SAIF_INST  $env(SAIF_INST) }
if {[info exists env(SAIF_SPECS)] && $env(SAIF_SPECS) ne ""} {
    set SAIF_SPECS [split $env(SAIF_SPECS) " "]
}

file mkdir $OUT_DIR

set power_enable_analysis true
set power_analysis_mode averaged
set power_clock_network_include_register_clock_power true
set power_report_leakage_breakdowns true

set target_library [list $LIB_DB]
set link_library   [list "*" $LIB_DB]

read_verilog $NETLIST_V
current_design $TOP_MOD
link_design

# Read post-route TLUPlus SPEF parasitics
read_parasitics -format spef -verbose $SPEF_FILE

# True post-route propagated clock STA constraints
create_clock -name clk -period $CLK_NS [get_ports $CLK_PORT]
set_propagated_clock [get_clocks clk]
set_clock_uncertainty -setup [expr {$CLK_NS * 0.05}] [get_clocks clk]
set_clock_uncertainty -hold  0.08 [get_clocks clk]
set_input_delay  [expr {$CLK_NS * 0.15}] -clock clk [remove_from_collection [all_inputs] [get_ports $CLK_PORT]]
set_output_delay [expr {$CLK_NS * 0.15}] -clock clk [all_outputs]

update_timing -full

report_annotated_parasitics > "${OUT_DIR}/${TAG}_pt_${CORNER}_parasitics.txt"
report_global_timing        > "${OUT_DIR}/${TAG}_pt_${CORNER}_global_timing.txt"
report_timing -delay_type max -max_paths 10 -slack_lesser_than 100.0 -nosplit > "${OUT_DIR}/${TAG}_pt_${CORNER}_setup.txt"
report_timing -delay_type min -max_paths 10 -slack_lesser_than 100.0 -nosplit > "${OUT_DIR}/${TAG}_pt_${CORNER}_hold.txt"
report_clock -skew          > "${OUT_DIR}/${TAG}_pt_${CORNER}_clock.txt"

# PrimeTime PX Multi-Mode Real Qwen2.5-7B Gate-Level SAIF Power Sign-Off
foreach spec $SAIF_SPECS {
    if {$spec eq ""} { continue }
    set parts [split $spec ":"]
    set mname [lindex $parts 0]
    set sfile [lindex $parts 1]
    if {![file exists $sfile]} {
        puts "WARN_PT_MISSING_SAIF: ${TAG} corner=${CORNER} mode=${mname} file=${sfile}"
        continue
    }
    reset_switching_activity
    read_saif $sfile -strip_path $SAIF_INST
    update_power
    report_switching_activity > "${OUT_DIR}/${TAG}_pt_${CORNER}_saif_${mname}.txt"
    report_power              > "${OUT_DIR}/${TAG}_pt_${CORNER}_power_${mname}.txt"
    report_power -hierarchy   > "${OUT_DIR}/${TAG}_pt_${CORNER}_power_hier_${mname}.txt"
}

puts "PHASE5C_PT_DONE: ${TAG} (${CORNER})"
exit
