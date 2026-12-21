# =============================================================================
# Phase 5C: Post-Route Formal Equivalence Check (RTL vs 28-nm Post-Route Netlist)
# Tool: Synopsys Formality (`fm_shell U-2022.12-SP1`)
# Strictly NDA-clean: all paths injected via environment variables!
# =============================================================================

set_host_options -max_cores 16

set TAG         $env(DESIGN_TAG)
set TOP_MOD     $env(TOP_MOD)
set LIB_DB      $env(LIB_DB)
set DC_SVF      $env(DC_SVF)
set RTL_LIST    [split $env(RTL_FILES) " "]
set POSTROUTE_V $env(POSTROUTE_V)
set OUT_DIR     $env(OUT_DIR)

file mkdir $OUT_DIR

set synopsys_auto_setup true
set hdlin_error_on_mismatch_message false
set verification_clock_gate_hold_mode low

if {[file exists $DC_SVF]} {
    set_svf $DC_SVF
}

read_db -technology_library $LIB_DB

read_sverilog -r -libname WORK $RTL_LIST
set_top "r:/WORK/${TOP_MOD}"

read_verilog -i -libname WORK $POSTROUTE_V
set_top "i:/WORK/${TOP_MOD}"

match
report_matched_points   > "${OUT_DIR}/${TAG}_fm_matched.txt"
report_unmatched_points > "${OUT_DIR}/${TAG}_fm_unmatched.txt"

set ok [verify]
report_status          > "${OUT_DIR}/${TAG}_fm_status.txt"
report_passing_points  > "${OUT_DIR}/${TAG}_fm_passing.txt"
report_failing_points  > "${OUT_DIR}/${TAG}_fm_failing.txt"
report_aborted_points  > "${OUT_DIR}/${TAG}_fm_aborted.txt"

if {$ok} {
    puts "PHASE5C_FM_PASS: ${TAG} (Verification SUCCEEDED!)"
} else {
    puts "PHASE5C_FM_FAIL: ${TAG} (Check ${OUT_DIR}/${TAG}_fm_failing.txt)"
}
exit
