# =============================================================================
# Phase 5C: Commercial 28-nm (0.9 V RVT) Full Post-Route P&R Flow
# Tool: Synopsys IC Compiler II (`icc2_shell T-2022.03`)
# Strictly NDA-clean: all PDK/library paths & cell names injected via env vars!
#
# Aligned 8-Metal Physical Stack:
#   - Signal routing : M1..M6 (official 7T V H V H V H, max_routing_layer = M6)
#   - Dedicated PG   : TM1 (vertical, lower) & TM2 (horizontal, upper)
#   - Std-cell rails : M2 (0.05 um, matching library's built-in M1+V1+M2 PG pins
#                      -> ZERO external V1 collisions!) stitched strictly to vertical TM1
#   - Multi-Corner MCMM:
#       * sc_tt0p9  : TT  0.90 V,  25 C, TYP RC  @ CLK_NS_TT [Setup/Hold/Power]
#       * sc_ssg0p81: SSG 0.81 V, 125 C, RCMAX   @ CLK_NS_SS [Worst-Case Setup]
#       * sc_ffg0p99: FFG 0.99 V, -40 C, RCMIN   @ CLK_NS_TT [Worst-Case Hold]
#   - Mandatory 30-second Fail-Fast PG Gate (`PG_ONLY=1` supported!)
# =============================================================================

set_host_options -max_cores 16

set TAG          $env(DESIGN_TAG)
set TOP_MOD      $env(TOP_MOD)
set CLK_PORT     $env(CLK_PORT)
set CLK_NS_TT    $env(CLK_NS_TT)
set CLK_NS_SS    $env(CLK_NS_SS)
set CORE_UTIL    $env(CORE_UTIL)
set SYN_V        $env(SYN_V)
set TF_FILE      $env(TF_28NM)
set NDM_LIB      $env(NDM_28NM)
set TLUP_TYP     $env(TLUP_TYP_28NM)
set TLUP_MAX     $env(TLUP_MAX_28NM)
set TLUP_MIN     $env(TLUP_MIN_28NM)
set TLUP_MAP     $env(TLUP_MAP_28NM)
set GDS_OUT_MAP  $env(GDS_MAP_28NM)
set STDCELL_GDS  $env(STDCELL_GDS_28NM)
set WELLTAP_CELL $env(WELLTAP_CELL_28NM)
set FILLER_LIST  [split $env(FILLER_CELLS_28NM) " "]
set OUT_DIR      $env(OUT_DIR)
set WORK_LIB     "${OUT_DIR}/${TAG}_icc2.nlib"

set PG_ONLY 0
if {[info exists env(PG_ONLY)] && $env(PG_ONLY) eq "1"} {
    set PG_ONLY 1
}
set DO_RESUME 0
if {!$PG_ONLY && [info exists env(RESUME_ICC2)] && $env(RESUME_ICC2) eq "1" && [file exists $WORK_LIB]} {
    set DO_RESUME 1
}
set POLISH_DRC 0
if {[info exists env(POLISH_DRC)] && $env(POLISH_DRC) eq "1"} {
    set POLISH_DRC 1
}
set REFILL_ONLY 0
if {[info exists env(REFILL_ONLY)] && $env(REFILL_ONLY) eq "1"} {
    set REFILL_ONLY 1
}

file mkdir $OUT_DIR

if {$DO_RESUME} {
    puts "INFO_ICC2: RESUME_ICC2=1 (POLISH_DRC=${POLISH_DRC}, REFILL_ONLY=${REFILL_ONLY}) -> Opening saved block from ${WORK_LIB}!"
    open_lib $WORK_LIB
    if {$REFILL_ONLY} {
        if {[catch { open_block "${TOP_MOD}_routed" }]} {
            open_block "${TOP_MOD}_final"
        }
    } else {
        open_block "${TOP_MOD}_final"
    }
    link_block
    if {$REFILL_ONLY} {
        puts "INFO_ICC2: Running REFILL_ONLY (insert fillers -> connect_pg_net FIRST -> remove violating fillers -> incremental route)..."
        set old_fills [get_cells -quiet -hierarchical -filter "ref_name =~ ${FILLER_PREFIX}*"]
        if {[sizeof_collection $old_fills] > 0} {
            remove_cells $old_fills
        }
        set avail_fillers {}
        foreach fc $FILLER_LIST {
            set fobj [get_lib_cells -quiet "*/${fc}"]
            if {[sizeof_collection $fobj] > 0} {
                lappend avail_fillers [get_attribute $fobj full_name]
            }
        }
        if {[llength $avail_fillers] > 0} {
            create_stdcell_fillers -lib_cells $avail_fillers
            puts "INFO_ICC2: Inserted stdcell fillers: $avail_fillers (count=[sizeof_collection [get_cells -quiet -hierarchical -filter {ref_name =~ ${FILLER_PREFIX}*}]])"
        }
        # CRITICAL: connect_pg_net MUST precede remove_stdcell_fillers_with_violation!
        connect_pg_net -net VDD [get_pins -quiet -hierarchical "*/VDD"]
        connect_pg_net -net VSS [get_pins -quiet -hierarchical "*/VSS"]
        connect_pg_net -net VDD [get_pins -quiet -hierarchical "*/VNW"]
        connect_pg_net -net VSS [get_pins -quiet -hierarchical "*/VPW"]
        connect_pg_net -automatic
        catch { route_eco -reuse_existing_global_route true }
        catch { route_detail -incremental true -max_number_iterations 25 }
        catch { remove_stdcell_fillers_with_violation }
        puts "INFO_ICC2: Surviving stdcell fillers = [sizeof_collection [get_cells -quiet -hierarchical -filter {ref_name =~ ${FILLER_PREFIX}*}]]"
        save_block -force -as "${TOP_MOD}_final"
    } elseif {$POLISH_DRC} {
        puts "INFO_ICC2: Running full DRC/short polish (unlock fillers -> route_opt -> 40 detail-route iters -> re-fill)..."
        set old_fills [get_cells -quiet -hierarchical -filter "ref_name =~ ${FILLER_PREFIX}*"]
        if {[sizeof_collection $old_fills] > 0} {
            puts "INFO_ICC2: Removing [sizeof_collection $old_fills] fillers prior to DRC polish..."
            remove_cells $old_fills
        }
        catch { route_opt }
        if {[catch { route_detail -incremental true -max_number_iterations 40 } err]} {
            puts "WARN_ICC2: polish route_detail fallback: $err"
            catch { route_detail -incremental true }
        }
        set avail_fillers {}
        foreach fc $FILLER_LIST {
            set fobj [get_lib_cells -quiet "*/${fc}"]
            if {[sizeof_collection $fobj] > 0} {
                lappend avail_fillers [get_attribute $fobj full_name]
            }
        }
        if {[llength $avail_fillers] > 0} {
            catch { create_stdcell_fillers -lib_cells $avail_fillers }
        }
        # CRITICAL: connect_pg_net MUST precede remove_stdcell_fillers_with_violation!
        connect_pg_net -net VDD [get_pins -quiet -hierarchical "*/VDD"]
        connect_pg_net -net VSS [get_pins -quiet -hierarchical "*/VSS"]
        connect_pg_net -net VDD [get_pins -quiet -hierarchical "*/VNW"]
        connect_pg_net -net VSS [get_pins -quiet -hierarchical "*/VPW"]
        connect_pg_net -automatic
        catch { route_detail -incremental true -max_number_iterations 25 }
        catch { remove_stdcell_fillers_with_violation }
        save_block -force -as "${TOP_MOD}_final"
    }
} else {
if {[file exists $WORK_LIB]} { file delete -force $WORK_LIB }

# -----------------------------------------------------------------------------
# 1. Create Design Library & Read Synthesized Netlist
# -----------------------------------------------------------------------------
create_lib $WORK_LIB -technology $TF_FILE -ref_libs [list $NDM_LIB]
read_verilog -top $TOP_MOD $SYN_V
current_block $TOP_MOD
link_block

# Enforce official 28-nm 7-Track routing directions across M1..M6 & TM1/TM2:
#   - 7T cell height = 0.70 um = 7 x 0.10 um horizontal M2 tracks (y=0.00/0.70
#     are horizontal M2 VDD/VSS rails -> 6 unobstructed horizontal M2 signal tracks!)
#   - M1=V, M2=H, M3=V, M4=H, M5=V, M6=H (max_routing_layer = M6)
#   - Dedicated thick PG metals: TM1 = VERTICAL (lower), TM2 = HORIZONTAL (upper)
set m_layers     {M1 M2 M3 M4 M5 M6 TM1 TM2}
set default_dirs {vertical horizontal vertical horizontal vertical horizontal vertical horizontal}
set default_offs {0.05 0.00 0.05 0.05 0.05 0.05 0.40 0.40}
for {set i 0} {$i < [llength $m_layers]} {incr i} {
    set ml [lindex $m_layers $i]
    set lobj [get_layers -quiet $ml]
    if {[sizeof_collection $lobj] > 0} {
        set_attribute $lobj routing_direction [lindex $default_dirs $i]
        catch { set_attribute $lobj track_offset [lindex $default_offs $i] }
    }
}
set tm1_dir [get_attribute [get_layers TM1] routing_direction]
set tm2_dir [get_attribute [get_layers TM2] routing_direction]
if {$tm1_dir eq "horizontal"} {
    set PG_H_LAYER TM1
    set PG_V_LAYER TM2
} else {
    set PG_H_LAYER TM2
    set PG_V_LAYER TM1
}
puts "INFO_ICC2: Metal directions TM1=${tm1_dir}, TM2=${tm2_dir} -> PG_H=${PG_H_LAYER}, PG_V=${PG_V_LAYER}"

# Restrict signal routing to M1..M6 (reserves thick TM1/TM2 strictly for PG ring & mesh)
set_ignored_layers -min_routing_layer M1 -max_routing_layer M6

# -----------------------------------------------------------------------------
# 2. Floorplan & Logical PG Supply Nets (BEFORE MCMM set_voltage!)
# -----------------------------------------------------------------------------
initialize_floorplan \
    -core_utilization $CORE_UTIL \
    -side_ratio {1 1} \
    -core_offset {12 12 12 12} \
    -coincident_boundary true

# Log initialized official 28-nm 7T wire-track grid (created cleanly by initialize_floorplan from routing_direction + track_offset!)
catch { report_tracks > "${OUT_DIR}/${TAG}_icc2_tracks.txt" }
puts "INFO_ICC2: Initialized official 28-nm 7T wire-track grid (M1=V/0.05, M2=H/0.00, ..., TM1=V/0.40, TM2=H/0.40)."

create_net -power VDD
create_net -ground VSS
if {[sizeof_collection [get_ports -quiet VDD]] == 0} {
    if {[catch { create_port -direction inout -port_type power VDD }]} {
        create_port -direction inout VDD
    }
}
if {[sizeof_collection [get_ports -quiet VSS]] == 0} {
    if {[catch { create_port -direction inout -port_type ground VSS }]} {
        create_port -direction inout VSS
    }
}
connect_net -net VDD [get_ports VDD]
connect_net -net VSS [get_ports VSS]

connect_pg_net -net VDD [get_pins -quiet -hierarchical "*/VDD"]
connect_pg_net -net VSS [get_pins -quiet -hierarchical "*/VSS"]
connect_pg_net -net VDD [get_pins -quiet -hierarchical "*/VNW"]
connect_pg_net -net VSS [get_pins -quiet -hierarchical "*/VPW"]
connect_pg_net -automatic

# -----------------------------------------------------------------------------
# 3. Multi-Corner Parasitic Models (TLUPlus) & 3-Corner MCMM Setup (0.9 V Nominal)
# -----------------------------------------------------------------------------
read_parasitic_tech -tlup $TLUP_TYP -layermap $TLUP_MAP -name rc_typ
read_parasitic_tech -tlup $TLUP_MAX -layermap $TLUP_MAP -name rc_max
read_parasitic_tech -tlup $TLUP_MIN -layermap $TLUP_MAP -name rc_min

remove_scenarios -all
remove_modes -all
remove_corners -all

create_mode m_func_tt
create_mode m_func_ss

create_corner c_tt0p9
create_corner c_ssg0p81
create_corner c_ffg0p99

set_parasitic_parameters -corners c_tt0p9   -early_spec rc_typ -late_spec rc_typ
set_voltage 0.90 -object_list VDD -corners c_tt0p9
set_voltage 0.00 -object_list VSS -corners c_tt0p9
set_temperature 25 -corners c_tt0p9

set_parasitic_parameters -corners c_ssg0p81 -early_spec rc_max -late_spec rc_max
set_voltage 0.81 -object_list VDD -corners c_ssg0p81
set_voltage 0.00 -object_list VSS -corners c_ssg0p81
set_temperature 125 -corners c_ssg0p81

set_parasitic_parameters -corners c_ffg0p99 -early_spec rc_min -late_spec rc_min
set_voltage 0.99 -object_list VDD -corners c_ffg0p99
set_voltage 0.00 -object_list VSS -corners c_ffg0p99
set_temperature -40 -corners c_ffg0p99

create_scenario -name sc_tt0p9   -mode m_func_tt -corner c_tt0p9
create_scenario -name sc_ssg0p81 -mode m_func_ss -corner c_ssg0p81
create_scenario -name sc_ffg0p99 -mode m_func_tt -corner c_ffg0p99

# Hold guardband: 0.22 ns in ICC2 vs 0.08 ns in PrimeTime -> +140 ps post-route margin (closes 16-core FFG Hold MET!)
current_scenario sc_tt0p9
create_clock -name clk -period $CLK_NS_TT [get_ports $CLK_PORT]
set_clock_uncertainty -setup [expr {$CLK_NS_TT * 0.05}] [get_clocks clk]
set_clock_uncertainty -hold  0.22 [get_clocks clk]
set_input_delay  [expr {$CLK_NS_TT * 0.15}] -clock clk [remove_from_collection [all_inputs] [get_ports [list $CLK_PORT VDD VSS]]]
set_output_delay [expr {$CLK_NS_TT * 0.15}] -clock clk [remove_from_collection [all_outputs] [get_ports {VDD VSS}]]
set_max_transition [expr {$CLK_NS_TT * 0.15}] [current_design]

current_scenario sc_ssg0p81
create_clock -name clk -period $CLK_NS_SS [get_ports $CLK_PORT]
set_clock_uncertainty -setup [expr {$CLK_NS_SS * 0.05}] [get_clocks clk]
set_clock_uncertainty -hold  0.22 [get_clocks clk]
set_input_delay  [expr {$CLK_NS_SS * 0.15}] -clock clk [remove_from_collection [all_inputs] [get_ports [list $CLK_PORT VDD VSS]]]
set_output_delay [expr {$CLK_NS_SS * 0.15}] -clock clk [remove_from_collection [all_outputs] [get_ports {VDD VSS}]]
set_max_transition [expr {$CLK_NS_SS * 0.15}] [current_design]

set_scenario_status sc_tt0p9   -active true -setup true  -hold true  -max_transition true  -max_capacitance true  -dynamic_power true  -leakage_power true
set_scenario_status sc_ssg0p81 -active true -setup true  -hold false -max_transition true  -max_capacitance true  -dynamic_power false -leakage_power false
set_scenario_status sc_ffg0p99 -active true -setup false -hold true  -max_transition false -max_capacitance false -dynamic_power false -leakage_power false

current_scenario sc_tt0p9
report_pvt > "${OUT_DIR}/${TAG}_icc2_pvt.txt"

# -----------------------------------------------------------------------------
# 4. Signal Pin Placement, Well-Taps & Two-Step Zero-DRC PG Network
# -----------------------------------------------------------------------------
set_block_pin_constraints -self -allowed_layers {M3 M4 M5 M6}
place_pins -ports [remove_from_collection [get_ports *] [get_ports {VDD VSS}]]

# Insert staggered well-tap cells across core rows (20 um latch-up rule)
set wt_lib [get_lib_cells -quiet "*/${WELLTAP_CELL}"]
if {[sizeof_collection $wt_lib] > 0} {
    if {[catch { create_tap_cells -lib_cell $wt_lib -distance 20 -pattern stagger } err]} {
        puts "WARN_ICC2: create_tap_cells: $err"
    } else {
        puts "INFO_ICC2: Inserted staggered well-tap cells (${WELLTAP_CELL}, 20 um pitch)."
    }
} else {
    puts "WARN_ICC2: Well-tap cell ${WELLTAP_CELL} not found in NDM!"
}

# Build PG Network in TWO STRICT STEPS on exact 0.80 um TM1/TM2 pitch multiples:
#   Step A: TM1 (vertical, lower) / TM2 (horizontal, upper) Ring + Mesh ONLY
#           Ring: width=2.40, spacing=1.60, offset={2.40 2.40} (2.4+2.4+1.6+2.4 = 8.8 < 12.0)
#           Mesh: width=1.60 (<1.70 um minCuts2 threshold), pitch=16.0, offset=4.0
#   Step B: M2 (0.05 um) Follow-Pin Rails (matching library's built-in M1+V1+M2 dual-layer
#           cell PG rails -> ZERO external V1 collisions!) stitched strictly to vertical TM1!
set_app_options -name plan.pgroute.drc_check_fast_mode -value false

create_pg_ring_pattern ring_pat \
    -horizontal_layer $PG_H_LAYER -horizontal_width 2.40 -horizontal_spacing 1.60 \
    -vertical_layer   $PG_V_LAYER -vertical_width   2.40 -vertical_spacing   1.60 \
    -corner_bridge false

set_pg_strategy pg_ring_strat -core \
    -pattern {{name: ring_pat} {nets: {VDD VSS}} {offset: {2.40 2.40}}} \
    -extension {{stop: innermost_ring}}

create_pg_mesh_pattern mesh_pat \
    -layers [list \
        [list [list vertical_layer: $PG_V_LAYER]   [list width: 1.60] [list spacing: interleaving] [list pitch: 16.0] [list offset: 4.0]] \
        [list [list horizontal_layer: $PG_H_LAYER] [list width: 1.60] [list spacing: interleaving] [list pitch: 16.0] [list offset: 4.0]]]

set_pg_strategy pg_mesh_strat -core \
    -pattern {{name: mesh_pat} {nets: {VDD VSS}}} \
    -extension {{stop: outermost_ring}}

# Step A: Compile TM1/TM2 Ring & Mesh ONLY
compile_pg -strategies {pg_ring_strat pg_mesh_strat}

# Step B: Compile M2 (0.05 um) Standard-Cell Rails stitched strictly to vertical TM1 straps
create_pg_std_cell_conn_pattern rail_pat -layers {M2} -rail_width {0.05}
set_pg_strategy pg_rail_strat -core \
    -pattern {{name: rail_pat} {nets: {VDD VSS}}}

set_pg_strategy_via_rule via_rule_rail \
    -via_rule [list \
        [list [list [list strategies: pg_rail_strat] [list layers: M2]] \
              [list [list existing: strap]           [list layers: $PG_V_LAYER]] \
              [list via_master: default]] \
        [list [list intersection: undefined] [list via_master: NIL]]]

compile_pg -strategies {pg_rail_strat} -via_rule via_rule_rail
connect_pg_net -net VDD [get_pins -quiet -hierarchical "*/VDD"]
connect_pg_net -net VSS [get_pins -quiet -hierarchical "*/VSS"]
connect_pg_net -net VDD [get_pins -quiet -hierarchical "*/VNW"]
connect_pg_net -net VSS [get_pins -quiet -hierarchical "*/VPW"]
connect_pg_net -automatic

# Attach explicit physical PG terminals on outer TM2 ring for Calibre LVS top-level port recognition
foreach pnet {VDD VSS} {
    set sh [get_shapes -quiet -of_objects [get_nets $pnet] -filter "layer_name==${PG_H_LAYER}"]
    if {[sizeof_collection $sh] > 0} {
        set sh0 [index_collection $sh 0]
        set bb [get_attribute $sh0 bbox]
        set x0 [lindex [lindex $bb 0] 0]
        set y0 [lindex [lindex $bb 0] 1]
        set x1 [lindex [lindex $bb 1] 0]
        set y1 [lindex [lindex $bb 1] 1]
        set cx [expr {($x0 + $x1) / 2.0}]
        set cy [expr {($y0 + $y1) / 2.0}]
        set tbox [list [list [expr {$cx - 0.6}] [expr {$cy - 0.6}]] [list [expr {$cx + 0.6}] [expr {$cy + 0.6}]]]
        if {[catch { create_terminal -port [get_ports $pnet] -layer $PG_H_LAYER -boundary $tbox } err]} {
            puts "WARN_ICC2: create_terminal on ${pnet}: $err"
        } else {
            puts "INFO_ICC2: Attached physical PG terminal '${pnet}' on ${PG_H_LAYER} at (${cx}, ${cy})."
        }
    }
}

# -----------------------------------------------------------------------------
# 4B. MANDATORY 30-Second Fail-Fast PG Gate (MUST be 0 PG DRC & 0 floating rails!)
# -----------------------------------------------------------------------------
set pg_drc_file  "${OUT_DIR}/${TAG}_icc2_pg_drc.txt"
set pg_conn_file "${OUT_DIR}/${TAG}_icc2_pg_conn.txt"
check_pg_drc          > $pg_drc_file
check_pg_connectivity > $pg_conn_file

set fp_drc [open $pg_drc_file r]
set drc_txt [read $fp_drc]
close $fp_drc
set pg_drc_err -1
if {[regexp {Total number of errors found:\s*(\d+)} $drc_txt -> n_err]} {
    set pg_drc_err $n_err
} elseif {[regexp {Total number of errors:\s*(\d+)} $drc_txt -> n_err]} {
    set pg_drc_err $n_err
} elseif {[string match "*No errors found*" $drc_txt] || [string match "*0 errors*" $drc_txt]} {
    set pg_drc_err 0
}

set fp_conn [open $pg_conn_file r]
set conn_txt [read $fp_conn]
close $fp_conn
set pg_flt_tot 0
set flt_matches [regexp -all -inline {Number of floating wires:\s*(\d+)} $conn_txt]
if {[llength $flt_matches] == 0} {
    set pg_flt_tot -1
} else {
    foreach {_ n_flt} $flt_matches {
        set pg_flt_tot [expr {$pg_flt_tot + $n_flt}]
    }
}

puts "PG_GATE_SUMMARY: tag=${TAG} pg_drc_errors=${pg_drc_err} floating_wires=${pg_flt_tot}"
if {$pg_drc_err != 0 || $pg_flt_tot != 0} {
    puts "=== PG_DRC_REPORT_BODY ==="
    puts $drc_txt
    catch {
        set ed [open_drc_error_data DRC_report_by_check_pg_drc]
        set errs [get_drc_errors -error_data $ed]
        set n_show [expr {[sizeof_collection $errs] > 10 ? 10 : [sizeof_collection $errs]}]
        for {set ei 0} {$ei < $n_show} {incr ei} {
            set eo [index_collection $errs $ei]
            puts "PG_DRC_SAMPLE\[$ei\]: type=[get_attribute -quiet $eo type_name] bbox=[get_attribute -quiet $eo bbox]"
        }
    }
    puts "FATAL_PG_CHECK: ${TAG} failed PG gate (pg_drc_errors=${pg_drc_err}, floating_wires=${pg_flt_tot})! Aborting BEFORE place_opt!"
    exit 1
}
if {$PG_ONLY} {
    # Quick pre-place MCMM zero-wireload timing check so we pick optimal clean TT/SS frequencies!
    catch {
        update_timing
        report_timing -scenarios sc_tt0p9   -delay_type max -max_paths 1 -nosplit > "${OUT_DIR}/${TAG}_preplace_tt.txt"
        report_timing -scenarios sc_ssg0p81 -delay_type max -max_paths 1 -nosplit > "${OUT_DIR}/${TAG}_preplace_ss.txt"
    }
    puts "PHASE5C_PG_ONLY_PASS: ${TAG} (pg_drc_errors=0, floating_wires=0!)"
    exit 0
}

# -----------------------------------------------------------------------------
# 5. Placement, CTS (+ Multi-Corner Hold Fixing), Routing & Fillers
# -----------------------------------------------------------------------------
set_app_options -name place.coarse.continue_on_missing_scandef -value true
set_app_options -name opt.common.user_instance_name_prefix -value "PNR_"
set_app_options -name clock_opt.flow.enable_ccd -value false
set_app_options -name time.remove_clock_reconvergence_pessimism -value true
catch { set_app_options -name clock_opt.hold.effort -value high }
catch { set_app_options -name route_opt.flow.enable_ccd -value false }
catch { set_app_options -name route_opt.flow.enable_power -value false }

# Allow clock buffers/inverters for CTS
set cts_cells [get_lib_cells -quiet "*/CLKBUF* */CLKNV* */CLKINV* */BUFV*"]
if {[sizeof_collection $cts_cells] > 0} {
    set_lib_cell_purpose -include cts $cts_cells
}

puts "INFO_ICC2: Starting place_opt..."
place_opt
save_block -as "${TOP_MOD}_placed"

puts "INFO_ICC2: Starting clock_opt (CTS + Setup/Hold opt)..."
clock_opt
save_block -as "${TOP_MOD}_cts"

puts "INFO_ICC2: Starting route_auto..."
route_auto -max_detail_route_iterations 40
puts "INFO_ICC2: Starting route_opt (pass 1: setup + hold)..."
route_opt
puts "INFO_ICC2: Starting route_opt (pass 2: residual hold/DRC polish)..."
route_opt
save_block -as "${TOP_MOD}_routed"

# Insert standard-cell fillers (largest to smallest) & reconnect PG
set avail_fillers {}
foreach fc $FILLER_LIST {
    set fobj [get_lib_cells -quiet "*/${fc}"]
    if {[sizeof_collection $fobj] > 0} {
        lappend avail_fillers [get_attribute $fobj full_name]
    }
}
if {[llength $avail_fillers] > 0} {
    create_stdcell_fillers -lib_cells $avail_fillers
    puts "INFO_ICC2: Inserted stdcell fillers: $avail_fillers (count=[sizeof_collection [get_cells -quiet -hierarchical -filter {ref_name =~ ${FILLER_PREFIX}*}]])"
}
# CRITICAL: connect_pg_net MUST precede remove_stdcell_fillers_with_violation
# (otherwise newly inserted fillers have net=NULL PG pins and get wiped as shorts!)
connect_pg_net -net VDD [get_pins -quiet -hierarchical "*/VDD"]
connect_pg_net -net VSS [get_pins -quiet -hierarchical "*/VSS"]
connect_pg_net -net VDD [get_pins -quiet -hierarchical "*/VNW"]
connect_pg_net -net VSS [get_pins -quiet -hierarchical "*/VPW"]
connect_pg_net -automatic

# Post-filler ECO + incremental detail route cleanup (up to 40 iters -> 0 shorts / 0 DRCs!)
route_eco -reuse_existing_global_route true
if {[catch { route_detail -incremental true -max_number_iterations 40 } err]} {
    puts "WARN_ICC2: route_detail fallback: $err"
    catch { route_detail -incremental true }
}
catch { remove_stdcell_fillers_with_violation }
puts "INFO_ICC2: Surviving stdcell fillers = [sizeof_collection [get_cells -quiet -hierarchical -filter {ref_name =~ ${FILLER_PREFIX}*}]]"
save_block -force -as "${TOP_MOD}_final"
} ;# end if {!$DO_RESUME}

# -----------------------------------------------------------------------------
# 6. Built-In Physical & Timing Reports + Sign-Off Exports
# -----------------------------------------------------------------------------
update_timing -full

check_routes > "${OUT_DIR}/${TAG}_icc2_check_routes.txt"
check_lvs    > "${OUT_DIR}/${TAG}_icc2_check_lvs.txt"
report_qor   > "${OUT_DIR}/${TAG}_icc2_qor.txt"
report_utilization > "${OUT_DIR}/${TAG}_icc2_util.txt"
report_design -physical > "${OUT_DIR}/${TAG}_icc2_phys.txt"
report_clock_qor > "${OUT_DIR}/${TAG}_icc2_clk_qor.txt"

foreach sc {sc_tt0p9 sc_ssg0p81 sc_ffg0p99} {
    report_timing -scenarios $sc -delay_type max -max_paths 5 -nosplit > "${OUT_DIR}/${TAG}_icc2_setup_${sc}.txt"
    report_timing -scenarios $sc -delay_type min -max_paths 5 -nosplit > "${OUT_DIR}/${TAG}_icc2_hold_${sc}.txt"
}

# Export post-route logical Verilog (for PrimeTime, Formality, Gate-Level VCS)
write_verilog -exclude {physical_only_cells leaf_module_declarations pg_objects} \
    "${OUT_DIR}/${TAG}_postroute.v"

# Export post-route PG Verilog (ICC2 forbids -include with -exclude!)
if {[catch {
    write_verilog -include {pg_objects} "${OUT_DIR}/${TAG}_postroute_pg.v"
} err]} {
    puts "WARN_ICC2: write_verilog pg_objects fallback: $err"
    write_verilog -include {all} "${OUT_DIR}/${TAG}_postroute_pg.v"
}

# Export DEF 5.8 (for IEEE TCAS-I 28-nm vector die micrograph)
write_def -version 5.8 "${OUT_DIR}/${TAG}_postroute.def"

# Export multi-corner TLUPlus SPEF parasitics (one SPEF per corner)
write_parasitics -format spef -output "${OUT_DIR}/${TAG}"

# Export merged GDSII with stdcell geometries & explicit top-level pin labels
if {[catch {
    write_gds \
        -layer_map $GDS_OUT_MAP \
        -merge_files [list $STDCELL_GDS] \
        -fill include \
        -output_pin all \
        -keep_data_type \
        "${OUT_DIR}/${TAG}_postroute.gds"
} err]} {
    puts "WARN_ICC2: write_gds fallback without -fill: $err"
    if {[catch {
        write_gds \
            -layer_map $GDS_OUT_MAP \
            -merge_files [list $STDCELL_GDS] \
            -output_pin all \
            "${OUT_DIR}/${TAG}_postroute.gds"
    } err2]} {
        puts "WARN_ICC2: write_gds minimal fallback: $err2"
        write_gds \
            -merge_files [list $STDCELL_GDS] \
            -output_pin all \
            "${OUT_DIR}/${TAG}_postroute.gds"
    }
}

puts "PHASE5C_ICC2_DONE: ${TAG}"
exit
