// =============================================================================
// Self-Checking Testbench for 28nm NVFP4 Scaling Micro-Benchmark:
//   Design A (`nv_scale_local_13x8`) vs Design B (`nv_scale_r4scf`)
// Verifies 100% bit-exact equivalence across 10,000 random vectors AND
// optionally dumps VCD for SAIF dynamic power comparison in 28nm DC!
// =============================================================================
`timescale 1ns/1ps

module tb_nvscale_bench;
    logic               clk = 1'b0;
    logic               rst_n;
    logic signed [12:0] p0, p1;
    logic        [7:0]  sf_m0, sf_m1;
    logic signed [5:0]  e0, e1;

    logic signed [49:0] comb_a, comb_b;
    logic signed [6:0]  exp_a, exp_b;

    always #0.5 clk = ~clk; // 1.0 GHz

    nv_scale_local_13x8 u_local (
        .clk     (clk),
        .rst_n   (rst_n),
        .p0_i    (p0),
        .p1_i    (p1),
        .sf_m0_i (sf_m0),
        .sf_m1_i (sf_m1),
        .e0_i    (e0),
        .e1_i    (e1),
        .comb_o  (comb_a),
        .exp_o   (exp_a)
    );

    nv_scale_r4scf u_r4scf (
        .clk     (clk),
        .rst_n   (rst_n),
        .p0_i    (p0),
        .p1_i    (p1),
        .sf_m0_i (sf_m0),
        .sf_m1_i (sf_m1),
        .e0_i    (e0),
        .e1_i    (e1),
        .comb_o  (comb_b),
        .exp_o   (exp_b)
    );

    int unsigned mismatches = 0;
    int unsigned checked    = 0;

    initial begin
        if ($test$plusargs("DUMP_VCD")) begin
            $dumpfile("nvscale_bench.vcd");
            $dumpvars(0, u_local);
            $dumpvars(0, u_r4scf);
        end

        rst_n = 1'b0;
        p0 = '0; p1 = '0; sf_m0 = '0; sf_m1 = '0; e0 = '0; e1 = '0;
        repeat (4) @(negedge clk);
        rst_n = 1'b1;

        for (int i = 0; i < 10000; i++) begin
            @(negedge clk);
            // Valid NVFP4 ranges: p in [-2304, +2304], sf_m in [0, 225], e in [-20, +8]
            p0    = 13'($signed($urandom_range(0, 4608)) - 2304);
            p1    = 13'($signed($urandom_range(0, 4608)) - 2304);
            sf_m0 = 8'($urandom_range(0, 225));
            sf_m1 = 8'($urandom_range(0, 225));
            e0    = 6'($signed($urandom_range(0, 28)) - 20);
            e1    = 6'($signed($urandom_range(0, 28)) - 20);

            @(posedge clk);
            #0.05;
            if (i >= 2) begin
                checked++;
                if ((comb_a !== comb_b) || (exp_a !== exp_b)) begin
                    mismatches++;
                    if (mismatches <= 10)
                        $display("[MISMATCH] i=%0d A=(%0d, %0d) B=(%0d, %0d)", i, comb_a, exp_a, comb_b, exp_b);
                end
            end
        end

        $display("NVSCALE_BENCH: checked=%0d mismatches=%0d", checked, mismatches);
        if (mismatches == 0) begin
            $display("NVSCALE_BENCH_PASS");
            $finish(0);
        end else begin
            $display("NVSCALE_BENCH_FAIL");
            $finish(1);
        end
    end
endmodule
