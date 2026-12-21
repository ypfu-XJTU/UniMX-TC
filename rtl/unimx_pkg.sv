// =============================================================================
// UniMX-TC (v2.3 RTL-Faithful, Round-to-Odd) Package Definitions
// 1-to-1 aligned with `model/unimx_golden.py`
// =============================================================================
package unimx_pkg;

    typedef enum logic [3:0] {
        MODE_MXFP4        = 4'd0,  // 32x E2M1 x E2M1, k=32, UE8M0 (INT)
        MODE_NVFP4        = 4'd1,  // 2x16x E2M1 x E2M1, k=16, UE4M3 (INT)
        MODE_MXFP6_E2M3   = 4'd2,  // 16x E2M3 x E2M3, k=32, UE8M0 (INT)
        MODE_MXFP6_E3M2   = 4'd3,  // 16x E3M2 x E3M2, k=32, UE8M0 (INT)
        MODE_MXFP8_E4M3   = 4'd4,  // 16x E4M3 x E4M3, k=32, UE8M0 (FP)
        MODE_MXFP8_E5M2   = 4'd5,  // 16x E5M2 x E5M2, k=32, UE8M0 (FP)
        MODE_W4A8_MX_E4M3 = 4'd6,  // 16x MXFP4(UE8M0) x MXFP8-E4M3(UE8M0) (FP)
        MODE_W4A8_MX_E5M2 = 4'd7,  // 16x MXFP4(UE8M0) x MXFP8-E5M2(UE8M0) (FP)
        MODE_W4A8_NV_E4M3 = 4'd8,  // 16x NVFP4(UE4M3) x MXFP8-E4M3(UE8M0) (FP)
        MODE_W4A8_NV_E5M2 = 4'd9,  // 16x NVFP4(UE4M3) x MXFP8-E5M2(UE8M0) (FP)
        MODE_W4A6_MX_E2M3 = 4'd10, // 16x MXFP4(UE8M0) x MXFP6-E2M3(UE8M0) (INT)
        MODE_W4A6_MX_E3M2 = 4'd11, // 16x MXFP4(UE8M0) x MXFP6-E3M2(UE8M0) (INT)
        MODE_W4A6_NV_E2M3 = 4'd12, // 16x NVFP4(UE4M3) x MXFP6-E2M3(UE8M0) (INT)
        MODE_W4A6_NV_E3M2 = 4'd13  // 16x NVFP4(UE4M3) x MXFP6-E3M2(UE8M0) (INT)
    } unimx_mode_e;

    localparam int BLK_IN_W = 50;
    localparam logic [31:0] FP32_QNAN  = 32'h7FC0_0000;
    localparam logic [31:0] FP32_PINF  = 32'h7F80_0000;
    localparam logic [31:0] FP32_NINF  = 32'hFF80_0000;
    localparam logic [31:0] FP32_PZERO = 32'h0000_0000;

    function automatic logic is_int_domain_mode(input logic [3:0] m);
        case (m)
            MODE_MXFP4,
            MODE_NVFP4,
            MODE_MXFP6_E2M3,
            MODE_MXFP6_E3M2,
            MODE_W4A6_MX_E2M3,
            MODE_W4A6_MX_E3M2,
            MODE_W4A6_NV_E2M3,
            MODE_W4A6_NV_E3M2: is_int_domain_mode = 1'b1;
            default:           is_int_domain_mode = 1'b0;
        endcase
    endfunction

    function automatic logic is_fp4_dual_mode(input logic [3:0] m);
        is_fp4_dual_mode = (m == MODE_MXFP4) || (m == MODE_NVFP4);
    endfunction

    function automatic logic is_w_nv_mode(input logic [3:0] m);
        case (m)
            MODE_NVFP4,
            MODE_W4A8_NV_E4M3,
            MODE_W4A8_NV_E5M2,
            MODE_W4A6_NV_E2M3,
            MODE_W4A6_NV_E3M2: is_w_nv_mode = 1'b1;
            default:           is_w_nv_mode = 1'b0;
        endcase
    endfunction

endpackage
