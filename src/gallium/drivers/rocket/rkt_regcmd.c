/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "rkt_regcmd.h"
#include "rkt_coefs.h"
#include "rkt_ml.h"
#include "rkt_registers.h"

/*
 * RK3576 OUT_CVT extra right-shift, a board-debug knob for the normal encoder.
 * Default 0 (no change to the computed shift). ROCKET_OUT_SHIFT_ADD=N adds N to
 * the computed OUT_CVT shift so the per-layer requant magnitude can be swept on
 * the board without a rebuild while the remaining layers' requant is closed out
 * against the vendor capture.
 */
static unsigned
rkt_out_shift_add(void)
{
   const char *s = getenv("ROCKET_OUT_SHIFT_ADD");
   return s ? (unsigned)atoi(s) : 0;
}

/*
 * RK3576 firstconv OUT_CVT board-sweep override. Default = the requant this
 * file computes from the tensor scales, the same one the generic path uses;
 * the vendor capture literals it used to carry are gone. ROCKET_FC_OFFSET /
 * ROCKET_FC_SCALE / ROCKET_FC_SHIFT let
 * the conv0 requant (DPU 0x40ac/0x40b0/0x40b4) be swept on the board without a
 * rebuild, to decide whether conv0's flat (distinct=2) output is a real-MAC
 * being crushed by requant (output lights up when scale is raised / shift
 * lowered) or a genuine MAC=0 (output stays flat across the whole sweep).
 * strtoul base 0 accepts 0x.. hex and decimal.
 */
static uint32_t
rkt_env_u32(const char *name, uint32_t def)
{
   const char *s = getenv(name);
   return s ? (uint32_t)strtoul(s, NULL, 0) : def;
}

static int
rkt_env_i32(const char *name, int def)
{
   const char *s = getenv(name);
   return s ? atoi(s) : def;
}

/*
 * How the 15 bit OUT_CVT multiplier is taken out of the fp32 requant scale.
 *
 * Both emitters USED TO do ((fui(M) >> 9) & 0x7fff) + 1, which always rounds
 * the mantissa UP -- the legacy RK3588 fill_first_regcmd still does, and both
 * RK3576 emitters now add rkt_cvt_round() instead. The +1 went unquestioned
 * because "within one count"
 * has been the pass mark since the first round, so a surface uniformly one
 * count out and an exact one score the same.
 *
 * The hardware's final shift already rounds half up, so the direction of this
 * one matters. Round to nearest is ((fui(M) >> 8) & 1): add one only when the
 * bit below the field is set. ROCKET_RN selects, so all three can be measured
 * against each other on one flash rather than argued about:
 *
 *   0                +1, always up, what the results before this knob landed
 *                    were measured with
 *   1, the default   round to nearest
 *   2                truncate
 */
/* rkt_cvt_round() is in rkt_ml.h, shared with rkt_out_mult(). */

static void
emit_raw(struct util_dynarray *regs, uint32_t target, uint32_t reg,
         uint32_t value)
{
   uint64_t packed_value = 0;
   packed_value = ((uint64_t)target) << 48;
   packed_value |= ((uint64_t)value) << 16;
   packed_value |= (uint64_t)reg;

   util_dynarray_append(regs, uint64_t, packed_value);
}

static void
emit(struct util_dynarray *regs, uint32_t reg, uint32_t value)
{
   uint32_t target = rkt_get_target(reg) + 0x1;
   emit_raw(regs, target, reg, value);
}

#define EMIT(offset, value) emit(regs, offset, value);

/*
 * RK3576 first-convolution encoder (Phase 1).
 *
 * The RK3576 NPU uses a register layout that differs from the RK3588-derived map
 * the rest of this driver emits: it has registers RK3588 lacks and the field
 * packing at shared offsets differs. Established on hardware by sweeping one conv
 * parameter at a time and observing which register tracks it.
 *
 * This emits the exact register sequence the board's working stream uses for the
 * 224x224x3 -> 112x112x32 first convolution (the in_ch<=4 "ARGB-packed" datapath),
 * with the five DMA-address fields patched to this run's tensor allocations:
 *   0x1088 input feature, 0x1110 weights, 0x4018 output, 0x5020/0x5024 bias.
 * Geometry/const/quant words are the board's known-good values for this shape.
 * Purpose: validate the RK3576 offset map + arming + addressing end-to-end.
 */
static void
fill_first_regcmd_rk3576_firstconv(struct rkt_ml_subgraph *subgraph,
                                   const struct rkt_operation *operation,
                                   struct util_dynarray *regs, unsigned task_num)
{
   struct split_task *task =
      util_dynarray_element(&operation->tasks, struct split_task, task_num);

   uint32_t feature_addr =
      rkt_get_tensor(subgraph, operation->input_index)->phys_addr +
      task->input_offset;
   uint32_t weight_addr = rkt_resource(operation->weights)->phys_addr;
   uint32_t output_addr =
      rkt_get_tensor(subgraph, operation->output_index)->phys_addr +
      task->output_offset;
   uint32_t bias_addr = rkt_resource(operation->biases)->phys_addr;

#define R_CNA(reg, val)  emit_raw(regs, 0x201, (reg), (val))
#define R_CORE(reg, val) emit_raw(regs, 0x801, (reg), (val))
#define R_DPU(reg, val)  emit_raw(regs, 0x1001, (reg), (val))
#define R_RDMA(reg, val) emit_raw(regs, 0x2001, (reg), (val))

   /* S_POINTER arming for all four units (POINTER=0, PP enabled). */
   /* S_POINTER per task. 0x0e = ping-pong ON (producer/executer auto-alternate group
    * each task) -> on the multi-task graph they desync and the geometry lands in a group
    * the executer never reads -> tasks after the first run on h=0/w=0 (zero output). The
    * vendor pins group 0 every task. ROCKET_SPTR overrides (0x00 = no PP, group 0 fixed). */
   uint32_t sptr = rkt_env_u32("ROCKET_SPTR", 0x0000000e);
   R_CNA(0x1004, sptr);
   R_CORE(0x3004, sptr);
   R_CNA(0x1038, 0x00000007);
   R_DPU(0x4004, sptr);
   R_RDMA(0x5004, sptr);

   /* CNA config block. */
   R_CNA(0x100c, 0x2000a006);
   R_CNA(0x1010, 0x00000fff);
   R_CNA(0x1014, 0x00000012);   /* stride (2,2) */
   R_CNA(0x1018, 0x40000404);
   R_CNA(0x101c, 0x00000600);
   R_CNA(0x1020, 0x00000030);
   R_CNA(0x1024, 0x0202001f);   /* out_ch-1 = 31 */
   R_CNA(0x1028, 0x0d20000b);
   /*
    * The input width the CNA is told about, which is no longer the tensor's.
    * rkt_fc_width() widens it so the last window reads real bytes instead of
    * the hardware's broken right pad; the registers below are the ones
    * that carry it. Each matches its captured literal exactly when the width
    * is left narrow, which is how they were identified:
    *
    *   0x102c  (w-1, in_h-1)       0x00df00df at 224
    *   0x1044  (w, blocks)         0x00e0000f, and the low field is 15 for
    *                               both widths, so it is left alone
    *   0x1078  (stride_units-1, in_h-1)   0x002900df, 42-1
    *   0x1090  stride in 16 byte units    0x2a, 224*3/16
    *   0x1094  and 0x1098  that times in_h  0x24c0
    *   0x118c  (w/16, that-1)      0x000e000d, 224/16
    *
    * 0x1080 is deliberately NOT touched. The trailing pad is still requested;
    * it simply stops being reached on the width axis once the real image
    * covers the last window.
    */
   unsigned fc_w = rkt_fc_width(operation->input_width);
   unsigned fc_h = operation->input_height;
   unsigned fc_units = fc_w * 3 / FEATURE_ATOMIC_SIZE;
   R_CNA(0x102c, ((fc_w - 1) << 16) | (fc_h - 1));
   R_CNA(0x1030, 0x0060006f);   /* out_w-1 = 111 */
   R_CNA(0x1034, 0x000030ff);   /* out_w*out_h-1 = 12543 */
   R_CNA(0x1038, 0x00000007);
   R_CNA(0x103c, 0x000f0000);
   R_CNA(0x1040, 0x10000000);   /* CBUF_CON0 -- matches the vendor runtime capture */
   R_CNA(0x1044, (fc_w << 16) | 0x0f);
   R_CNA(0x1048, 0x000e38e0);
   R_CNA(0x104c, 0x40004000);   /* CVT (quant) */
   R_CNA(0x1050, 0x00014000);
   /*
    * The three per-lane CVT values, one per ARGB colour lane. The generic path
    * writes zero in all three and bypasses the CVT; this path enables it and
    * writes -128 in each.
    *
    * -128 is what a raw byte of 0 becomes once 0x80 is subtracted, so as a
    * DATA offset these say "the input's zero point is 0", which is true of the
    * image tensor the capture came from and false of MobileNet's conv0, whose
    * input zero point is 128. They are literals and nothing derives them.
    *
    * Round 95 measured that 0x1084 is not what makes the last output column
    * wrong: every pad byte from 0x00 to 0x80 leaves colN at the same 2122
    * pixels off by more than one, while the last ROW responds to it exactly as
    * a pad value should and is best at the value already written. So the row
    * padding is correct and the column padding is being fed from somewhere
    * else, and these three are the only other CNA registers this path writes
    * that the generic path does not.
    *
    * ROCKET_FC_LANE_OFF writes all three. If the surface INTERIOR breaks with
    * it, they are data offsets and this is closed; if only the last column
    * moves, they are the width-axis pad.
    */
   {
      uint32_t lane = rkt_env_u32("ROCKET_FC_LANE_OFF", 0xffffff80);
      R_CNA(0x1054, lane);
      R_CNA(0x1058, lane);
      R_CNA(0x105c, lane);
   }
   /*
    * The fourth ARGB lane's CVT value. The three colour lanes above hold -128
    * and this one holds zero, which is why it is a candidate for the right
    * edge: round 96 measured that the last output column is fed a raw byte of
    * zero BEFORE the lane values are applied, so whatever supplies it is not
    * 0x1084, and this is the only neighbouring register left holding a value
    * the three lanes do not. ROCKET_FC_1060 sweeps it.
    */
   R_CNA(0x1060, rkt_env_u32("ROCKET_FC_1060", 0x00000000));
   /*
    * FC_CON1 (0x1064) = 0x777, matching the vendor RUNTIME conv0 regcmd (captured
    * live via the instrumented rknpu, real IOMMU addresses present). An earlier
    * change zeroed this from a TEMPLATE capture and blamed 0x777 for the +-constant
    * output, but a register-by-register diff against the live vendor stream shows
    * 0x777 is the real value: with FC_CON1=0 the CMAC never produces a MAC result
    * (output stays the bias rail). On RK3576 this DATA_OFFSET is part of the ARGB
    * first-conv feature addressing, not a bug.
    */
   R_CNA(0x1064, 0x00000777);
   R_CNA(0x1068, 0x00000000);
   R_CNA(0x106c, 0x00000000);
   R_CNA(0x1070, 0x00000000);
   R_CNA(0x1074, 0x00000000);
   R_CNA(0x1078, rkt_env_u32("ROCKET_FC_1078",
                             ((fc_units - 1) << 16) | (fc_h - 1)));
   R_CNA(0x107c, 0x00000002);
   /*
    * The PADDING register, derived rather than hardcoded.
    *
    * 0x00000101 is pad_left = 1 and pad_top = 1, which is symmetric padding of
    * one on every side. That is what a torch conv with padding=1 asks for, and
    * it is what the capture this function was written from contained. tflite
    * SAME padding on MobileNet's conv0 is NOT symmetric: 224 to 112 at stride 2
    * with a 3x3 kernel needs one pad in total, so pad_top and pad_left are 0
    * and pad_bottom and pad_right are 1, which is 0x01010000, the opposite
    * corner.
    *
    * Measured: an impulse first conv, one live tap per output channel, decodes
    * on hardware to exactly the input shifted one pixel UP AND LEFT of where
    * the CPU puts it, on all 32 channels at correlation 1.000. Every value is
    * then wrong and no requant can rescue it, which is what the sweep in round
    * 80 found.
    *
    * The generic path has derived this since the round that found CNA 0x1080
    * was a padding register at all; the first conv kept the literal.
    * ROCKET_FC_PAD forces a value, and 0x00000101 restores the old one.
    */
   R_CNA(0x1080, rkt_env_u32("ROCKET_FC_PAD",
                             (task->pad_right << 24) | (task->pad_bottom << 16) |
                             (task->pad_left << 8) | task->pad_top));
   /*
    * The PAD VALUE, derived rather than hardcoded, for the same reason 0x1080
    * above is.
    *
    * A padded tap must contribute nothing, which means it has to read as the
    * input zero point. The CMAC sees the input with 0x80 subtracted, so the
    * byte to write is in_zp - 0x80, replicated across the three input lanes.
    * 0x00808080 is that byte for an input whose zero point is 0, which is what
    * a plain image tensor has and what the capture this function came from
    * used. MobileNet's conv0 has zero point 128 and wants 0x00000000.
    *
    * The generic path already carries this fix, and its comment records the
    * symptom: the output border ring is wrong, everything inside it is right.
    * That is exactly what conv0 shows. Its impulse decodes to the right plane
    * and tap at correlation 1.000 on a 32x32 interior crop, while an affine
    * fit over the whole 112x112 surface only reaches 0.89.
    *
    * ROCKET_FC_PAD_VAL forces a value, and 0x00808080 restores the literal.
    */
   {
      uint32_t pv = (uint32_t)(((int32_t)task->input_zero_point - 0x80) & 0xff);
      R_CNA(0x1084, rkt_env_u32("ROCKET_FC_PAD_VAL",
                                (pv << 16) | (pv << 8) | pv));
   }
   R_CNA(0x1088, feature_addr); /* input feature base addr */
   R_CNA(0x108c, 0x000f000f);
   R_CNA(0x1090, fc_units);
   R_CNA(0x1094, fc_units * fc_h);
   R_CNA(0x1098, fc_units * fc_h);
   R_CNA(0x109c, 0x00000000);
   R_CNA(0x1100, 0x00000000);
   R_CNA(0x1104, 0x00000000);
   R_CNA(0x1110, weight_addr);  /* weights base addr (DCOMP_ADDR0) */
   R_CNA(0x1140, 0x00000000);
   R_CNA(0x1144, 0x00000000);
   R_CNA(0x118c, rkt_env_u32("ROCKET_FC_118C",
                             ((fc_w / 16) << 16) | (fc_w / 16 - 1)));

   /* CORE. */
   R_CORE(0x3018, 0x10000081); /* MISC/MAC cfg (first-conv in_ch=3) */
   R_CORE(0x301c, 0x006f006f); /* (out_h-1, out_w-1) */
   R_CORE(0x3020, 0x0000001f); /* out_ch-1 */
   R_CORE(0x3024, 0x00000000);

   /* DPU. */
   R_DPU(0x400c, 0x40000004);
   R_DPU(0x4010, 0x00000000);
   R_DPU(0x4014, 0x00000000);
   R_DPU(0x4018, output_addr); /* output (DST) base addr */
   R_DPU(0x401c, 0x00003100); /* out_w*out_h */
   R_DPU(0x4020, 0x0000006f); /* out_w-1 */
   R_DPU(0x4024, 0x0000006f); /* out_h-1 */
   R_DPU(0x4028, 0x00000000);
   R_DPU(0x402c, 0x0000001f); /* out_ch-1 */
   R_DPU(0x4030, 0x001f0710);
   R_DPU(0x4034, 0x006f006f); /* (out_h-1, out_w-1) */
   R_DPU(0x4038, 0x00120080);
   R_DPU(0x403c, 0x00000000);
   R_DPU(0x4044, 0x00000001);
   R_DPU(0x4048, 0x80000000);
   R_DPU(0x404c, 0x7fffffff);
   R_DPU(0x4050, 0x80011111);
   R_DPU(0x4058, 0x80000000);
   R_DPU(0x405c, 0x7fffffff);
   R_DPU(0x4060, 0x00000903);
   R_DPU(0x406c, 0x80000000);
   R_DPU(0x4070, 0x7fffffff);
   R_DPU(0x4074, 0x80000000);
   R_DPU(0x4078, 0x7fffffff);
   R_DPU(0x407c, 0x010041c1);
   R_DPU(0x4080, 0x00000000);
   R_DPU(0x4084, 0x00000001);
   R_DPU(0x4088, 0x80000000);
   R_DPU(0x408c, 0x7fffffff);
   R_DPU(0x4090, 0x00000000);
   R_DPU(0x4094, 0x00000000);
   R_DPU(0x409c, 0x00000000);
   R_DPU(0x40a4, 0x80000000);
   R_DPU(0x40a8, 0x7fffffff);
   /*
    * OUT_CVT requant for the first conv: the generic computation with the
    * shift four larger.
    *
    * The literals here were offset -2, scale 0x5391 and shift 25, and the
    * comment that stood above them said computing them instead gives offset
    * -128, scale 0x76be and shift 22, "which is wrong for conv0". Two thirds
    * of that is now measured to be backwards.
    *
    * With an impulse first conv, whose output decodes to exactly the right
    * input plane and tap on all 32 channels, the map from the hardware's
    * surface to the reference is affine and the same for every channel. Fitted
    * over unclipped pixels only:
    *
    *   shift 25   a 0.7096   b  -89.34     b/a = -125.90
    *   shift 26   a 1.4197   b -178.84     b/a = -125.97
    *   shift 27   a 2.8369   b -357.38     b/a = -125.98
    *   shift 28   a 5.6522   b -711.90     b/a = -125.95
    *
    * correlation 0.9999, and a doubles with every halving of the multiplier,
    * so a IS the ratio between the multiplier written and the one wanted, and
    * it survived being halved three times.
    *
    * Two things fall out of it. The multiplier wanted is 0.000452413, and
    * in_sc * wt_sc / out_sc is 0.007247427, a ratio of 16.02: the generic
    * value with FOUR more bits of shift. And b/a is a constant -126 at every
    * shift, which is the hardware adding 126, which is exactly the gap between
    * the offset written here, -2, and the generic out_zp - 0x80, -128.
    *
    * So the old comment had the offset and the scale right and the shift short
    * by four, and reading the three together as "the captured values" is what
    * kept conv0 broken. The 16 is presumably the CNA CVT this path enables,
    * 0x104c = 0x4000 against the generic path's bypass, leaving the
    * accumulator four bits hot.
    *
    * ROCKET_FC_OFFSET, ROCKET_FC_SCALE and ROCKET_FC_SHIFT still override, so
    * the old triple can be put back as a control.
    */
   {
      float conv_scale =
         (task->input_scale * task->weights_scale) / task->output_scale;
      uint32_t sb = fui(conv_scale);
      /* The generic path computes this then emits shift - 1; keep both. */
      unsigned fc_shift = 127 + 31 - 32 - (sb >> 23) + 16 - 1 + 4;
      unsigned fc_scale = ((sb >> 9) & 0x7fff) + rkt_cvt_round(sb);
      if (fc_scale > 0x7fff) {
         fc_scale = 1 << 14;
         fc_shift--;
      }
      if (fc_scale < (1 << 14))
         fc_scale |= (1 << 14);
      int32_t fc_off = (int32_t)task->output_zero_point - 0x80 -
                       operation->out_lift;

      /*
       * ROCKET_FC_CVT_DOWN, the same trade the generic path makes.
       *
       * The OUT_CVT computes (accumulator * cvt_scale) >> shift in signed
       * int32. conv0's accumulator reaches 27 * 128 * 151, which is 2^19, and
       * cvt_scale is 0x76be, 2^14.9, so the product is 2^33.9 and wraps for
       * every accumulator above 70646. Scaling the multiplier down by T bits
       * and the shift by T is arithmetically identical and keeps the product
       * in range.
       *
       * Measured: conv0 is 99.5 percent of pixels exact with a tail off by
       * more than 8, and only 8 percent of the failures sit at an output rail,
       * so the tail is not clipping. A wrap on the largest accumulators is the
       * right size and the right shape for it.
       *
       * The generic path's ROCKET_CVT_DOWN does NOT reach here: it lives in
       * the generic emitter and this is fill_first_regcmd_rk3576_firstconv. Round 88 swept
       * it against conv0 and measured nothing, twice over, because 2 would not
       * have been enough either.
       */
      unsigned fc_down = rkt_env_u32("ROCKET_FC_CVT_DOWN", 0);
      if (fc_down > fc_shift)
         fc_down = fc_shift;
      fc_scale >>= fc_down;
      fc_shift -= fc_down;

      R_DPU(0x40ac, rkt_env_u32("ROCKET_FC_OFFSET", (uint32_t)fc_off));
      R_DPU(0x40b0, rkt_env_u32("ROCKET_FC_SCALE", fc_scale));
      R_DPU(0x40b4, rkt_env_u32("ROCKET_FC_SHIFT", fc_shift));
   }
   R_DPU(0x40b8, 0x00003100); /* out_w*out_h */
   R_DPU(0x40bc, 0x00000000);
   R_DPU(0x40c0, 0x04440100);
   R_DPU(0x40c8, 0x00000000);
   R_DPU(0x40cc, 0x00000000);
   R_DPU(0x40d0, 0x0040ffff);
   for (uint32_t r = 0x4100; r <= 0x4120; r += 4)
      R_DPU(r, 0x00000000);
   R_DPU(0x4130, 0x00000000);
   for (uint32_t r = 0x4140; r <= 0x4154; r += 4)
      R_DPU(r, 0x00000000);
   R_DPU(0x4160, 0x00000000);
   R_DPU(0x4170, 0x00000000);
   R_DPU(0x4174, 0x00000000);
   R_DPU(0x4184, 0x00000000);
   R_DPU(0x4188, 0x00000000);
   R_DPU(0x418c, 0x00000000);
   R_DPU(0x4190, 0x00000000);
   R_DPU(0x4194, 0x00000000);

   /* DPU_RDMA. */
   R_RDMA(0x500c, 0x0000006f); /* out_w-1 */
   R_RDMA(0x5010, 0x0000006f); /* out_h-1 */
   R_RDMA(0x5014, 0x0000001f); /* out_ch-1 */
   R_RDMA(0x5018, 0x00000000);
   R_RDMA(0x501c, 0x00000710);
   R_RDMA(0x5020, bias_addr);          /* bias (BS) base addr */
   R_RDMA(0x5024, bias_addr + 0x100);  /* bias second buffer (+0x100 per board) */
   R_RDMA(0x5028, 0x00000000);
   R_RDMA(0x502c, 0x00000000);
   R_RDMA(0x5030, 0x00000000);
   R_RDMA(0x5034, 0x00000041);
   R_RDMA(0x5038, 0x00000000);
   R_RDMA(0x5040, 0x00000000);
   R_RDMA(0x5044, 0x40000010);
   R_RDMA(0x5048, 0x00000000);
   R_RDMA(0x504c, 0x00000000);
   R_RDMA(0x5064, 0x00000000);
   R_RDMA(0x506c, 0x00000000);
   R_RDMA(0x5078, 0x00000000);
   R_RDMA(0x507c, 0x00000000);

   /* ROCKET_NEXTPTR: RK3588-style next-pointer trailer (see fill_regcmd_rk3576_normal)
    * before the op_en, so conv0 (task 0) chains to task 1. Packer fills the values. */
   if (getenv("ROCKET_NEXTPTR")) {
      EMIT(REG_PC_BASE_ADDRESS, 0);
      EMIT(REG_PC_REGISTER_AMOUNTS, 0);
   }

   /* Broadcast op_en (target 0x81): start all units. Kernel also pulses PC_OP_EN. */
   emit_raw(regs, 0x81, REG_PC_OPERATION_ENABLE, 0x1d);

#undef R_CNA
#undef R_CORE
#undef R_DPU
#undef R_RDMA
}

/*
 * RK3576 general convolution encoder (Phase 2) for the in_ch>4 normal and
 * depthwise datapaths (MobileNet's pointwise + depthwise layers).
 *
 * Geometry/channel/CBUF register formulas were established on hardware by
 * sweeping one conv parameter at a time and observing which register tracks it;
 * they reproduce the board's working register stream exactly for every shape
 * tested. Quantisation (CNA CVT bypass + DPU OUT_CVT scale/shift/offset) uses
 * the driver's own requant math placed at the RK3576 offsets; the five DMA
 * addresses are patched to this run's tensors.
 */
static void
fill_regcmd_rk3576_normal(struct rkt_ml_subgraph *subgraph,
                          const struct rkt_operation *operation,
                          struct util_dynarray *regs, unsigned task_num)
{
   struct split_task *task =
      util_dynarray_element(&operation->tasks, struct split_task, task_num);

   unsigned inw = task->input_width;
   unsigned ow = task->output_width;
   unsigned k = task->weights_width;
   unsigned s = task->stride_x;
   /*
    * The RK3576 register stream uses the REAL channel counts, not fill_task's
    * CBUF-aligned ones (which double the depthwise channels and round others up
    * to 32). Using the aligned values emits e.g. out_ch-1 = 63 instead of 31 for
    * a 32-channel depthwise layer.
    */
   unsigned ic = task->input_channels_real;
   /*
    * THE INPUT CHANNEL COUNT THE CNA IS TOLD, padded to the feature atom.
    *
    * Read off charsiu, which drives this hardware through rocket with its own
    * streams and computes pw33x64w56's exact arithmetic, M = 3136 K = 33
    * N = 64, to 200344 of 200704 bytes. Sweeping its K offline shows seven
    * registers tracking the input channel count, and K = 33 and K = 48 emit
    * IDENTICAL values in all of them. Against Mesa's own dumped stream for the
    * failing shape:
    *
    *   reg      charsiu (computes)   Mesa (does not)
    *   0x101c   0xc00 = 48 * 64      0x840 = 33 * 64
    *   0x1020   0x30  = 48          0x21  = 33
    *   0x1028   low 0x2f = 47       low 0x20 = 32
    *   0x1030   high 0x60 = 2 * 48  high 0x42 = 2 * 33
    *   0x107c   0x2f  = 47          0x20  = 32
    *
    * rkt_task.c already pads task->input_channels to ALIGN(MAX2(ic, 16), 16)
    * and rkt_fill_weights lays the buffer out to that width since round 197,
    * so these five were the last place still counting the real channels. Round
    * 196 made exactly this change in charsiu and took K = 31, 33, 40, 63 and 65
    * from 30, 37, 25, 21 and 43 of 64 to 64 of 64.
    *
    * A shape whose ic is already a multiple of 16 is unaffected, which is why
    * pw64x41w56 and conv2d-cal are the control.
    *
    * ROCKET_NO_ICPAD_REGS restores the real count in these five.
    */
   unsigned ic_pad = getenv("ROCKET_NO_ICPAD_REGS")
                        ? ic : ALIGN(ic, FEATURE_ATOMIC_SIZE);
   unsigned oc = task->output_channels_real;
   /*
    * ROCKET_OC_OUT_ADD: what the OUTPUT side is told the channel count is.
    *
    * With the depthwise weight buffer laid out in groups of 64, a 1024 channel
    * layer computes 992 of its 1024 channels and the last 32 come out
    * constant. The dead tail does not move when the weight group size changes
    * from 32 to 64 to 128, and it does not move when the coefficient table
    * grows, so neither buffer owns it, and 992 is 1023 with its low five bits
    * cleared. That is the shape of a channel count the output side rounds DOWN
    * to a multiple of 32.
    *
    * This adds to the value written into the four registers that carry the
    * output channel count, and nothing else, so a sweep says whether the tail
    * is an off-by-a-group there or somewhere that does not take a count at
    * all.
    */
   bool dw = operation->depthwise;

   /*
    * The 112-wide in_ch>4 layers are dispatched as multiple row-window tasks
    * (see rkt_split_tasks): each task produces win_orows output rows from
    * win_irows staged input rows. A non-windowed layer is a single task whose
    * window equals the full layer.
    */
   unsigned full_inh = operation->input_height;
   unsigned full_oh = operation->output_height;
   unsigned win_orows = task->output_height;   /* this window's output rows */
   unsigned win_irows = task->input_height;     /* rows this window SPANS */
   /*
    * Rows this task actually STAGES. A window overlaps the one before it, and
    * those rows are already in the CBUF, reachable through the reuse base at
    * 0x103c. The vendor's capture of a 112x112 stride-1 depthwise writes both
    * numbers for its second window: 0x102c carries 23, the span, while 0x1028,
    * 0x1078 and 0x1098 carry 21, the rows brought in. Writing the span to all
    * four stages the overlap twice, so every row after it sits two rows late
    * and the window convolves shifted input.
    */
   unsigned stg_irows = task->staged_rows ? task->staged_rows : win_irows;
   bool capped = win_orows < full_oh;           /* a window of a larger output */
   unsigned wnum = task->num;

   /*
    * Input CBUF surface stride. A row costs inw * DIV_ROUND_UP(ic, 16) feature
    * atomics of 16 bytes, and this counts them in 64 byte units, so it is
    * inw * atomics / 4. Writing it as inw * ic / 64 is the same thing only
    * when ic is a multiple of 16, and it truncates.
    *
    * Board: at 32 channels the truncation costs half a unit on every ODD
    * width, and every odd width measured fails while every even one passes.
    * dw32w71 is 2 of 32 channels and dw32w72 beside it is 32 of 32, one row
    * window each and well inside the CBUF budget, so nothing else separates
    * them. 64 channels never truncates, inw * 4 / 4 being exact, and 64
    * channel layers fail for a different reason.
    *
    * This form reproduces the old value exactly on every case that passes
    * today: 112 wide at 16, 32 and 64 channels, 96 wide at 16, 32 and 64, 44
    * wide at 128, and 7 wide at 1024.
    *
    * ...and that is still not the whole rule; see rkt_entries_per_slice. A row
    * whose last 64 byte unit would hold exactly three atomics is not packed at
    * all and costs a whole unit per column, which rkt_task.c has always known
    * and this file did not.
    *
    * That is exactly the population that fails: a pointwise at 48 input
    * channels is 28 of 64 channels correct, at 33 it is 16 of 64, and both are
    * three atomics per row. 64 channels is four atomics and 16 or 32 is one or
    * two, and all of those come out identical under either form, which is why
    * this survived until a 48 channel layer was run.
    *
    * ROCKET_SURF_TRUNC=1 restores the truncating form, ROCKET_SURF_DIV=1 the
    * plain division that was the default until round 136.
    */
   unsigned surf = getenv("ROCKET_SURF_TRUNC")
                      ? inw * ic / 64
                   : getenv("ROCKET_SURF_DIV")
                      ? DIV_ROUND_UP(inw * DIV_ROUND_UP(ic, FEATURE_ATOMIC_SIZE),
                                     4)
                      : rkt_entries_per_slice(inw, ic);
   /*
    * Weight bytes per kernel. The regular path stores ALIGN(ic, 32) * 2 bytes
    * per output channel and tap, hence the 2. The RK3576 POINTWISE path stores
    * ic bytes per output channel, one per input channel, so for it this is
    * double what the buffer actually holds: 64 where there are 32, and 128
    * where there are 64.
    *
    * That is an inconsistency between two places in this driver rather than a
    * reading of the hardware, and it is the same factor at both channel counts,
    * so it cannot by itself be what separates a working 32 from a failing 64.
    * It may still be what makes the failure possible once there is more than
    * one weight group to stride over.
    *
    * ROCKET_PW_WBPK=1 drops the doubling for a pointwise only.
    */
   bool pw1 = !dw && k == 1;
   unsigned wbpk = dw ? (k * k * ic / 8)
                      : (ic_pad * k * k *
                         (pw1 && getenv("ROCKET_PW_WBPK") ? 1 : 2));
   /* k_word tracks the kernel extent: per-byte = (k-1) (k=3 -> 0x0202, k=5 ->
    * 0x0404). Was hard-coded to the k=3 value, which mis-fetched weights for k=5. */
   unsigned k_word = (k >= 3) ? (((k - 1) << 8) | (k - 1)) : 0;
   /* ROCKET_TILE_JOBS (Path B): each row-tile runs as its OWN task_count=1 job.
    * The original assumption was "spread => fresh CBUF => zero the reuse/cbuf-row
    * offsets"; but the vendor-byte SPREAD replay (2026-07-03) PROVED the vendor's
    * per-tile dw regcmd (cbuf_reuse_row/cbuf_input_row_start NONZERO, cumulative)
    * computes when spread => the CBUF PERSISTS across back-to-back spread jobs, so
    * the cumulative offsets are still valid and zeroing them made the CNA read the
    * wrong CBUF window (dt_rd=0 -> zero output). ROCKET_TILE_CBUF re-enables the
    * cumulative offsets under tile_jobs (the fix); leave it unset for the old
    * offset=0 baseline (A/B in one image). */
   bool tile_jobs = getenv("ROCKET_TILE_JOBS") != NULL;
   bool tile_cbuf = getenv("ROCKET_TILE_CBUF") != NULL;
   uint32_t reuse = (wnum > 0 && (!tile_jobs || tile_cbuf)) ? task->cbuf_reuse_row * surf : 0;  /* DATA_REUSE base */

   /*
    * DPU/CORE output-height field: one surface line per output row of the
    * window (win_orows-1), matching how the windowed CNA feeds the DPU. A
    * non-windowed layer is a single window covering the whole output, so this
    * is oh-1 there; the two-output-rows-per-line form ((oh-1)>>1) is gone.
    */
   unsigned dpu_lines = win_orows - 1;

   uint32_t feature_addr =
      rkt_get_tensor(subgraph, operation->input_index)->phys_addr +
      task->input_offset;
   uint32_t weight_addr = rkt_resource(operation->weights)->phys_addr;
   uint32_t output_addr =
      rkt_get_tensor(subgraph, operation->output_index)->phys_addr +
      task->output_offset;
   uint32_t bias_addr = rkt_resource(operation->biases)->phys_addr;

   /* Requant (same math the legacy path uses), placed at the RK3576 offsets. */
   float conv_scale =
      (task->input_scale * task->weights_scale) / task->output_scale;
   uint32_t scale_bits = fui(conv_scale);
   unsigned shift = 127 + 31 - 32 - (scale_bits >> 23) + 16;
   if (operation->truncate_bits > 0)
      shift--;
   unsigned cvt_scale = ((scale_bits >> 9) & 0x7fff) + rkt_cvt_round(scale_bits);
   if (cvt_scale > 0x7fff) {
      /* The mantissa's top 15 bits were all ones and the round carried out of
       * the field. Renormalising is exact: half the multiplier, one less
       * shift. Nothing has hit this yet, but the field is 15 bits wide and
       * writing 0x8000 into it would be silent. */
      cvt_scale = 1 << 14;
      shift--;
   }
   if (cvt_scale < (1 << 14))
      cvt_scale |= (1 << 14);
   int32_t out_offset = (int32_t)task->output_zero_point - 0x80 -
                        operation->out_lift;
   /*
    * ROCKET_CVT_DOWN=T: the OUT_CVT does (temp * cvt_scale) >> shift in (apparently)
    * signed int32; with cvt_scale ~2^15 and the relu'd accumulator up to ~2^18 the
    * product exceeds 2^31 and wraps for the high-output (~7%) pixels (confirmed: the
    * overflow fraction == the residual error vs the relu reference). RK3576 has no
    * accumulator pre-truncate register, so scale cvt_scale down by T bits and the shift
    * by T -- math-identical while cvt_scale stays divisible (32052>>2=8013, *4=32052),
    * keeping temp*cvt_scale under int32.
    */
   unsigned cvt_down = rkt_env_u32("ROCKET_CVT_DOWN", 0);
   cvt_scale >>= cvt_down;
   shift -= cvt_down;

#define R_CNA(reg, val)  emit_raw(regs, 0x201, (reg), (val))
#define R_CORE(reg, val) emit_raw(regs, 0x801, (reg), (val))
#define R_DPU(reg, val)  emit_raw(regs, 0x1001, (reg), (val))
#define R_RDMA(reg, val) emit_raw(regs, 0x2001, (reg), (val))

   /*
    * Arm S_POINTER for all four units at the very start of every task, the way
    * the vendor's per-task command stream does: POINTER=0 with the ping-pong
    * enables set (0x0e).  The vendor does NOT alternate ping-pong groups between
    * tasks -- it re-points the producer at group 0 each task and writes the
    * geometry there, so the executer reads what was just written.  Leaving this
    * to the kernel (and alternating the pointer per task) made the geometry land
    * in a group the DPU/CORE never read, so they executed on an uninitialised
    * group: the units engaged but the DPU wrote nothing (garbage cube, DST read
    * back as the width field) and every layer after the first produced zeros.
    */
   /* S_POINTER per task. 0x0e = ping-pong ON (producer/executer auto-alternate group
    * each task) -> on the multi-task graph they desync and the geometry lands in a group
    * the executer never reads -> tasks after the first run on h=0/w=0 (zero output). The
    * vendor pins group 0 every task. ROCKET_SPTR overrides (0x00 = no PP, group 0 fixed). */
   /* Path B: single-task tiles have no next task to ping-pong to; depthwise
    * single-task otherwise splits (CNA producer -> group1, consumers stay
    * group0 -> read empty -> zero). Pin all 4 units PP_MODE OFF (0x06) so
    * producer+consumers stay on group0 together. */
   uint32_t sptr = tile_jobs ? rkt_env_u32("ROCKET_TILE_SPTR", 0x00000004u)
                             : rkt_env_u32("ROCKET_SPTR", 0x0000000e);
   R_CNA(0x1004, sptr);
   R_CORE(0x3004, sptr);
   R_CNA(0x1038, 0x00000007);
   R_DPU(0x4004, sptr);
   R_RDMA(0x5004, sptr);

   /* CNA (verified geometry/channel formulas; CVT = bypass; quant via DPU). */
   /* ROCKET_DW_STDMODE: DIAGNOSTIC -- force the depthwise op to CNA standard mode
    * (0x100c=0) instead of dw-mode (1). The dw is fully configured + engaged +
    * reads input yet the CMAC does NO MACs (exact-zero output). If forcing standard
    * mode makes the CMAC produce a (wrong) NONZERO output, the dw-mode bit itself is
    * what suppresses the MACs single-task -> the fix is to avoid dw-mode (decompose
    * into per-channel standard convs). If still zero, the suppression is deeper. */
   R_CNA(0x100c, (dw && !getenv("ROCKET_DW_STDMODE")) ? 0x1 : 0x0);
   R_CNA(0x1010, 0x00000fff);
   R_CNA(0x1014, (s << 3) | s);
   /*
    * 0x1018 and 0x1040 say whether the layer is dispatched as more than one
    * row window. They have nothing to do with the stride.
    *
    * This used to be `s != 2`, fitted to the two captures the project had, and
    * the derived form was left behind a knob because cal_s1 computes correctly
    * with the stride keyed value where the vendor would use the other one. So
    * these two tolerate being wrong, sometimes, which is why it took a shape
    * that does not tolerate it to settle them.
    *
    * Settled against the vendor's own compiler rather than against captures.
    * Reading 0x1018 out of 87 compiled .rknn and comparing it with each one's
    * own window count, taken from its 0x102c, the pair carries 0x0505 and
    * 0x14000000 exactly when the window holds fewer rows than the layer has,
    * in 86 of the 87. The exception, g_cal_k1, is a 1x1 whose window is 79 of
    * 80 rows, one row short of not splitting at all.
    *
    * ROCKET_CBUF_STRIDE restores the stride keyed form.
    */
   bool split = getenv("ROCKET_CBUF_STRIDE") ? (s != 2) : capped;
   /*
    * ROCKET_DW_SPLITVALS: take the split values for a DEPTHWISE layer too.
    *
    * Comparing a vendor .rknn compiled as depthwise against one compiled as a
    * regular conv, on the host, 41 registers differ and most of them are just
    * geometry. These two are not: the vendor's depthwise carries 0x40000505
    * here and 0x14000000 at 0x1040, which are exactly the values this file
    * selects on `split`. A depthwise layer that is not split therefore gets
    * 0x40000404 and 0x10000000 from mesa and 0x40000505 and 0x14000000 from
    * the vendor.
    *
    * dwconv is 0 of 16 channels with every coefficient word tried and with the
    * old float surface, so whatever is wrong with depthwise is elsewhere, and
    * this is the first concrete difference found since.
    */
   /*
    * A DEPTHWISE always takes the split pair, whatever its stride. Board,
    * round 107, on mn_dw1 with only its stride patched to 2 in the flatbuffer:
    * 2 of 32 channels with the whole surface at maxdiff 255 by the stride key,
    * 32 of 32 at maxdiff 1 with this. mn_dw1 itself at stride 1 does not move,
    * because it already took the split pair, and conv2d-cal, a stride 2
    * REGULAR conv, is untouched by this because it is not depthwise.
    *
    * ROCKET_DW_NOSPLITVALS restores the stride key, and is the control.
    *
    * That case is now also covered by the general rule above, which keys the
    * pair off the window count for every layer. A depthwise at stride 2 splits,
    * so it takes the split pair either way. This stays because a depthwise that
    * does NOT split still wants it, which the general rule does not say.
    */
   bool dw_split = split || (dw && !getenv("ROCKET_DW_NOSPLITVALS"));
   R_CNA(0x1018, (dw_split ? 0x40000505 : 0x40000404) | (wnum > 0 ? 0x80000000 : 0));
   /*
    * The CNA counts output channels in PAIRS, so an odd count is rounded up
    * here and only here. The vendor does exactly that: at 64 input and 41
    * output channels it emits 2688 weight bytes, which is 64 by 42, and 41 in
    * 0x1024, which is 42 channels less one, while CORE 0x3020, DPU 0x402c and
    * RDMA 0x5014 all still carry 40, the real count less one.
    *
    * Board, round 138: with the operand alignment fixed, every EVEN output
    * count is correct and every ODD one is wrong in its whole second weight
    * tile, 33, 41 and 47 alike. rkt_fill_weights lays the buffer out to match.
    *
    * ROCKET_OC_ODD leaves the odd count alone, which is the control. An even
    * count is unaffected either way.
    */
   /*
    * ROUND 214: THE OUTPUT COUNT ROUNDS TO THE FEATURE ATOM, not to a pair.
    *
    * The whole chain from round 197 to 204 was the INPUT count needing to be a
    * multiple of 16 rather than of anything smaller. The output side has only
    * ever been rounded to 2, and the three pointwise shapes on this board line
    * up with that:
    *
    *   33 in, 64 out   correct     oc_pad 64
    *   64 in, 41 out   correct     oc_pad 42
    *   64 in, 56 out   TIMES OUT   oc_pad 56
    *
    * Round 213 ruled the input CBUF budget out: pw64x56w56 times out at every
    * budget from the default down to 512 and at row windows of 28 and 14, and
    * gets WORSE rather than better, while pw64x41w56 stays correct at all of
    * them. Round 212 ruled the hardware out: charsiu computes 56 output
    * channels over 3136 rows. Round 211 ruled the stream out: the two dumps
    * differ only in values carrying the output count.
    *
    * This changes how many weights the CNA is told to read; the real output
    * count still goes to CORE 0x3020, DPU 0x402c and RDMA 0x5014, so no extra
    * channel is written out. A shape whose oc is already a multiple of 16 is
    * unaffected.
    *
    * ⚠ ROUND 214 MEASURED IT AND IT IS NOT THE ANSWER. With oc rounded to the
    * atom, pw64x56w56 timed out at 32 of 56, byte for byte what it does with
    * the pair rounding, so the asymmetry above is real but harmless rather
    * than the fault. It broke nothing either: pw64x41w56 stayed 41 of 41 with
    * its oc_pad moved from 42 to 48, and pw33x64w56, whose oc is already 64,
    * did not move. So the default goes back to the pair, because a change with
    * no evidence behind it only costs weight buffer and clouds the next
    * measurement, and ROCKET_OC_ATOM keeps it reachable.
    */
   unsigned oc_pad = getenv("ROCKET_OC_ODD")  ? oc
                     : getenv("ROCKET_OC_ATOM") ? ALIGN(oc, FEATURE_ATOMIC_SIZE)
                                                : ALIGN(oc, 2);

   R_CNA(0x101c, dw ? (oc * k * k * 2) : (ic_pad * oc_pad * k * k));
   R_CNA(0x1020, (dw ? oc : ic_pad) * k * k);
   R_CNA(0x1024, (k_word << 16) | (dw ? 1 : (oc_pad - 1)));
   R_CNA(0x1028, ((surf * stg_irows) << 16) | (ic_pad - 1));
   R_CNA(0x102c, ((inw - 1) << 16) | (win_irows - 1));
   R_CNA(0x1030, (wbpk << 16) | (ow - 1));
   R_CNA(0x1034, ow * win_orows - 1);
   R_CNA(0x1038, 0x07 | (wnum > 0 ? 0x80000000 : 0));
   R_CNA(0x103c, (surf << 16) | reuse);
   /* CBUF_CON0: stride-2 captures (conv0 and this conv) use 0x10000000, not the
    * generic-path 0x14000000 (the 0x04000000 bit is a stride-1 artifact). */
   /* ROCKET_FC_BANK (Fork C, 2026-07-03): CBUF_CON0 FC_DATA_BANK (bits 8-10) is the
    * data-bank offset. It is 0 (vendor-matched) so a chained layer's data lands in
    * the SAME CBUF bank the previous layer left occupied -> the CNA sees its input
    * window "already staged" and skips the DMA (dt_rd=0 -> zero). This path is the
    * dw/pw (chained) layers only; conv0 uses fill_first_regcmd_rk3576_firstconv. Giving them a
    * DIFFERENT (empty) bank should force a fresh DMA from 0x1088 (which already
    * points at the previous layer's DRAM output). Test: does dt_rd go 0 -> >0? */
   /* ROCKET_WT_BANK (Fork A weight-fetch, 2026-07-04): give the POINTWISE (standard-
    * mode, !dw) chained layers a CBUF WEIGHT_BANK different from the depthwise before
    * them. The pw weight config is byte-identical to the vendor yet the pw weight DMA
    * never fires (wt_rd=0) while the dw's small weights do -- an execution-state skip
    * ("weights already staged"). A fresh (empty) weight bank should force the pw layer
    * to DMA its weights. dw keeps bank 0 (it fetches fine). Test: pw wt_rd 0 -> >0? */
   R_CNA(0x1040, (dw_split ? 0x14000000 : 0x10000000)
                 | ((wnum > 0 && (!tile_jobs || tile_cbuf)) ? task->cbuf_input_row_start * surf : 0)
                 | ((rkt_env_u32("ROCKET_FC_BANK", 0) & 0x7) << 8)
                 | CNA_CBUF_CON0_WEIGHT_BANK(dw ? 0 : rkt_env_u32("ROCKET_WT_BANK", 0)));
   R_CNA(0x1044, (inw << 16) | surf);
   R_CNA(0x1048, 0x0000000b);
   R_CNA(0x104c, 0x00010001);   /* CVT bypass (requant is in DPU OUT_CVT) */
   R_CNA(0x1050, 0x00010001);
   R_CNA(0x1054, 0x00000000);
   R_CNA(0x1058, 0x00000000);
   R_CNA(0x105c, 0x00000000);
   R_CNA(0x1060, 0x00000000);
   R_CNA(0x1064, 0x00000000);
   R_CNA(0x1068, 0x00000000);
   R_CNA(0x106c, 0x00000000);
   R_CNA(0x1070, 0x00000000);
   R_CNA(0x1074, 0x00000000);
   R_CNA(0x1078, ((inw - 1) << 16) | (stg_irows - 1));
   R_CNA(0x107c, ic_pad - 1);
   /* stride-2: depthwise (conv0) uses 0x00000101; a normal conv needs the
    * 0x0202 SURF_STRIDE high field (vendor capture of this k=5 s=2 conv). */
   /* The non-capped single-task dw value 0x01010101 is a
    * mesa invention the vendor NEVER emits -- its tiled dw alternates
    * 0x01000101 (tile0) / 0x01010100 (tile>0).  ROCKET_DW_SURF0 forces the
    * single-task dw to the vendor tile-0 value 0x01000101 to test whether the
    * byte-2 flag gates the depthwise compute (clean: single-task, no multi-
    * task PC confound). */
   /*
    * 0x1080 is the PADDING register, and it is derivable. Compiling vendor
    * .rknn files at chosen geometries on the host (vendor-capture/gen_geom.py)
    * and reading this register back (ladder.py) pins the encoding:
    *
    *   0x1080 = (pad_after_w << 24) | (pad_after_h << 16)
    *          | (pad_before_w << 8) | pad_before_h
    *
    * Direct test at k=5 stride 1 on 80x80, ONNX pads 0/1/2:
    *   pad 0 -> 0x00000000   pad 1 -> 0x01010101   pad 2 -> 0x02020202
    * and the asymmetric pair confirms which half is which: conv2d.onnx
    * (before 1, after 2) gives 0x02020101, the same geometry with symmetric
    * pad 2 (before 2, after 1) gives 0x01010202. The vendor's tiled depthwise
    * gives 0x01000101 on tile 0 and 0x01010100 after it, which is the top pad
    * on the first window and the bottom pad on the last, and nothing in the
    * middle.
    *
    * The ladder this replaces emitted 0x02020101 for every stride-2 conv,
    * which is exactly SAME padding for a 5x5 stride-2 conv. That is
    * conv2d-cal's own padding, taken from the capture it was fitted to, and it
    * is the reason conv2d-cal is the only geometry that has ever computed
    * correctly here: a stride-1 conv got 0 (no padding at all) and every other
    * stride-2 conv got 5x5's.
    *
    * ROCKET_PAD_LADDER=1 restores the old constants as a control.
    */
   uint32_t pad_reg;
   if (getenv("ROCKET_PAD_LADDER")) {
      pad_reg = s == 2 ? (dw ? 0x101 : 0x02020101)
                       : (dw ? (capped ? (wnum > 0 ? 0x01010100 : 0x01000101)
                                       : (getenv("ROCKET_DW_SURF0")
                                              ? 0x01000101 : 0x01010101))
                             : 0);
   } else {
      /*
       * rkt_split_tasks already computes these per task, with the windowing the
       * vendor's tiled depthwise shows: pad_top only on the first row window,
       * pad_bottom only on the last. Until now the RK3576 path ignored them and
       * only the legacy RK3588 PAD_CON0 emit used them at all.
       */
      pad_reg = (task->pad_right << 24) | (task->pad_bottom << 16) |
                (task->pad_left << 8) | task->pad_top;
   }
   R_CNA(0x1080, pad_reg);
   /*
    * CNA pad value = input_zero_point - 0x80 (the value the CMAC sees for padded taps,
    * so a padded tap contributes 0 like tflite SAME padding). This was hardcoded to
    * 0xffffff80 (-128), which is correct ONLY for in_zp=0 (image input, e.g. vendor
    * conv0) and pads with the wrong value for any in_zp!=0 -> the output border ring was
    * wrong (the entire ~6% residual on conv2d-cal, in_zp=128 -> should be 0).
    */
   R_CNA(0x1084, getenv("ROCKET_PAD_CON")
                    ? rkt_env_u32("ROCKET_PAD_CON", 0)
                    : (uint32_t)((int32_t)task->input_zero_point - 0x80));
   R_CNA(0x1088, feature_addr);
   R_CNA(0x108c, 0x000f000f);
   R_CNA(0x1090, inw * 4);
   R_CNA(0x1094, inw * full_inh);
   R_CNA(0x1098, (inw * stg_irows + 3) & ~3u);
   R_CNA(0x109c, 0x00000000);
   R_CNA(0x1100, 0x00000000);
   R_CNA(0x1104, 0x00000000);
   R_CNA(0x1110, weight_addr);
   R_CNA(0x1140, 0x00000000);
   R_CNA(0x1144, 0x00000000);
   R_CNA(0x118c, ((inw - 1) << 16) | (full_inh - 1));

   /* CORE */
   R_CORE(0x3018, 0x10000000 | (dw ? 0x0a : 0x01));
   R_CORE(0x301c, (dpu_lines << 16) | (ow - 1));
   R_CORE(0x3020, oc - 1);
   R_CORE(0x3024, 0x00000000);

   /* DPU */
   R_DPU(0x400c, 0x40000004 | (dw ? 0x08 : 0));
   R_DPU(0x4010, 0x00000000);
   R_DPU(0x4014, 0x00000000);
   R_DPU(0x4018, output_addr);
   R_DPU(0x401c, ow * full_oh);
   R_DPU(0x4020, ow - 1);
   R_DPU(0x4024, dpu_lines);
   R_DPU(0x4028, 0x00000000);
   R_DPU(0x402c, oc - 1);
   R_DPU(0x4030, ((oc - 1) << 16) | (dw ? 0x0310 : 0x0710));
   R_DPU(0x4034, (dpu_lines << 16) | (ow - 1));
   R_DPU(0x4038, dw ? 0x00100092 : 0x00120080);
   R_DPU(0x403c, 0x00000000);
   /*
    * DPU 0x4044, one bit, and it is one for a regular conv and zero for a
    * depthwise. That difference has the shape of the residual.
    *
    * Modelling the requant offline against the CPU reference, with the exact
    * accumulator these models produce, splits the three of them cleanly:
    *
    *   mn_dw1      board 85.50% exact, all low | half-up 99.97% | TRUNCATE 84.41%, all low
    *   conv2d-cal  board 99.99% exact, none low | HALF-UP 99.98% | truncate 75.42%, all low
    *
    * So the regular path rounds the final shift half up and the depthwise path
    * truncates it, and the only single-bit register that tracks that split is
    * this one. ROCKET_DPU_4044 forces it either way on both paths.
    */
   R_DPU(0x4044, rkt_env_u32("ROCKET_DPU_4044", dw ? 0x00000000 : 0x00000001));
   R_DPU(0x4048, 0x80000000);
   R_DPU(0x404c, 0x7fffffff);
   /*
    * 0x4050 depends on the output channel count. Compiling vendor .rknn at ten
    * output channel counts from 16 to 160 with everything else held fixed
    * (vendor-capture/gen_geom.py) gives 0x80011111 for every multiple of 32 and
    * 0x80011011 for every count that is 16 more than one, 10 out of 10.
    *
    * ⚠ The "last 32-channel group is only half full" reading of that bit is the
    * oc % 32 form and it is WRONG; the block further down corrects it. The bit
    * follows the PARITY of DIV_ROUND_UP(oc, 16), which this sweep could not
    * tell apart because every count it covered is a multiple of 16.
    *
    * The constant here was the 128-channel value, so it was right for
    * conv2d-cal and wrong for every conv with 16, 48, 80, 112 or 144 output
    * channels. ROCKET_DPU4050_CONST=1 restores it as a control.
    */
   /*
    * The depthwise value is NOT a constant either: its SIZE_E_2 field, bits
    * 10 to 8, counts 16-channel atomics.
    *
    * Compiling vendor .rknn files at ten channel counts from 16 to 1024 and
    * reading 0x4050 out of each gives 0, 1, 2, 3, 0, 1, 2, 3, 3, 3 in that
    * field for 16, 32, 48, 64, 80, 96, 112, 128, 256 and 1024, which is
    *
    *     SIZE_E_2 = (DIV_ROUND_UP(oc, 16) - 1) & 3
    *
    * on all ten. Seven of those were fitted and three were PREDICTED before
    * being compiled: 16 and 80 give 0, a value the fitted points never showed,
    * and 112 gives 2.
    *
    * The REASON, which Igor Paunovic derived from the padding and which the
    * mask above only restates: depthwise pads the output channels to 64, so the
    * last bank holds one to four 16-channel atoms, and SIZE_E_2 is that count
    * minus one. Checked against all 13 depthwise models on disk, 13 of 13,
    * including the three counts above that were predicted rather than fitted.
    *
    * This driver hardcoded 0x00013133, which is the 32 channel case, so every
    * depthwise with a channel count outside 32, 96, 160 and so on was
    * configured with the wrong one.
    *
    * ROCKET_DW_OW_CFG forces a value, and setting it to 0x00013133 restores
    * the old constant as the control.
    */
   uint32_t dw_ow = 0x00013033 |
                    ((uint32_t)((DIV_ROUND_UP(oc, 16) - 1) & 3) << 8);

   /*
    * ⚠ AND THE oc % 32 FORM WAS FITTED ON MULTIPLES OF 16 ONLY, which is every
    * count the vendor sweep covered. It is the atomic count's parity that the
    * bit follows, and the two agree on all ten fitted points:
    *
    *     DIV_ROUND_UP(oc, 16) even  ->  0x80011111
    *
    * They disagree only where oc is neither a multiple of 32 nor of 16, and the
    * board says the parity form is the right one there. pw64x56w56 has oc 56,
    * DIV_ROUND_UP(56,16) = 4, and it is the one shape that times out under the
    * modulo form. charsiu, which computes 56 output channels over 3136 rows
    * correctly, emits 0x80011111 unconditionally, and with Mesa's geometry
    * reshaped to match charsiu's exactly, the two streams differ in this ONE
    * register and nothing else but addresses and the requant triple.
    *
    * Verified offline that the two forms are identical at 16, 32, 48, 64, 80,
    * 96, 112, 128, 144 and 160, so nothing the vendor sweep measured moves, and
    * on this board only oc 56 changes: 41, 64 and 128 all keep their value.
    *
    * ⚠ AND THE VENDOR'S OWN COMPILER SAYS THE SAME THING, at the same count.
    * Scoring both forms against all 81 regular .rknn on disk gives the parity
    * form 0 wrong and the modulo form 1 wrong, and the single point they
    * disagree on in that corpus is ocp56 -- oc 56, ic 64, 56x56, k 1, stride 1
    * -- which the toolkit compiles to 0x80021111, SIZE_E_2 = 1, the parity
    * answer. Every other model has an oc where the two agree, which is why the
    * original ten point sweep could not choose. The board and the toolkit now
    * pick out the same discriminating count independently.
    *
    * ROCKET_DPU4050_MOD32 restores the modulo form.
    */
   /*
    * ROCKET_DPU4050 replaces the whole word, which is what the single field
    * sweep needs and neither of the two knobs below can do.
    *
    * Against registers.xml this driver's 0x80011111 differs from upstream's
    * 0x124 in five fields nobody has explained: RGP_CNTER 8, RESERVED_0 34,
    * SIZE_E_1 0, SIZE_E_0 4 and OW_SRC 1. Only SIZE_E_2 separates the two
    * values this driver picks between. The five came from vendor captures and
    * have never been varied one at a time. I told a reviewer that a value
    * nobody can explain is a value nobody should be asked to review, then
    * opened the merge request carrying all five, so this is the sweep that owes
    * him an answer.
    *
    * ROUND 260 RAN IT. Each field moved to upstream's value on its own with the
    * other four left alone, on conv2d-cal at 128 output channels and
    * pw64x88w56 at 88, three baselines with no drift between them:
    *
    *   RGP_CNTER  8 -> 0   wrong output, 0 of 128 and 14 of 88, maxdiff 255,
    *                       and no hang, so this one is purely arithmetic
    *   RESERVED_0 34 -> 0  output identical to the baseline on both, but the
    *                       job times out. Load bearing for completion only.
    *                       ⚠The score is printed after the timeout, so treat
    *                       the hang as the result and the number as colour.
    *   SIZE_E_1   0 -> 1   identical on both, no hang. NOT load bearing.
    *   SIZE_E_0   4 -> 1   wrong output and a timeout
    *   OW_SRC     1 -> 0   wrong output and a timeout
    *
    * Upstream's whole 0x124 times out, which is the control that had to break.
    * Every timeout landed inside the entry that set the value and the health
    * check recovered after each, so none of it is contamination from the entry
    * before.
    *
    * Four of five are load bearing, and SIZE_E_1 is not -- but "left at 0
    * because two shapes is not every shape" was weaker than the truth.
    *
    * Decoding 0x4050 out of all 94 vendor .rknn on disk (oc 4 to 1024, ic 3 to
    * 1024, 1x1 to 224x224, k 1/3/5, stride 1 and 2) splits it exactly:
    *
    *   SIZE_E_0 = 4   in all 94, it never moves
    *   SIZE_E_1 = 0   in all 81 regular models
    *            = 1   in all 13 depthwise models
    *
    * So SIZE_E_1's axis is the depthwise flag, not the output channel count,
    * and no oc can be the shape that leans on it.
    *
    * ⚠ AND UPSTREAM'S 1 IS NOT ITS DEPTHWISE VALUE, which this comment claimed
    * for several revisions. All four values, read off the emitters rather than
    * inferred: upstream writes SIZE_E_1 = 1 on a regular convolution and 3 on a
    * depthwise one (0x124 and 0x36c, since the field is bits 7:5), while the
    * vendor writes 0 and 1. So the two disagree on BOTH, and upstream's regular
    * 1 merely happens to equal the vendor's depthwise 1 -- which is the
    * coincidence the old sentence mistook for an explanation. 0 is what the
    * vendor emits on every regular conv, which is what this emits.
    */
   {
      uint32_t ow_cfg = dw ? rkt_env_u32("ROCKET_DW_OW_CFG", dw_ow)
                           : (getenv("ROCKET_DPU4050_CONST")
                              || (getenv("ROCKET_DPU4050_MOD32")
                                     ? (oc % 32) == 0
                                     : (DIV_ROUND_UP(oc, FEATURE_ATOMIC_SIZE) & 1) == 0)
                                 ? 0x80011111 : 0x80011011);

      R_DPU(0x4050, rkt_env_u32("ROCKET_DPU4050", ow_cfg));
   }
   /*
    * BS_CFG (0x4040): the RK3576 emitter never set this, so BS_RELU_BYPASS (bit 6)
    * defaults to 0 -> the BS stage applies a RELU, clamping the negative half of a
    * conv WITHOUT a fused activation to out_zp (output min pinned at out_zp in every
    * run, masking everything else). For fused_activation==NONE the RELU must be
    * bypassed. ROCKET_BS_CFG lets us sweep the exact value (bit6=RELU_BYPASS,
    * bit4=MUL_BYPASS, bit1=ALU_BYPASS, bits16-19=ALU_ALGO) to find the safe one that
    * keeps the bias(ALU)/scale(MUL) path working while bypassing the RELU.
    */
   {
      const char *bscfg = getenv("ROCKET_BS_CFG");
      if (bscfg)
         R_DPU(0x4040, (uint32_t)strtoul(bscfg, NULL, 0));
   }
   R_DPU(0x4058, 0x80000000);
   R_DPU(0x405c, 0x7fffffff);
   R_DPU(0x4060, 0x00000903);
   R_DPU(0x406c, 0x80000000);
   R_DPU(0x4070, 0x7fffffff);
   R_DPU(0x4074, 0x80000000);
   R_DPU(0x4078, 0x7fffffff);
   R_DPU(0x407c, 0x010041c1);
   R_DPU(0x4080, 0x00000000);
   R_DPU(0x4084, 0x00000001);
   R_DPU(0x4088, 0x80000000);
   R_DPU(0x408c, 0x7fffffff);
   R_DPU(0x4090, 0x00000000);
   R_DPU(0x4094, 0x00000000);
   R_DPU(0x409c, 0x00000000);
   R_DPU(0x40a4, 0x80000000);
   R_DPU(0x40a8, 0x7fffffff);
   {
      /*
       * OUT_CVT offset override (additive, in output units). After dropping the
       * 0x80 from A the output sits ~0x80 too high (min
       * clips at out_zp, the negative half lost) -- the requant offset must
       * re-align to out_zp. ROCKET_OUT_OFFSET=N forces it to test that.
       */
      const char *oo = getenv("ROCKET_OUT_OFFSET");
      R_DPU(0x40ac, oo ? (uint32_t)atoi(oo) : (uint32_t)out_offset);
   }
   R_DPU(0x40b0, cvt_scale);                      /* OUT_CVT scale */
   {
      /*
       * requant-vs-MAC diagnostic knob. ROCKET_OUT_SHIFT_ABS=N forces the OUT_CVT
       * shift to an ABSOLUTE N (small N = max amplify, no negative-wrap risk),
       * to decide whether the zero-rail is a non-zero MAC crushed by requant
       * (output lights up as the shift drops) or a genuine empty MAC (stays out_zp
       * across the whole sweep). Prints the computed shift for reference only
       * when that knob or ROCKET_PRINT_SHIFT is set: an application using the
       * delegate gets one line per operation on stderr otherwise.
       */
      const char *abs_s = getenv("ROCKET_OUT_SHIFT_ABS");
      uint32_t shift_val =
         abs_s ? (uint32_t)atoi(abs_s) : (shift - 1 + rkt_out_shift_add());
      if (abs_s || getenv("ROCKET_PRINT_SHIFT"))
         fprintf(stderr,
                 "rocket: OUT_CVT computed_shift=%d scale=0x%x -> emitting shift=%u\n",
                 (int)shift - 1, cvt_scale, shift_val);
      R_DPU(0x40b4, shift_val); /* OUT_CVT shift (+0x80 de-scale) */
   }
   R_DPU(0x40b8, ow * ((dw ? 4 : 2) * full_oh - win_orows));
   R_DPU(0x40bc, 0x00000000);
   R_DPU(0x40c0, 0x04440100);
   R_DPU(0x40c8, 0x00000000);
   R_DPU(0x40cc, 0x00000000);
   R_DPU(0x40d0, 0x0040ffff);
   for (uint32_t r = 0x4100; r <= 0x4120; r += 4)
      R_DPU(r, 0x00000000);
   R_DPU(0x4130, 0x00000000);
   for (uint32_t r = 0x4140; r <= 0x4154; r += 4)
      R_DPU(r, 0x00000000);
   R_DPU(0x4160, 0x00000000);
   R_DPU(0x4170, 0x00000000);
   R_DPU(0x4174, 0x00000000);
   R_DPU(0x4184, 0x00000000);
   R_DPU(0x4188, 0x00000000);
   R_DPU(0x418c, 0x00000000);
   R_DPU(0x4190, 0x00000000);
   R_DPU(0x4194, 0x00000000);

   /* DPU_RDMA */
   R_RDMA(0x500c, ow - 1);
   R_RDMA(0x5010, dpu_lines);
   R_RDMA(0x5014, oc - 1);
   R_RDMA(0x5018, 0x00000000);
   if (getenv("ROCKET_RK3588_SDP")) {
      /*
       * RK3588 SDP mode (the experiment): BRDMA reads ONLY the per-channel int32
       * bias (Tomeu's RK3588 derivable buffer, via the ROCKET_RK3588_SDP path in
       * rkt_fill_biases), DATA_USE=1, and we deliberately do NOT program the 0x5024
       * second buffer -> the value-dependent float surface is never read. Tests
       * whether RK3576 needs it at all, or whether (like RK3588) bias-only + OUT_CVT
       * computes int8 correctly. Tomeu's RK3588 runs int8 MobileNet byte-correct
       * with exactly this (BRDMA_DATA_USE(1), no second buffer).
       */
      R_RDMA(0x501c, 0x00000002); /* BRDMA_DATA_USE(1) = ALU/bias only */
      R_RDMA(0x5020, bias_addr);
      /* deliberately NOT setting 0x5024 (no float-surface second buffer) */
   } else {
      R_RDMA(0x501c, dw ? 0x0510 : 0x0710);
      R_RDMA(0x5020, bias_addr);
      /* Second SDP operand points just past the per-channel record table and
       * the fp16 scale table; it lands in the zeroed pad of the bias bo. The
       * record table is DIV_ROUND_UP(oc,8)*64 bytes for a regular conv and
       * DIV_ROUND_UP(oc,8)*2*48 for a depthwise, which is why the size comes
       * from rkt_coef_table_bytes() rather than from *64 here. */
      /*
       * The second operand sits PAST the per-channel fp16 scale table, not on
       * it. The runtime capture puts 0x5020 at the A/B/C table, then oc fp16
       * scale entries, then 0x5024: for 32 output channels the vendor's
       * 0x5020 to 0x5024 delta is 320 bytes, which is 256 of table plus 64 of
       * scales. This line computes that same 320: it used to stop at 256, and
       * it now adds rkt_scale_table_bytes(). The scale table fills those
       * entries, so the pointer has to clear them.
       */
      /*
       * ⚠ ROCKET_SCALE_PTR is SEPARATE from ROCKET_SCALE_TABLE on purpose.
       * Round 46 changed both together, writing the fp16 table AND moving this
       * pointer past it, and the shapes that already worked went from 128/128
       * to 0/128. Two changes, one result, nothing learned. They are two knobs
       * now so each can be attributed.
       */
      /*
       * The table in front of the fp16 entries is a different size for a
       * depthwise layer: 48 byte records rather than 64, and twice as many of
       * them. rkt_coef_table_bytes() is what rkt_fill_biases() lays the buffer
       * out with, so this pointer is computed from the same expression instead
       * of repeating the regular conv's arithmetic here.
       */
      R_RDMA(0x5024, bias_addr + rkt_coef_table_bytes(dw, oc) +
                     (getenv("ROCKET_SCALE_OFF") ? 0
                                                 : rkt_scale_table_bytes(oc)));
   }
   R_RDMA(0x5028, 0x00000000);
   R_RDMA(0x502c, 0x00000000);
   R_RDMA(0x5030, 0x00000000);
   R_RDMA(0x5034, 0x00000041);
   R_RDMA(0x5038, 0x00000000);
   R_RDMA(0x5040, 0x00000000);
   R_RDMA(0x5044, dw ? 0x40000012 : 0x40000010);
   R_RDMA(0x5048, 0x00000000);
   R_RDMA(0x504c, 0x00000000);
   R_RDMA(0x5064, 0x00000000);
   R_RDMA(0x506c, 0x00000000);
   R_RDMA(0x5078, 0x00000000);
   R_RDMA(0x507c, 0x00000000);

   /*
    * The add fused into this conv (lower_add_rk3576): the element-wise
    * stage adds the other operand, read by the ERDMA and converted to the
    * accumulator's units, before the output conversion. The words are the
    * vendor's element-wise ones (vendor-capture/ew); the conversion is the
    * one rounds 554-557 measured exact on the ERDMA side:
    *
    *   ew_acc = ((ew - z_ew) * S) >> k,   S = s_ew / s_acc * 2^k,
    *
    * with s_acc = s_in * s_w, k the largest that keeps S in 15 bits (S is
    * signed 16). The row windows offset the operand exactly as they offset
    * the output. ROCKET_EWF_KADJ adds to k (a power-of-two check on s_acc).
    */
   if (operation->ew_fused) {
      uint32_t ew_addr =
         rkt_get_tensor(subgraph, operation->add_tensor)->phys_addr +
         task->output_offset;
      int z_ew = (int)operation->add_zero_point - 0x80;
      double t = operation->add_scale /
                 ((double)task->input_scale * task->weights_scale);
      int k = 31;
      while (k > 0 && lround(t * ldexp(1.0, k)) > 0x7fff)
         k--;
      uint32_t S = (uint32_t)lround(t * ldexp(1.0, k));
      if (S > 0x7fff)
         S = 0x7fff;
      k += rkt_env_i32("ROCKET_EWF_KADJ", 0);
      if (getenv("ROCKET_EW_DEBUG"))
         fprintf(stderr, "rocket: ewf task %u t=%f S=0x%x k=%d z_ew=%d\n",
                 task_num, t, S, k, z_ew);
      R_DPU(0x407c, rkt_env_u32("ROCKET_EWF_CFG", 0x8002c0c0));
      R_DPU(0x4080, (uint32_t)(-z_ew));
      R_DPU(0x4084, ((uint32_t)k << 16) | S);
      R_RDMA(0x5034, 0x40000044);
      R_RDMA(0x5038, ew_addr);
      R_RDMA(0x5040, ow * full_oh);
   }

   /*
    * ROCKET_REG_SET, a general late override: "0x4060=0x902,0x40d0=0x40ffff".
    *
    * Emitted AFTER everything else, so the last write wins and any register in
    * the stream can be asked a question from the boot script instead of from a
    * rebuild. The target is taken from the address, the same way the emitters
    * above pick it: 0x1xxx CNA, 0x3xxx CORE, 0x4xxx DPU, 0x5xxx RDMA.
    *
    * Written for the output clamp hunt. Round 219 measured that the requant
    * result never goes below zero: on a middle zero point model the whole
    * negative half of every surface lands on exactly out_zp, and on a zero
    * point model the same clamp is invisible because the model's own range
    * starts there. Mesa's stream is byte identical to the vendor's linear
    * configuration at every DPU register including all five clamp bound pairs,
    * so whatever clamps is not something that has been read yet, and asking
    * costs a flash per register without this.
    */
   {
      const char *set = getenv("ROCKET_REG_SET");
      char *dup = set ? strdup(set) : NULL, *save = NULL, *tok;
      for (tok = dup ? strtok_r(dup, ",", &save) : NULL; tok;
           tok = strtok_r(NULL, ",", &save)) {
         char *eq = strchr(tok, '=');
         if (!eq)
            continue;
         *eq = 0;
         uint32_t reg = (uint32_t)strtoul(tok, NULL, 0);
         uint32_t val = (uint32_t)strtoul(eq + 1, NULL, 0);
         uint32_t tgt = (reg & 0xf000) == 0x1000 ? 0x201
                        : (reg & 0xf000) == 0x3000 ? 0x801
                        : (reg & 0xf000) == 0x4000 ? 0x1001
                        : (reg & 0xf000) == 0x5000 ? 0x2001 : 0;
         if (!tgt) {
            fprintf(stderr, "rocket: REG_SET 0x%x has no target, skipped\n", reg);
            continue;
         }
         fprintf(stderr, "rocket: REG_SET tgt %04x reg %04x = %08x\n",
                 tgt, reg, val);
         emit_raw(regs, tgt, reg, val);
      }
      free(dup);
   }

   /*
    * ROCKET_NEXTPTR (RK3576 next-pointer experiment). Emit the RK3588-style trailer
    * -- two PC-register slots, PC next-data-ADDRESS (0x10) + next-data-AMOUNT -- right
    * before the op_en, so the whole-graph packer can chain each task to the next by
    * patching them (rkt_pack_graph_regcmd). Tests whether the RK3576 PC follows
    * next-pointers (RK3588's mechanism) rather than only task_number auto-striding,
    * which walls (task_number>=2: only the cold-start task commits). Placeholders
    * (0) here; the packer fills next-addr/amount. Off by default (path unchanged).
    */
   if (getenv("ROCKET_NEXTPTR")) {
      EMIT(REG_PC_BASE_ADDRESS, 0);
      EMIT(REG_PC_REGISTER_AMOUNTS, 0);
   }

   /*
    * Engage the units. The broadcast op_en (0x81/0x08/0x1d) writes the PC's OWN
    * PC_OPERATION_ENABLE and RESTARTS the PC mid-stream, engaging the units before
    * the geometry is committed -> they run on an empty window (board: ds0_first=-1,
    * core wt_rd=0, MAC=0). Fully stripping it lets the geometry latch (ds0_first=0,
    * ds0=0x190) but the kernel's single 0x1 pulse never engages the units
    * (exec_ever=0). So engage each unit at its OWN OP_EN (CNA 0x1008 / CORE 0x3008 /
    * DPU 0x4008 / RDMA 0x5008) with the 0x1d enable mask: this engages AND completes
    * the units (the broadcast's full enable) WITHOUT touching the PC's 0x08, so the
    * committed geometry survives. (Same mechanism rkt_ml.c uses for the packed path.)
    */
   if (getenv("ROCKET_STRIP_OPEN")) {
      /* test: kernel-pulse only -- latches geometry but units never engage */
   } else if (getenv("ROCKET_BCAST_OPEN")) {
      emit_raw(regs, 0x81, REG_PC_OPERATION_ENABLE, 0x1d); /* legacy: restarts PC */
   } else {
      uint32_t uo = getenv("ROCKET_UNIT_OPEN")
                       ? (uint32_t)strtoul(getenv("ROCKET_UNIT_OPEN"), NULL, 0) : 0x1d;
      if (getenv("ROCKET_REV_OPEN")) {
         /* NVDLA programming guide: op_enable MUST be issued in REVERSE (data-flow)
          * order -- downstream units enabled first so the pipeline is ready before
          * the input DMA starts feeding (CONV_ACC->..->CONV_DMA). mesa emitted the
          * forward order (CNA input first), which leaves the multi-task executers
          * enabled-but-never-running (exec_ever=0x0). Reverse: DPU/RDMA (output) ->
          * CORE (MAC) -> CNA (input) last. */
         emit_raw(regs, 0x1001, 0x4008, uo);  /* DPU  OP_EN (output, first) */
         emit_raw(regs, 0x2001, 0x5008, uo);  /* RDMA OP_EN */
         emit_raw(regs, 0x801, 0x3008, uo);   /* CORE OP_EN (MAC) */
         emit_raw(regs, 0x201, 0x1008, uo);   /* CNA  OP_EN (input, LAST) */
      } else {
         emit_raw(regs, 0x201, 0x1008, uo);   /* CNA  OP_EN */
         emit_raw(regs, 0x801, 0x3008, uo);   /* CORE OP_EN */
         emit_raw(regs, 0x1001, 0x4008, uo);  /* DPU  OP_EN */
         emit_raw(regs, 0x2001, 0x5008, uo);  /* RDMA OP_EN */
      }
   }

#undef R_CNA
#undef R_CORE
#undef R_DPU
#undef R_RDMA
}

static void
fill_first_regcmd(struct rkt_ml_subgraph *subgraph,
                  const struct rkt_operation *operation,
                  struct util_dynarray *regs, unsigned task_num)
{
   struct split_task *task =
      util_dynarray_element(&operation->tasks, struct split_task, task_num);
   unsigned num_tasks =
      util_dynarray_num_elements(&operation->tasks, struct split_task);
   unsigned output_zero_point = task->output_zero_point;
   unsigned weights_zero_point = task->weights_zero_point;
   unsigned offset = output_zero_point - 0x80;

   /*
    * ROCKET_FP16 (a8w16 experiment, run-once diagnostic). rkt_coefs.c dequantises
    * the int8 weights to real-valued fp16 (bypassing the value-dependent int8 SDP
    * coefficient blob). The regcmd half is wired here: PROC_PRECISION=2 (fp16) on
    * the CNA + CORE MAC, and OUT_CVT drops the weights_scale (already baked into the
    * fp16 weights) so the requant is the derivable in_sc/out_sc.
    *
    * The input activation stays uint8 (it arrives at RUNTIME, so mesa cannot pre-
    * convert it at compile time) -> this is an a8w16 MAC, NOT the vendor's captured
    * a16w4. Whether the RK3576 CMAC accepts a8w16 is UNKNOWN; that is what this one
    * run decides: structured/non-zero output = a8w16 engages (next: add the per-
    * channel -in_zp*Sum(w_real) bias); zero-rail = HW needs a16w16 (fp16 input),
    * which requires a runtime input-convert pass (the multi-day port, out of scope).
    * Weight path already gates on !depthwise; mirror that here.
    */
   bool fp16 = getenv("ROCKET_FP16") && !operation->depthwise;

   /*
    * PP_CLEAR fires at the END of this regcmd (just before 0x0041), after all
    * shadow registers have been written.  This ensures each job triggers its
    * OWN task rather than the previous job's task (which was the 1-task PP
    * delay bug: PP_CLEAR at the start fired the previous job's shadow, meaning
    * the last task never ran because no subsequent job existed to fire it).
    *
    * POINTER=0 throughout: PRODUCER=Group 0, config lands in Group 0, and
    * PP_CLEAR fires Group 0 (CONSUMER=0) with the current task's params.
    */
   uint32_t con0 = CNA_CBUF_CON0_WEIGHT_BANK(task->weights_banks) |
                   CNA_CBUF_CON0_DATA_BANK(task->input_banks);
   if (task_num > 0 && operation->reuse_weights_cbuf &&
       getenv("ROCKET_TILE_JOBS") == NULL)  /* Path B: each tile stages own weights */
      con0 |= CNA_CBUF_CON0_WEIGHT_REUSE(1);

   EMIT(REG_CNA_CBUF_CON0, con0);

   /*
    * RK3576 CNA registers the RK3588-era path omits entirely (found by testing
    * the board's working register sequence). These are layer-independent:
    *   CLK_GATE(0x1090)=0x2a -- disable clock-gating on the CNA CBUF/CS/CSC
    *     compute sub-blocks. Left at the 0 default the CNA accepts config and
    *     op_en but its datapath stays clock-gated and the executer never runs
    *     (configured + enabled but PENDING forever). This is the engage gate.
    *   0x101c=0x600, 0x108c=0x000f000f -- the other fixed CNA setup words the
    *     working sequence always writes.
    */
   EMIT(REG_CNA_CLK_GATE, 0x2a);
   emit_raw(regs, 0x201, 0x101c, 0x600);
   emit_raw(regs, 0x201, 0x108c, 0x000f000f);
   /*
    * PROOF TEST (first conv 3->32 values from the working sequence): the rest of
    * the CNA registers the RK3588-era path omits. These are layer-DEPENDENT
    * (hardcoded here for the first conv only -- generalise later). Now that the
    * executer actually runs (PC_DMA descriptor dispatch), these data-path regs
    * matter: without them the CNA "runs" but stages/reads no feature data.
    */
   emit_raw(regs, 0x201, 0x1018, 0x40000404);
   emit_raw(regs, 0x201, 0x103c, 0x000f0000);
   emit_raw(regs, 0x201, 0x1048, 0x000e38e0);
   emit_raw(regs, 0x201, 0x106c, 0x00000000);
   emit_raw(regs, 0x201, 0x1094, 0x000024c0);
   emit_raw(regs, 0x201, 0x1098, 0x000024c0);
   emit_raw(regs, 0x201, 0x109c, 0x00000000);
   emit_raw(regs, 0x201, 0x118c, 0x000e000d);

   EMIT(REG_CNA_DCOMP_REGNUM, 0);
   EMIT(REG_CNA_DCOMP_CTRL, 0);

   uint32_t con1 = 0x0;
   if (task->input_channels_real == 1) {
      con1 |= CNA_CONV_CON1_NONALIGN_DMA(1) | CNA_CONV_CON1_GROUP_LINE_OFF(1) |
              CNA_CONV_CON1_ARGB_IN(8);
   }

   if (operation->depthwise)
      con1 |= CNA_CONV_CON1_CONV_MODE(3);

   /* fp16 MAC precision (a8w16): IN_PRECISION stays 0 (uint8 input). */
   if (fp16)
      con1 |= CNA_CONV_CON1_PROC_PRECISION(2);

   EMIT(REG_CNA_CONV_CON1, con1);

   /* Re-arm A: keep POINTER=0 so subsequent writes go to Group 0 shadow. */
   EMIT(REG_CNA_S_POINTER, CNA_S_POINTER_POINTER_PP_MODE(1) |
                              CNA_S_POINTER_EXECUTER_PP_EN(1) |
                              CNA_S_POINTER_POINTER_PP_EN(1));
   EMIT(REG_DPU_S_POINTER, DPU_S_POINTER_POINTER_PP_MODE(1) |
                              DPU_S_POINTER_EXECUTER_PP_EN(1) |
                              DPU_S_POINTER_POINTER_PP_EN(1));
   EMIT(REG_DPU_RDMA_RDMA_S_POINTER,
        DPU_RDMA_RDMA_S_POINTER_POINTER_PP_MODE(1) |
           DPU_RDMA_RDMA_S_POINTER_EXECUTER_PP_EN(1) |
           DPU_RDMA_RDMA_S_POINTER_POINTER_PP_EN(1));
   EMIT(REG_CNA_CONV_CON1, con1);

   EMIT(REG_CNA_CONV_CON2,
        CNA_CONV_CON2_FEATURE_GRAINS(
           50 + task->stride_y + 1)); /* Magic: Seems to pass the most tests */
   EMIT(REG_CNA_CONV_CON3, CNA_CONV_CON3_CONV_X_STRIDE(task->stride_x) |
                              CNA_CONV_CON3_CONV_Y_STRIDE(task->stride_y));
   EMIT(REG_CNA_DATA_SIZE0,
        CNA_DATA_SIZE0_DATAIN_WIDTH(task->input_width) |
           CNA_DATA_SIZE0_DATAIN_HEIGHT(task->input_height));

   EMIT(REG_CNA_DATA_SIZE1,
        CNA_DATA_SIZE1_DATAIN_CHANNEL_REAL(task->input_channels_real - 1) |
           CNA_DATA_SIZE1_DATAIN_CHANNEL(task->input_channels));

   EMIT(REG_CNA_DATA_SIZE2, CNA_DATA_SIZE2_DATAOUT_WIDTH(task->output_width));
   EMIT(REG_CNA_DATA_SIZE3, CNA_DATA_SIZE3_DATAOUT_ATOMICS(task->atomic_count));
   EMIT(REG_CNA_WEIGHT_SIZE0, task->weights_width * task->weights_height *
                                 task->input_channels * task->weights_kernels);
   EMIT(REG_CNA_WEIGHT_SIZE1,
        task->weights_width * task->weights_height * task->input_channels);
   EMIT(REG_CNA_WEIGHT_SIZE2,
        CNA_WEIGHT_SIZE2_WEIGHT_WIDTH(task->weights_width) |
           CNA_WEIGHT_SIZE2_WEIGHT_HEIGHT(task->weights_height) |
           CNA_WEIGHT_SIZE2_WEIGHT_KERNELS(task->weights_kernels));

   EMIT(REG_CNA_CBUF_CON0, con0);

   /* Re-arm C: keep POINTER=0, remaining CNA config stays in Group 0. */
   EMIT(REG_CNA_S_POINTER, CNA_S_POINTER_POINTER_PP_MODE(1) |
                              CNA_S_POINTER_EXECUTER_PP_EN(1) |
                              CNA_S_POINTER_POINTER_PP_EN(1));

   /*
    * Re-emit geometry defensively in case any intermediate write drifted
    * POINTER.  All writes land in Group 0 shadow (POINTER=0 from Re-arm C).
    */
   EMIT(REG_CNA_CONV_CON2,
        CNA_CONV_CON2_FEATURE_GRAINS(50 + task->stride_y + 1));
   EMIT(REG_CNA_CONV_CON3, CNA_CONV_CON3_CONV_X_STRIDE(task->stride_x) |
                              CNA_CONV_CON3_CONV_Y_STRIDE(task->stride_y));
   EMIT(REG_CNA_DATA_SIZE0,
        CNA_DATA_SIZE0_DATAIN_WIDTH(task->input_width) |
           CNA_DATA_SIZE0_DATAIN_HEIGHT(task->input_height));
   EMIT(REG_CNA_DATA_SIZE1,
        CNA_DATA_SIZE1_DATAIN_CHANNEL_REAL(task->input_channels_real - 1) |
           CNA_DATA_SIZE1_DATAIN_CHANNEL(task->input_channels));
   EMIT(REG_CNA_DATA_SIZE2, CNA_DATA_SIZE2_DATAOUT_WIDTH(task->output_width));
   EMIT(REG_CNA_DATA_SIZE3, CNA_DATA_SIZE3_DATAOUT_ATOMICS(task->atomic_count));
   EMIT(REG_CNA_WEIGHT_SIZE0, task->weights_width * task->weights_height *
                                 task->input_channels * task->weights_kernels);
   EMIT(REG_CNA_WEIGHT_SIZE1,
        task->weights_width * task->weights_height * task->input_channels);
   EMIT(REG_CNA_WEIGHT_SIZE2,
        CNA_WEIGHT_SIZE2_WEIGHT_WIDTH(task->weights_width) |
           CNA_WEIGHT_SIZE2_WEIGHT_HEIGHT(task->weights_height) |
           CNA_WEIGHT_SIZE2_WEIGHT_KERNELS(task->weights_kernels));

   EMIT(REG_CNA_CBUF_CON1, CNA_CBUF_CON1_DATA_ENTRIES(task->input_data_entries));

   if (task->input_channels_real == 1) {
      unsigned truncate = 14;
      unsigned scale = 16384;
      unsigned offset = 65408;

      if (operation->addition_input || operation->add_tensor != -1) {
         truncate = 15;
         scale = 32388;
      }

      EMIT(REG_CNA_CVT_CON0, CNA_CVT_CON0_CVT_TRUNCATE_3(truncate) |
                                CNA_CVT_CON0_CVT_TRUNCATE_2(truncate) |
                                CNA_CVT_CON0_CVT_TRUNCATE_1(truncate) |
                                CNA_CVT_CON0_CVT_TRUNCATE_0(truncate));
      EMIT(REG_CNA_CVT_CON1,
           CNA_CVT_CON1_CVT_SCALE0(scale) | CNA_CVT_CON1_CVT_OFFSET0(offset));
      EMIT(REG_CNA_CVT_CON2,
           CNA_CVT_CON2_CVT_SCALE1(scale) | CNA_CVT_CON2_CVT_OFFSET1(offset));
      EMIT(REG_CNA_CVT_CON3,
           CNA_CVT_CON3_CVT_SCALE2(scale) | CNA_CVT_CON3_CVT_OFFSET2(offset));
      EMIT(REG_CNA_CVT_CON4,
           CNA_CVT_CON4_CVT_SCALE3(scale) | CNA_CVT_CON4_CVT_OFFSET3(offset));
   } else {
      EMIT(REG_CNA_CVT_CON0, CNA_CVT_CON0_DATA_SIGN(1) |
                                CNA_CVT_CON0_CVT_TYPE(1) |
                                CNA_CVT_CON0_CVT_BYPASS(1));
      EMIT(REG_CNA_CVT_CON1, CNA_CVT_CON1_CVT_SCALE0(1));
      EMIT(REG_CNA_CVT_CON2, CNA_CVT_CON2_CVT_SCALE1(1));
      EMIT(REG_CNA_CVT_CON3, CNA_CVT_CON3_CVT_SCALE2(1));
      EMIT(REG_CNA_CVT_CON4, CNA_CVT_CON4_CVT_SCALE3(1));
   }

   EMIT(REG_CNA_FC_CON0, 0);
   EMIT(REG_CNA_FC_CON1, 0);
   EMIT(REG_CNA_PAD_CON0, CNA_PAD_CON0_PAD_LEFT(task->pad_left) |
                             CNA_PAD_CON0_PAD_TOP(task->pad_top));
   EMIT(REG_CNA_FEATURE_DATA_ADDR,
        rkt_get_tensor(subgraph, operation->input_index)->phys_addr +
           task->input_offset);
   EMIT(REG_CNA_FC_CON2, 0);
   EMIT(REG_CNA_DMA_CON0,
        CNA_DMA_CON0_WEIGHT_BURST_LEN(15) | CNA_DMA_CON0_DATA_BURST_LEN(15));
   EMIT(REG_CNA_DMA_CON1, CNA_DMA_CON1_LINE_STRIDE(task->input_line_stride));
   EMIT(REG_CNA_DMA_CON2, CNA_DMA_CON2_SURF_STRIDE(task->input_surface_stride));

   EMIT(REG_CNA_FC_DATA_SIZE0,
        CNA_FC_DATA_SIZE0_DMA_WIDTH(operation->input_width) |
           CNA_FC_DATA_SIZE0_DMA_HEIGHT(task->input_height));

   EMIT(REG_CNA_FC_DATA_SIZE1,
        CNA_FC_DATA_SIZE1_DMA_CHANNEL(task->input_channels));
   EMIT(REG_CNA_DCOMP_CTRL, 0);
   EMIT(REG_CNA_DCOMP_REGNUM, 0);
   EMIT(REG_CNA_DCOMP_ADDR0, rkt_resource(operation->weights)->phys_addr);
   EMIT(REG_CNA_DCOMP_AMOUNT0, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT1, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT2, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT3, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT4, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT5, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT6, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT7, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT8, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT9, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT10, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT11, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT12, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT13, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT14, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT15, 0);

   if (task->input_channels_real == 1) {
      EMIT(REG_CNA_CVT_CON5, 65535);
   } else {
      EMIT(REG_CNA_CVT_CON5, 0);
   }

   int32_t pad_con1;
   if (task->weights_width >= 3 && task->input_zero_point == 0x0)
      pad_con1 = 0xffff8080;
   else
      pad_con1 = task->input_zero_point - 0x80;

   if (operation->addition_input || operation->add_tensor != -1)
      pad_con1 = 0xffffff80;

   if (operation->depthwise && task->input_zero_point == 0x8b)
      pad_con1 = 0x0b0b;

   EMIT(REG_CNA_PAD_CON1, pad_con1);

   /*
    * Un-gate the CORE MAC array. The vendor BSP writes MAC_GATING = 0
    * (SLCG_OP_EN = 0, second-level clock gating off) before MISC_CFG; mainline
    * mesa never writes it, so the MAC stays at its gated reset value and the
    * conv core reads weights + the first window but never produces output
    * (dt_wr_core = 0). The external CBUF clocks being on isn't enough -- this is
    * the per-unit SLCG inside the core block.
    */
   EMIT(REG_CORE_MAC_GATING, 0);

   /*
    * Match the BSP CORE_MISC_CFG: SOFT_GATING(28) plus the two fields the
    * register XML still calls RESERVED_0/RESERVED_2 (the BSP sets them to 2/9).
    * mesa only set QD_EN, leaving the core soft-gated.
    */
   uint32_t misc_cfg = CORE_MISC_CFG_QD_EN(1) |
                       CORE_MISC_CFG_SOFT_GATING(28) |
                       CORE_MISC_CFG_RESERVED_0(2) |
                       CORE_MISC_CFG_RESERVED_2(9);
   if (operation->depthwise)
      misc_cfg |= CORE_MISC_CFG_DW_EN(1);

   /* fp16 MAC precision on the CORE array (matches CNA PROC_PRECISION). */
   if (fp16)
      misc_cfg |= CORE_MISC_CFG_PROC_PRECISION(2);

   EMIT(REG_CORE_MISC_CFG, misc_cfg);
   EMIT(REG_CORE_DATAOUT_SIZE_0,
        CORE_DATAOUT_SIZE_0_DATAOUT_HEIGHT(task->output_height - 1) |
           CORE_DATAOUT_SIZE_0_DATAOUT_WIDTH(task->output_width - 1));
   EMIT(REG_CORE_DATAOUT_SIZE_1,
        CORE_DATAOUT_SIZE_1_DATAOUT_CHANNEL(task->output_channels - 1));
   EMIT(REG_CORE_CLIP_TRUNCATE,
        CORE_CLIP_TRUNCATE_CLIP_TRUNCATE(operation->truncate_bits));
   emit_raw(regs, CORE | 0x1, 0x3030, 0);

   /*
    * Re-arm CORE S_POINTER.  POINTER=0 throughout.
    */
   EMIT(REG_CORE_S_POINTER, CORE_S_POINTER_POINTER_PP_MODE(1) |
                               CORE_S_POINTER_EXECUTER_PP_EN(1) |
                               CORE_S_POINTER_POINTER_PP_EN(1));

   /* Re-arm DPU and DPU_RDMA: POINTER=0. */
   EMIT(REG_DPU_S_POINTER, DPU_S_POINTER_POINTER_PP_MODE(1) |
                              DPU_S_POINTER_EXECUTER_PP_EN(1) |
                              DPU_S_POINTER_POINTER_PP_EN(1));
   EMIT(REG_DPU_RDMA_RDMA_S_POINTER,
        DPU_RDMA_RDMA_S_POINTER_POINTER_PP_MODE(1) |
           DPU_RDMA_RDMA_S_POINTER_EXECUTER_PP_EN(1) |
           DPU_RDMA_RDMA_S_POINTER_POINTER_PP_EN(1));

   uint32_t feat_mode_cfg =
      DPU_FEATURE_MODE_CFG_BURST_LEN(2) | DPU_FEATURE_MODE_CFG_OUTPUT_MODE(4);
   if (operation->depthwise)
      feat_mode_cfg |= DPU_FEATURE_MODE_CFG_CONV_MODE(3);

   EMIT(REG_DPU_FEATURE_MODE_CFG, feat_mode_cfg);
   EMIT(REG_DPU_DATA_FORMAT, 0);
   EMIT(REG_DPU_OFFSET_PEND, 0);
   EMIT(REG_DPU_DST_BASE_ADDR,
        rkt_get_tensor(subgraph, operation->output_index)->phys_addr +
           task->output_offset);
   EMIT(REG_DPU_DST_SURF_STRIDE,
        DPU_DST_SURF_STRIDE_DST_SURF_STRIDE(task->output_surface_stride));
   EMIT(REG_DPU_DATA_CUBE_WIDTH,
        DPU_DATA_CUBE_WIDTH_WIDTH(task->output_width - 1));
   EMIT(REG_DPU_DATA_CUBE_HEIGHT,
        DPU_DATA_CUBE_HEIGHT_HEIGHT(task->output_height - 1));
   EMIT(REG_DPU_DATA_CUBE_NOTCH_ADDR, 0);
   EMIT(REG_DPU_DATA_CUBE_CHANNEL,
        DPU_DATA_CUBE_CHANNEL_ORIG_CHANNEL(task->output_channels_real - 1) |
           DPU_DATA_CUBE_CHANNEL_CHANNEL(task->output_channels - 1));
   EMIT(REG_DPU_BS_CFG, DPU_BS_CFG_BS_ALU_ALGO(2) | DPU_BS_CFG_BS_ALU_SRC(1) |
                           DPU_BS_CFG_BS_RELU_BYPASS(1) |
                           DPU_BS_CFG_BS_MUL_BYPASS(1));
   EMIT(REG_DPU_BS_ALU_CFG, 0);
   EMIT(REG_DPU_BS_MUL_CFG, 0);
   EMIT(REG_DPU_BS_RELUX_CMP_VALUE, 0);

   if (operation->depthwise) {
      EMIT(REG_DPU_BS_OW_CFG, DPU_BS_OW_CFG_SIZE_E_2(3) |
                                 DPU_BS_OW_CFG_SIZE_E_1(3) |
                                 DPU_BS_OW_CFG_SIZE_E_0(3));
   } else {
      EMIT(REG_DPU_BS_OW_CFG, DPU_BS_OW_CFG_SIZE_E_2(1) |
                                 DPU_BS_OW_CFG_SIZE_E_1(1) |
                                 DPU_BS_OW_CFG_SIZE_E_0(1));
   }

   EMIT(REG_DPU_BS_OW_OP, DPU_BS_OW_OP_OW_OP(0x80 - weights_zero_point));

   EMIT(REG_DPU_WDMA_SIZE_0,
        DPU_WDMA_SIZE_0_CHANNEL_WDMA(task->output_channels - 1) |
        DPU_WDMA_SIZE_0_SIZE_C_WDMA(task->output_channels / ATOMIC_K_SIZE - 1));
   EMIT(REG_DPU_WDMA_SIZE_1,
        DPU_WDMA_SIZE_1_HEIGHT_WDMA(task->output_height - 1) |
           DPU_WDMA_SIZE_1_WIDTH_WDMA(task->output_width - 1));
   EMIT(REG_DPU_BN_CFG,
        DPU_BN_CFG_BN_RELU_BYPASS(1) | DPU_BN_CFG_BN_MUL_BYPASS(1) |
           DPU_BN_CFG_BN_ALU_BYPASS(1) | DPU_BN_CFG_BN_BYPASS(1));
   EMIT(REG_DPU_BN_ALU_CFG, 0);
   EMIT(REG_DPU_BN_MUL_CFG, 0);
   EMIT(REG_DPU_BN_RELUX_CMP_VALUE, 0);

   if (operation->add_tensor != -1) {
      EMIT(REG_DPU_EW_CFG,
           DPU_EW_CFG_EW_CVT_TYPE(1) | DPU_EW_CFG_EW_DATA_MODE(1) |
              DPU_EW_CFG_EDATA_SIZE(1) | DPU_EW_CFG_EW_ALU_ALGO(2) |
              DPU_EW_CFG_EW_RELU_BYPASS(1) | DPU_EW_CFG_EW_LUT_BYPASS(1) |
              DPU_EW_CFG_EW_OP_SRC(1));

      /* See http://nvdla.org/hw/v1/ias/precision.html#element-wise */
      EMIT(REG_DPU_EW_CVT_OFFSET_VALUE, operation->addition_offset);

      float add_scale = 0.0;
      if (fabs(operation->addition_scale - 0.090192) < 0.00001) {
         add_scale = 299.671889248;
      } else if (fabs(operation->addition_scale - 0.399250) < 0.00001) {
         add_scale = 1326.499209406;
      } else if (fabs(operation->addition_scale - 0.364902) < 0.00001) {
         add_scale = 780.34375;
      } else if (fabs(operation->addition_scale - 0.422037) < 0.00001) {
         add_scale = 715.5625;
      } else if (fabs(operation->addition_scale - 0.213016) < 0.00001) {
         add_scale = 564.6875;
      } else if (fabs(operation->addition_scale - 0.244231) < 0.00001) {
         add_scale = 499.796875;
      } else if (fabs(operation->addition_scale - 0.283416) < 0.00001) {
         add_scale = 488.203125;
      } else if (fabs(operation->addition_scale - 0.171151) < 0.00001) {
         add_scale = 602.90625;
      } else if (fabs(operation->addition_scale - 0.164588) < 0.00001) {
         add_scale = 271.921875;
      } else if (fabs(operation->addition_scale - 0.204098) < 0.00001) {
         add_scale = 262.90625;
      } else if (fabs(operation->addition_scale - 0.116532) < 0.00001) {
         add_scale = 450.140625;
      } else if (fabs(operation->addition_scale - 0.134499) < 0.00001) {
         add_scale = 212.1953125;
      } else if (fabs(operation->addition_scale - 0.220141) < 0.00001) {
         add_scale = 368.28125;
      } else if (fabs(operation->addition_scale - 0.094560) < 0.00001) {
         add_scale = 416.421875;
      } else if (fabs(operation->addition_scale - 0.093230) < 0.00001) {
         add_scale = 305.421875;
      } else if (fabs(operation->addition_scale - 0.100618) < 0.00001) {
         add_scale = 313.671875;
      } else {
         add_scale = 0.0;
      }

      uint32_t add_scale_bits = fui(add_scale);
      /* Taken from
       * https://github.com/pytorch/QNNPACK/blob/master/src/qnnpack/requantization.h#L130
       */
      unsigned add_shift = 127 + 31 - 32 - (add_scale_bits >> 23) + 16;

      unsigned scale = ((add_scale_bits >> 9) & 0x7fff);
      if (scale < 1 << 14)
         scale |= 1 << 14;

      EMIT(REG_DPU_EW_CVT_SCALE_VALUE,
           DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SHIFT(add_shift - 1) |
              DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SCALE(scale));

      EMIT(REG_DPU_EW_RELUX_CMP_VALUE, 0x0);

      if (fabs(operation->addition_scale - 0.213016) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x4);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(25914));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.244231) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x1);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(28927));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.283416) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x6);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(26050));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.171151) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0xfffffffd);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(28937));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.164588) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x1);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(24877));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.204098) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x0);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(23272));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.116532) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0xfffffff8);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(32292));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.134499) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0xfffffffb);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(24153));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.220141) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0xb);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(27655));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.094560) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x5);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(20432));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.093230) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0xffffffff);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(25449));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.100618) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, offset);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(16874));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.422037) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x1);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(22559));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.364902) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x4);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(18589));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x6);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(27676));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(25));
      }
   } else {
      EMIT(REG_DPU_EW_CFG,
           DPU_EW_CFG_EW_RELU_BYPASS(1) | DPU_EW_CFG_EW_OP_CVT_BYPASS(1) |
              DPU_EW_CFG_EW_LUT_BYPASS(1) | DPU_EW_CFG_EW_OP_BYPASS(1) |
              DPU_EW_CFG_EW_BYPASS(1));
      EMIT(REG_DPU_EW_CVT_OFFSET_VALUE, 0);
      EMIT(REG_DPU_EW_CVT_SCALE_VALUE, DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SCALE(1));
      EMIT(REG_DPU_EW_RELUX_CMP_VALUE, 0);
      EMIT(REG_DPU_OUT_CVT_OFFSET, offset);

      /*
       * fp16: the weights_scale is already baked into the real-valued fp16 weights
       * (rkt_coefs.c), so the remaining requant is just in_sc/out_sc (derivable,
       * not the value-dependent blob). int8 keeps the in_sc*wt_sc/out_sc form.
       */
      float conv_scale =
         fp16 ? (task->input_scale / task->output_scale)
              : (task->input_scale * task->weights_scale) / task->output_scale;
      // DBG("conv_scale %f\n", conv_scale);
      uint32_t scale_bits = fui(conv_scale);
      /* Taken from
       * https://github.com/pytorch/QNNPACK/blob/master/src/qnnpack/requantization.h#L130
       */
      unsigned shift = 127 + 31 - 32 - (scale_bits >> 23) + 16;

      if (operation->truncate_bits > 0)
         shift--;

      unsigned scale = ((scale_bits >> 9) & 0x7fff) + 1;
      if (scale < 1 << 14)
         scale |= 1 << 14;

      EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(scale));
      EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(shift - 1));
   }

   EMIT(REG_DPU_EW_OP_VALUE_0, 0);
   EMIT(REG_DPU_EW_OP_VALUE_1, 0);
   EMIT(REG_DPU_EW_OP_VALUE_2, 0);
   EMIT(REG_DPU_EW_OP_VALUE_3, 0);
   EMIT(REG_DPU_EW_OP_VALUE_4, 0);
   EMIT(REG_DPU_EW_OP_VALUE_5, 0);
   EMIT(REG_DPU_EW_OP_VALUE_6, 0);
   EMIT(REG_DPU_EW_OP_VALUE_7, 0);
   EMIT(REG_DPU_SURFACE_ADD, DPU_SURFACE_ADD_SURF_ADD(task->surfaces_per_row));
   emit_raw(regs, DPU | 0x1, 0x40c4, 0);
   EMIT(REG_DPU_LUT_ACCESS_CFG, 0);
   EMIT(REG_DPU_LUT_ACCESS_DATA, 0);
   EMIT(REG_DPU_LUT_CFG, 0);
   EMIT(REG_DPU_LUT_INFO, 0);
   EMIT(REG_DPU_LUT_LE_START, 0);
   EMIT(REG_DPU_LUT_LE_END, 0);
   EMIT(REG_DPU_LUT_LO_START, 0);
   EMIT(REG_DPU_LUT_LO_END, 0);
   EMIT(REG_DPU_LUT_LE_SLOPE_SCALE, 0);
   EMIT(REG_DPU_LUT_LE_SLOPE_SHIFT, 0);
   EMIT(REG_DPU_LUT_LO_SLOPE_SCALE, 0);
   EMIT(REG_DPU_LUT_LO_SLOPE_SHIFT, 0);
   EMIT(REG_DPU_RDMA_RDMA_DATA_CUBE_WIDTH,
        DPU_RDMA_RDMA_DATA_CUBE_WIDTH_WIDTH(task->output_width - 1));
   EMIT(REG_DPU_RDMA_RDMA_DATA_CUBE_HEIGHT,
        DPU_RDMA_RDMA_DATA_CUBE_HEIGHT_HEIGHT(task->output_height - 1));
   EMIT(REG_DPU_RDMA_RDMA_DATA_CUBE_CHANNEL,
        DPU_RDMA_RDMA_DATA_CUBE_CHANNEL_CHANNEL(task->output_channels - 1));

   if (operation->add_tensor != -1) {
      EMIT(REG_DPU_RDMA_RDMA_SRC_BASE_ADDR,
           rkt_get_tensor(subgraph, operation->add_tensor)->phys_addr +
              task->output_offset);
   } else {
      EMIT(REG_DPU_RDMA_RDMA_SRC_BASE_ADDR, 0);
   }

   EMIT(REG_DPU_RDMA_RDMA_BRDMA_CFG, DPU_RDMA_RDMA_BRDMA_CFG_BRDMA_DATA_USE(1));
   EMIT(REG_DPU_RDMA_RDMA_BS_BASE_ADDR,
        rkt_resource(operation->biases)->phys_addr);
   EMIT(REG_DPU_RDMA_RDMA_NRDMA_CFG, 0);
   EMIT(REG_DPU_RDMA_RDMA_BN_BASE_ADDR, 0);

   unsigned ew_stride =
      MAX2(operation->output_width * operation->output_height, 12);

   if (operation->add_tensor != -1) {
      EMIT(REG_DPU_RDMA_RDMA_ERDMA_CFG,
           DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DATA_MODE(1) |
              DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DATA_SIZE(1));
      unsigned ew_base_offset =
         operation->output_width * operation->output_height * ATOMIC_K_SIZE;
      EMIT(REG_DPU_RDMA_RDMA_EW_BASE_ADDR,
           rkt_get_tensor(subgraph, operation->add_tensor)->phys_addr +
              task->output_offset + ew_base_offset);
      EMIT(REG_DPU_RDMA_RDMA_EW_SURF_STRIDE,
           DPU_RDMA_RDMA_EW_SURF_STRIDE_EW_SURF_STRIDE(ew_stride));
   } else {
      EMIT(REG_DPU_RDMA_RDMA_ERDMA_CFG, DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DISABLE(1));
      EMIT(REG_DPU_RDMA_RDMA_EW_BASE_ADDR, 0);
      EMIT(REG_DPU_RDMA_RDMA_EW_SURF_STRIDE, 0);
   }

   uint32_t rdma_feat_mode_cfg = 0x0;

   if (operation->add_tensor != -1) {
      rdma_feat_mode_cfg |= DPU_RDMA_RDMA_FEATURE_MODE_CFG_BURST_LEN(15) |
                            DPU_RDMA_RDMA_FEATURE_MODE_CFG_COMB_USE(5);
   } else {
      rdma_feat_mode_cfg |= DPU_RDMA_RDMA_FEATURE_MODE_CFG_BURST_LEN(15) |
                            DPU_RDMA_RDMA_FEATURE_MODE_CFG_MRDMA_DISABLE(1);
   }

   if (operation->depthwise)
      rdma_feat_mode_cfg |= DPU_RDMA_RDMA_FEATURE_MODE_CFG_CONV_MODE(3);

   EMIT(REG_DPU_RDMA_RDMA_FEATURE_MODE_CFG, rdma_feat_mode_cfg);
   EMIT(REG_DPU_RDMA_RDMA_SRC_DMA_CFG, 0);

   unsigned surf_notch =
      ew_stride +
      task->output_width * (operation->output_height - task->output_height);

   if (operation->input_width == 3) {
      surf_notch = 15;
   }

   if (operation->add_tensor != -1) {
      EMIT(REG_DPU_RDMA_RDMA_SURF_NOTCH,
           DPU_RDMA_RDMA_SURF_NOTCH_SURF_NOTCH_ADDR(surf_notch));
   } else {
      EMIT(REG_DPU_RDMA_RDMA_SURF_NOTCH, 0);
   }

   EMIT(REG_DPU_RDMA_RDMA_PAD_CFG, 0);
   EMIT(REG_DPU_RDMA_RDMA_WEIGHT,
        DPU_RDMA_RDMA_WEIGHT_E_WEIGHT(1) | DPU_RDMA_RDMA_WEIGHT_N_WEIGHT(1) |
           DPU_RDMA_RDMA_WEIGHT_B_WEIGHT(1) | DPU_RDMA_RDMA_WEIGHT_M_WEIGHT(1));

   if (operation->add_tensor != -1) {
      EMIT(REG_DPU_RDMA_RDMA_EW_SURF_NOTCH,
           DPU_RDMA_RDMA_EW_SURF_NOTCH_EW_SURF_NOTCH(surf_notch));
   } else {
      EMIT(REG_DPU_RDMA_RDMA_EW_SURF_NOTCH, 0x0);
   }

   if (num_tasks == 1)
      util_dynarray_append(regs, uint64_t, 0x0);
   else
      EMIT(REG_PC_BASE_ADDRESS, 0);

   EMIT(REG_PC_REGISTER_AMOUNTS, 0);

   /*
    * NOTE (RK3576): the board's working sequence does NOT issue any in-stream
    * PP_CLEAR / re-arm / 0x0041 -- it is pure per-unit config and is started by
    * the kernel's PC_OP_EN pulse. We previously fired each task via an in-stream
    * PP_CLEAR (0x1e) for all four units; on RK3576 that left the compute
    * executers configured+enabled but never running. Drop the PP_CLEAR/re-arm/
    * 0x0041 block entirely and rely on the broadcast op_en below + kernel
    * PC_OP_EN, matching the working sequence.
    */

   /*
    * Broadcast op_en (target 0x81, reg 0x08). The board's working sequence uses
    * value 0x1d here (matching the per-task enable_mask=0x1d), NOT 0x7f. We had
    * switched to 0x7f on a wrong assumption that 0x1d left the MAC stage off; the
    * working sequence proves 0x1d is correct. 0x7f over-enables sub-units and is
    * the value that kept the RK3576 compute executers from running.
    */
   emit_raw(regs, 0x81, REG_PC_OPERATION_ENABLE, 0x1d);
}

/*
 * The RK3576 element-wise add, as one task with only the DPU and its RDMA
 * engaged: the main operand comes in through the RDMA's source channel
 * (0x5018), the other through its element-wise channel (0x5038), and the DPU
 * writes the sum. Every word below is the one rknn-toolkit2 2.3.2 emits for
 * a residual add on the RK3576 (vendor-capture/ew), with the shape, the three
 * addresses and the two conversions filled in from the tensors.
 *
 * The arithmetic, read off that stream against the toolkit's own scales and
 * zero points (signed domain, z = zp - 0x80):
 *
 *   acc = (main << 14) + (((ew - z_ew) * S) >> 2),   S = s_ew / s_main * 2^16
 *   out = ((acc * M) >> (29 - e)) + z_out,           M = s_main / s_out
 *                                                       / 2^e * 2^15
 *
 * 0x4080 carries -z_ew, 0x4084 k and S, 0x40b0 M with bit 16 set as the
 * vendor writes it, 0x40b4 the shift and 0x40ac the output offset. The
 * vendor's output offset is z_out alone; the main operand's own zero point is
 * folded in here as -z_main * s_main / s_out, which the toolkit's stream did
 * not show (ROCKET_EW_NO_MAINZP=1 leaves it out, the vendor form).
 *
 * ROCKET_EW_REG_SET overrides any word, as ROCKET_REG_SET does for the conv.
 */
static void
fill_regcmd_rk3576_ew(struct rkt_ml_subgraph *subgraph,
                      const struct rkt_operation *operation,
                      struct util_dynarray *regs, unsigned task_num)
{
#define R_DPU(reg, val)  emit_raw(regs, 0x1001, (reg), (val))
#define R_RDMA(reg, val) emit_raw(regs, 0x2001, (reg), (val))
   unsigned w = operation->output_width;
   unsigned h = operation->output_height;
   unsigned c = operation->output_channels;
   uint32_t main_addr = rkt_get_tensor(subgraph, operation->input_index)->phys_addr;
   uint32_t ew_addr = rkt_get_tensor(subgraph, operation->add_tensor)->phys_addr;
   uint32_t out_addr = rkt_get_tensor(subgraph, operation->output_index)->phys_addr;

   int z_main = (int)operation->input_zero_point - 0x80;
   int z_ew = (int)operation->add_zero_point - 0x80;
   int z_out = (int)operation->output_zero_point - 0x80;

   /*
    * S is a SIGNED 16 bit field. Round 553 wrote t = 0.687 as 45025 and the
    * board computed -0.2904 b exactly, which is 45025 - 65536 = -20511 times
    * the output scale.
    *
    * And the main operand is NOT raised by 2^14 here the way the vendor's
    * shift of 2 assumes: rounds 554-556 fitted it at 0.0001, which is its
    * expected 0.929 over 2^14, at every address and mode word tried. Whatever
    * raises it in the vendor's sequence is state this task does not carry.
    * So the main operand is taken at unit scale (main_shift 0) and the
    * element-wise operand is brought to it instead:
    *
    *   acc = (main << ms) + (((ew - z_ew) * S) >> k),  S = t * 2^(ms + k)
    *
    * with k the largest that keeps S in 15 bits, and the output shift is
    * 15 + ms - e. ROCKET_EW_MAIN_SHIFT=14 is the vendor's form.
    */
   double t = operation->add_scale / operation->input_scale;
   unsigned ms = rkt_env_u32("ROCKET_EW_MAIN_SHIFT", 14);
   uint32_t ew_shift = 31 - ms;
   while (ew_shift > 0 &&
          lround(t * ldexp(1.0, (int)(ms + ew_shift))) > 0x7fff)
      ew_shift--;
   if (getenv("ROCKET_EW_SHIFT"))
      ew_shift = rkt_env_u32("ROCKET_EW_SHIFT", 2);
   uint32_t ew_scale = (uint32_t)lround(t * ldexp(1.0, (int)(ms + ew_shift)));
   if (ew_scale > 0x7fff)
      ew_scale = 0x7fff;

   double r = operation->input_scale / operation->output_scale;
   int e = 0;
   double mant = frexp(r, &e);           /* r = mant * 2^e, mant in [0.5, 1) */
   uint32_t m = (uint32_t)lround(mant * 32768.0);
   if (m >= 32768) {
      m = 16384;
      e++;
   }
   uint32_t out_shift = (uint32_t)(15 + (int)ms - e);
   /* The main operand's zero point is applied by the BRDMA record at
    * 0x5024 (rkt_ml.c), so the output offset is z_out alone, as the vendor
    * writes it. ROCKET_EW_MAINZP_OUT=1 folds it here instead (with the
    * record's offset then zero, which this does not change: a control). */
   int out_offset = z_out;
   if (getenv("ROCKET_EW_MAINZP_OUT"))
      out_offset = (int)lround(z_out - z_main * r);

   if (getenv("ROCKET_EW_DEBUG"))
      fprintf(stderr, "rocket: ew %ux%ux%u main s=%f z=%d ew s=%f z=%d out s=%f "
              "z=%d -> S=0x%x M=0x%x shift=%u off=%d\n", w, h, c,
              operation->input_scale, z_main, operation->add_scale, z_ew,
              operation->output_scale, z_out, ew_scale, m, out_shift, out_offset);

   uint32_t sptr = rkt_env_u32("ROCKET_SPTR", 0x0000000e);
   R_DPU(0x4004, sptr);
   R_RDMA(0x5004, sptr);

   R_DPU(0x400c, 0x00000005);
   R_DPU(0x4010, 0x00000000);
   R_DPU(0x4014, 0x00000000);
   R_DPU(0x4018, out_addr);
   R_DPU(0x401c, w * h);
   R_DPU(0x4020, w - 1);
   R_DPU(0x4024, h - 1);
   R_DPU(0x4028, 0x00000000);
   R_DPU(0x402c, c - 1);
   R_DPU(0x4030, ((c - 1) << 16) | 0x0f00);
   R_DPU(0x4034, ((h - 1) << 16) | (w - 1));
   R_DPU(0x4038, 0x00100012);
   R_DPU(0x403c, 0x00000000);
   R_DPU(0x4044, 0x00000000);
   R_DPU(0x4048, 0x80000000);
   R_DPU(0x404c, 0x7fffffff);
   R_DPU(0x4050, 0x00000000);
   R_DPU(0x4058, 0x80000000);
   R_DPU(0x405c, 0x7fffffff);
   R_DPU(0x4060, 0x00000903);
   R_DPU(0x406c, 0x80000000);
   R_DPU(0x4070, 0x7fffffff);
   R_DPU(0x4074, 0x80000000);
   R_DPU(0x4078, 0x7fffffff);
   R_DPU(0x407c, 0x8002c0c0);
   R_DPU(0x4080, (uint32_t)(-z_ew));
   R_DPU(0x4084, (ew_shift << 16) | ew_scale);
   R_DPU(0x4088, 0x80000000);
   R_DPU(0x408c, 0x7fffffff);
   R_DPU(0x4090, 0x00000000);
   R_DPU(0x4094, 0x00000000);
   R_DPU(0x409c, 0x00000000);
   R_DPU(0x40a4, 0x80000000);
   R_DPU(0x40a8, 0x7fffffff);
   R_DPU(0x40ac, (uint32_t)out_offset);
   R_DPU(0x40b0, 0x00010000 | m);
   R_DPU(0x40b4, out_shift);
   R_DPU(0x40b8, 0x00000000);
   R_DPU(0x40bc, 0x00000000);
   R_DPU(0x40c0, 0x04440000);
   R_DPU(0x40c8, 0x00000000);
   R_DPU(0x40cc, 0x00000000);
   R_DPU(0x40d0, 0x0040ffff);
   for (uint32_t reg = 0x4100; reg <= 0x4120; reg += 4)
      R_DPU(reg, 0x00000000);
   R_DPU(0x4130, 0x00000000);
   for (uint32_t reg = 0x4140; reg <= 0x4154; reg += 4)
      R_DPU(reg, 0x00000000);
   R_DPU(0x4160, 0x00000000);
   R_DPU(0x4170, 0x00000000);
   R_DPU(0x4174, 0x00000000);
   for (uint32_t reg = 0x4184; reg <= 0x4194; reg += 4)
      R_DPU(reg, 0x00000000);

   R_RDMA(0x500c, w - 1);
   R_RDMA(0x5010, h - 1);
   R_RDMA(0x5014, c - 1);
   R_RDMA(0x5018, main_addr);
   R_RDMA(0x501c, 0x0000001a);
   R_RDMA(0x5020, 0x00000000);
   R_RDMA(0x5024, operation->biases ?
                  rkt_resource(operation->biases)->phys_addr : 0);
   for (uint32_t reg = 0x5028; reg <= 0x5030; reg += 4)
      R_RDMA(reg, 0x00000000);
   R_RDMA(0x5034, 0x40000044);
   R_RDMA(0x5038, ew_addr);
   R_RDMA(0x5040, w * h);
   R_RDMA(0x5044, 0x00000009);
   R_RDMA(0x5048, 0x00000000);
   R_RDMA(0x504c, 0x00000000);
   R_RDMA(0x5064, 0x00000000);
   R_RDMA(0x506c, 0x00000000);
   R_RDMA(0x5078, 0x00000000);
   R_RDMA(0x507c, 0x00000000);

   /*
    * Round 553: with the main operand's address at 0x5018 only, the sum came
    * back with no trace of the main operand at all (fitted 0.0000 a), while
    * the element-wise operand at 0x5038 was read exactly. The vendor stream
    * shows every address as zero, so it does not say where the main one goes.
    * ROCKET_EW_MAIN_REG="0x5020,0x502c" writes the main address into those
    * registers too, to find the one the RDMA reads.
    */
   {
      const char *mr = getenv("ROCKET_EW_MAIN_REG");
      char *dup = mr ? strdup(mr) : NULL, *save = NULL, *tok;
      for (tok = dup ? strtok_r(dup, ",", &save) : NULL; tok;
           tok = strtok_r(NULL, ",", &save)) {
         uint32_t reg = (uint32_t)strtoul(tok, NULL, 0);
         uint32_t tgt = (reg & 0xf000) == 0x4000 ? 0x1001
                        : (reg & 0xf000) == 0x5000 ? 0x2001 : 0;
         if (tgt)
            emit_raw(regs, tgt, reg, main_addr);
      }
      free(dup);
   }

   {
      const char *set = getenv("ROCKET_EW_REG_SET");
      char *dup = set ? strdup(set) : NULL, *save = NULL, *tok;
      for (tok = dup ? strtok_r(dup, ",", &save) : NULL; tok;
           tok = strtok_r(NULL, ",", &save)) {
         char *eq = strchr(tok, '=');
         if (!eq)
            continue;
         *eq = 0;
         uint32_t reg = (uint32_t)strtoul(tok, NULL, 0);
         uint32_t val = (uint32_t)strtoul(eq + 1, NULL, 0);
         uint32_t tgt = (reg & 0xf000) == 0x4000 ? 0x1001
                        : (reg & 0xf000) == 0x5000 ? 0x2001 : 0;
         if (tgt)
            emit_raw(regs, tgt, reg, val);
      }
      free(dup);
   }

   /* Engage the two units this task uses, at their own OP_EN, the same way
    * the conv emitter engages its four. */
   uint32_t uo = rkt_env_u32("ROCKET_EW_OPEN", 0x1d);
   emit_raw(regs, 0x1001, 0x4008, uo);
   emit_raw(regs, 0x2001, 0x5008, uo);
#undef R_DPU
#undef R_RDMA
}

void
rkt_fill_regcmd(struct rkt_ml_subgraph *subgraph,
                const struct rkt_operation *operation,
                struct util_dynarray *regs, unsigned task_num)
{
   if (operation->soc == RKT_SOC_RK3576 && operation->ew_add) {
      fill_regcmd_rk3576_ew(subgraph, operation, regs, task_num);
      return;
   }

   if (operation->soc == RKT_SOC_RK3576) {
      /*
       * RK3576 register map. The 224x224x3 first convolution uses the in_ch<=4
       * ARGB path; every other layer uses the per-task normal/depthwise encoder,
       * which handles both the single (non-windowed) task and the multiple
       * row-window tasks the 112-wide layers are split into (rkt_split_tasks).
       */
      if (operation->input_channels <= 4 && operation->input_width == 224 &&
          !operation->depthwise)
         fill_first_regcmd_rk3576_firstconv(subgraph, operation, regs, task_num);
      else
         fill_regcmd_rk3576_normal(subgraph, operation, regs, task_num);
      return;
   }

   /*
    * RK3588 (original) register map.
    * TODO: We should only need to set all the registers on the regcmd for the first
    * task in an operation, but for now set them all to be sure.
    */
   fill_first_regcmd(subgraph, operation, regs, task_num);
}