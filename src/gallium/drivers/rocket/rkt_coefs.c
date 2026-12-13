/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 * SPDX-License-Identifier: MIT
 */

#include <string.h>

#include "util/u_inlines.h"
#include "util/half_float.h"

#include "rkt_coefs.h"
#include "rkt_ml.h"

/*
 * The input channel count a pointwise weight buffer is laid out against. See
 * the long comment at the packing loop: the CNA is told a byte count derived
 * from ALIGN(ic, FEATURE_ATOMIC_SIZE), so the buffer has to be that wide too.
 */
static inline unsigned rkt_pw_ic_padded(unsigned ic_real)
{
   if (getenv("ROCKET_PW_NO_ICPAD"))
      return ic_real;
   /*
    * The unit is the FEATURE atom, 16, because that is where charsiu measured
    * the boundary: every K that is a multiple of 16 is byte exact and every one
    * that is not is wrong, 40 included. The weight TILE is 32, and
    * ROCKET_PW_ICPAD32 rounds to that instead, which is the control for whether
    * the unit is the atom or the tile.
    */
   if (getenv("ROCKET_PW_ICPAD32"))
      return ALIGN(ic_real, WEIGHT_ATOMIC_SIZE);
   return ALIGN(ic_real, FEATURE_ATOMIC_SIZE);
}

struct pipe_resource *
rkt_fill_weights(struct rkt_ml_subgraph *subgraph,
                 const struct pipe_ml_operation *poperation)
{
   struct pipe_context *pcontext = subgraph->base.context;
   unsigned weights_width = poperation->conv.weight_tensor->dims[1];
   unsigned weights_height = poperation->conv.weight_tensor->dims[2];
   unsigned input_channels = poperation->input_tensors[0]->dims[3];
   unsigned input_channels_real = poperation->input_tensors[0]->dims[3];
   unsigned output_channels = poperation->output_tensors[0]->dims[3];
   unsigned output_channels_real = poperation->output_tensors[0]->dims[3];
   unsigned weights_size;
   uint8_t zero_point = poperation->conv.weight_tensor->zero_point;
   /*
    * ROCKET_WT_ZP: pack weights as (w - wt_zp) instead of (w - 0x80). The CMAC
    * computes Sum(in - 0x80)(w_stored); with in_zp=0x80 and w_stored = w - wt_zp this
    * equals the true quantised conv Sum(in - in_zp)(w - wt_zp) PER PIXEL, with no
    * separate wt_zp correction operand. (w-0x80) leaves an uncorrected
    * (wt_zp-0x80)*Sum(in-0x80) per output pixel -> doubled spread/saturation.
    * Proven byte-exact offline vs the tflite CPU reference on conv2d-cal. The pad
    * (nonexistent-input) lanes become the neutral weight (raw=wt_zp -> 0).
    */
   int wt_sub = getenv("ROCKET_WT_ZP") ? (int)zero_point : 0x80;
   /* pad (nonexistent-input) lanes are separately controlled: the WT_ZP run showed
    * they are LIVE (changing them moved per-pixel variance), so isolate them from the
    * real-weight change. ROCKET_WT_ZP_PAD makes the pad lanes the neutral weight (0). */
   int pad_sub = getenv("ROCKET_WT_ZP_PAD") ? (int)zero_point : 0x80;
   struct pipe_transfer *transfer_in, *transfer_out;
   void *map =
      pipe_buffer_map(pcontext, poperation->conv.weight_tensor->resource,
                      PIPE_MAP_READ, &transfer_in);
   uint8_t(*weights_in)[weights_width][weights_height][input_channels] = map;
   struct pipe_resource *rsc;
   uint8_t *weights_out;

   enum rkt_soc soc = rkt_screen(subgraph->base.context->screen)->soc;

   input_channels = MAX2(input_channels, FEATURE_ATOMIC_SIZE);

   output_channels = ALIGN(output_channels, 2);
   if (rkt_is_depthwise(poperation))
      output_channels = 1;

   /*
    * ROCKET_FP16: bypass the int8 SDP requant blob entirely (the value-dependent
    * coefficient float surface is not derivable). Dequantise the int8 weights to
    * fp16 and lay them out in allbilly's kh-major order
    *   [oc/16][ic/32][ky][kx][16 oc][32 ic], fp16 (2 bytes)
    * which the CMAC reads in fp16 precision (CORE_MISC_CFG=2<<8). The conv runs in
    * fp16; the only requant left is the per-channel OUT_CVT (derivable), set in
    * rkt_regcmd.c. See FINDINGS-FLOATSURFACE.md: fp16 is the upstreamable path.
    */
   if (getenv("ROCKET_FP16") && !rkt_is_depthwise(poperation)) {
      unsigned aic = ALIGN(input_channels_real, 32);
      unsigned oc16 = ALIGN(output_channels_real, 16);
      weights_size = oc16 * aic * weights_width * weights_height * 2;
      rsc = pipe_buffer_create(pcontext->screen, 0, PIPE_USAGE_DEFAULT,
                               weights_size);
      uint16_t *wo = pipe_buffer_map(pcontext, rsc, PIPE_MAP_WRITE, &transfer_out);
      memset(wo, 0, weights_size);
      const float *wsc = poperation->conv.weight_tensor->scales; /* per-axis */
      float wt_sc = poperation->conv.weight_tensor->scale;       /* per-tensor */
      unsigned p = 0;
      for (unsigned ocb = 0; ocb < oc16; ocb += 16)
         for (unsigned icb = 0; icb < aic; icb += 32)
            for (unsigned ky = 0; ky < weights_height; ky++)
               for (unsigned kx = 0; kx < weights_width; kx++)
                  for (unsigned o = 0; o < 16; o++)
                     for (unsigned i = 0; i < 32; i++) {
                        unsigned oc = ocb + o, ic = icb + i;
                        float v = 0.0f;
                        if (oc < output_channels_real &&
                            ic < input_channels_real) {
                           float sc = wsc ? wsc[oc] : wt_sc;
                           v = ((int)weights_in[oc][kx][ky][ic] -
                                (int)zero_point) * sc;
                        }
                        wo[p++] = _mesa_float_to_half(v);
                     }
      pipe_buffer_unmap(pcontext, transfer_out);
      pipe_buffer_unmap(pcontext, transfer_in);
      return rsc;
   }

   /*
    * RK3576 first-conv (ARGB, <=4 real input channels) uses a dedicated 1536-byte
    * weight layout (see the packing branch below), not the generic 18432-byte
    * RK3588 packing -- the CNA weight DMA reads exactly 1536 bytes.
    */
   bool is_rk3576_firstconv = soc == RKT_SOC_RK3576 &&
                              !rkt_is_depthwise(poperation) &&
                              input_channels_real <= 4;

   /*
    * RK3576 pointwise (1x1) conv uses a compact [oc][ic] weight buffer of
    * ic*oc bytes (= the 0x101c weight-DMA count), not the generic RK3588
    * oc*ALIGN(ic,32)*2 packing (2x too big + wrong order). Captured from the
    * board's working weight buffer.
    */
   /*
    * ROCKET_PW_AS_3X3: run a 1x1 conv as a 3x3 whose outer ring is the weight
    * zero point. That is mathematically the same convolution, because the MAC
    * computes sum((in - 0x80) * (w - wt_zp)) and a tap with w == wt_zp
    * contributes nothing, including the SAME padding taps at the border.
    *
    * The point is that a 1x1 conv is the only non-depthwise shape left that
    * fails, and it fails in a way no register or buffer explains: its regcmd
    * matches a vendor .rknn compiled at the same geometry, its weight layout
    * matches the vendor's own compiled buffer, and the DPU runs and writes the
    * whole surface with exactly out_offset while ignoring the weights, the
    * input, and the A operand even when A is forced to a value that visibly
    * moves the model that computes. Rewriting it as a 3x3 sends it down the
    * path that does work, which either produces the right answer or narrows
    * this to something specific about 1x1 in the hardware.
    */
   bool pw3 = getenv("ROCKET_PW_AS_3X3") && soc == RKT_SOC_RK3576 &&
              !rkt_is_depthwise(poperation) && input_channels_real > 4 &&
              weights_width == 1 && weights_height == 1;
   unsigned ww = pw3 ? 3 : weights_width;
   unsigned wh = pw3 ? 3 : weights_height;

   bool is_rk3576_pointwise = soc == RKT_SOC_RK3576 && !pw3 &&
                              !rkt_is_depthwise(poperation) &&
                              input_channels_real > 4 &&
                              weights_width == 1 && weights_height == 1;

   if (is_rk3576_firstconv)
      weights_size = weights_width * output_channels_real * 4 * 4;
   else if (is_rk3576_pointwise)
      /*
       * PADDED TO THE FEATURE ATOM, not cut at the real channel count. The CNA
       * is already told a byte count computed from task->input_channels, which
       * is ALIGN(ic, FEATURE_ATOMIC_SIZE), so a buffer sized at the real ic is
       * SHORTER than what the hardware reads. See the ic_pad comment below.
       */
      /* both counts round to what the CNA is told: ic to the feature atom
       * since round 197; oc rounds to the PAIR, because round 214 measured the
       * atom on the oc side and nothing moved, so it stays behind
       * ROCKET_OC_ATOM (see the oc_pad comment in rkt_regcmd.c) */
      weights_size = rkt_pw_ic_padded(input_channels_real) *
                     (getenv("ROCKET_OC_ATOM")
                         ? ALIGN(output_channels_real, FEATURE_ATOMIC_SIZE)
                         : ALIGN(output_channels_real, 2));
   else
      weights_size = ww * wh * output_channels *
                     ALIGN(input_channels, WEIGHT_ATOMIC_SIZE) * 2;

   rsc =
      pipe_buffer_create(pcontext->screen, 0, PIPE_USAGE_DEFAULT, weights_size);
   weights_out = pipe_buffer_map(pcontext, rsc, PIPE_MAP_WRITE, &transfer_out);

   /*
    * RK3576 depthwise weight layout.
    *
    * Established on hardware by capturing the vendor runtime weight buffer for
    * a depthwise layer whose kernel encodes its own (channel, ky, kx) position,
    * then reading back which byte tracks which weight.  The CMAC consumes the
    * depthwise weights in a different format than the RK3588 contiguous packing
    * below; feeding it the RK3588 layout leaves the depthwise CORE unit unable
    * to start (it never opens, the job hangs).
    *
    * The buffer is KH*KW spatial blocks in row-major (ky outer, kx inner)
    * order.  Each block packs the channels two at a time, every channel pair
    * followed by the two channels' weight zero points, i.e. two bytes per
    * channel:
    *
    *   buf[p*block + g*4 + 0] = w[2g  ][ky][kx]   (p = ky*KW + kx)
    *   buf[p*block + g*4 + 1] = w[2g+1][ky][kx]
    *   buf[p*block + g*4 + 2] = -wt_zp[2g  ]
    *   buf[p*block + g*4 + 3] = -wt_zp[2g+1]
    *
    * block = DIV_ROUND_UP(channels, 2) * 4, so for the 32-channel layers the
    * block is 64 bytes and the whole buffer is 9*64 = 576 bytes, matching the
    * size the CNA weight DMA is programmed with (0x101c).
    *
    * Confirmed against the vendor's own 576 bytes for sv_dwu, whose weights are
    * known exactly: all 288 weight lanes match under this order, and 96 of 288
    * under the ky/kx transpose, so the plane order is settled too. The two
    * lanes after each pair came back as the NEGATED per-channel weight zero
    * point, identical in every spatial block, which is the same sign and the
    * same quantity a regular conv carries as B in its A/B/C record. This file
    * used to write +zp there.
    *
    * The sign is fixed below; the per-CHANNEL part is deliberately not taken
    * up. `zero_points[]` is in a different domain from the scalar
    * `zero_point` on the tensors this driver sees, and getting that wrong is
    * what made round 50 a void experiment. Every model here is per-axis
    * quantised, where the zero point is zero and both the sign and the domain
    * are moot, so there is nothing to measure the guess against.
    */
   if (soc == RKT_SOC_RK3576 && rkt_is_depthwise(poperation)) {
      unsigned channels = input_channels_real;
      uint8_t pad = zero_point - 0x80;
      uint8_t zplane = getenv("ROCKET_DW_ZP_POS") ? pad : (uint8_t)(-(int8_t)pad);
      unsigned npos = weights_width * weights_height;
      /*
       * The buffer is CHANNEL GROUPS of 64, each group tap major inside
       * itself, and the groups laid end to end.
       *
       * Established offline against vendor .rknn files compiled at 32, 128,
       * 256 and 1024 channels, whose weights are generated on the host so the
       * test is exact rather than a correlation: a group of 64 reproduces
       * 288/288, 1152/1152, 2304/2304 and 9208/9216 weight lanes, and the
       * eight that miss at 1024 are all one channel whose kernel the quantiser
       * treated differently. One group of C, which is what this file used to
       * write, reproduces 288/288 at 32 channels and about 4 in 1000 above it.
       *
       * The two agree exactly up to 64 channels, which is why every depthwise
       * in this project has been byte exact and the 1024 channel one has not.
       *
       * It also matches what the board measured. With one live tap in every
       * channel, the channels that produced anything were a contiguous run
       * that moved with the tap, and inverting the nine runs showed each
       * output channel could reach only ONE OR TWO of its nine spatial blocks:
       * a group of C puts them 2C bytes apart, 2048 at 1024 channels, while a
       * group of 64 puts them 128 apart whatever C is.
       *
       * ROCKET_DW_GROUP overrides the group size. Setting it to the channel
       * count restores the old single group and is the control.
       */
      unsigned group = MIN2(channels, 64u);
      const char *gs = getenv("ROCKET_DW_GROUP");
      if (gs) {
         unsigned v = (unsigned)strtoul(gs, NULL, 0);
         if (v)
            group = MIN2(channels, v);
      }

      /*
       * The last group, when the channel count is not a multiple of the
       * group, is the one case the vendor files above never had: 32, 128,
       * 256 and 1024 channels are all whole groups. Round 548 measured it on
       * MobileNet V2: at 96 channels every channel from 64 up is wrong and at
       * 144 every channel from 128 up, while 192 is within one everywhere.
       * Padding the tail to a full group is the guess that produced that.
       *
       * The last group is laid out with its channel count rounded up to the
       * feature atom, 16, not to the full group. Round 549, MobileNet V2 ops
       * 4, 7 and 11 alone: 99.1%, 92.4% and 98.7% equal, largest difference
       * 1, against 76.6%, 85.0% and 90.0% at 255 with the full group. 32
       * fixes 96 channels (a tail of 32) and not 144 (a tail of 16).
       *
       * ROCKET_DW_TAIL_ALIGN=N rounds to N instead; 64 is the old layout and
       * the control.
       */
      const char *ta = getenv("ROCKET_DW_TAIL_ALIGN");
      unsigned tail_align = ta ? (unsigned)strtoul(ta, NULL, 0) : 16;
      unsigned block = DIV_ROUND_UP(group, 2) * 4;
      unsigned gsize = npos * block;

      for (int y = 0; y < weights_width; y++) {        /* ky (dims[1]) */
         for (int x = 0; x < weights_height; x++) {     /* kx (dims[2]) */
            unsigned pos = y * weights_height + x;

            for (unsigned c0 = 0; c0 < channels; c0 += group) {
               unsigned gch = MIN2(group, channels - c0);
               if (gch < group)
                  gch = MIN2(group, ALIGN(gch, MAX2(tail_align, 2u)));
               unsigned gblock = DIV_ROUND_UP(gch, 2) * 4;
               uint8_t *blk =
                  weights_out + (c0 / group) * gsize + pos * gblock;
               unsigned n = 0;

               for (unsigned g = 0; g < DIV_ROUND_UP(gch, 2); g++) {
                  for (unsigned s = 0; s < 2; s++) {
                     unsigned c = c0 + g * 2 + s;
                     blk[n++] =
                        c < channels ? weights_in[0][y][x][c] - 0x80 : pad;
                  }
                  blk[n++] = zplane;
                  blk[n++] = zplane;
               }
            }
         }
      }

      /*
       * ROCKET_DW_WTEST: overwrite the ENTIRE depthwise weight buffer (weight +
       * pad lanes) with 0x7f. The dw regcmd is byte-identical to the vendor and
       * the real weights are staged (nonzero, distinct~76) yet the CMAC outputs
       * EXACT zero -> it reads zero from CBUF. If 0x7f everywhere still yields a
       * zero output, the CMAC reads NOTHING from this buffer (CBUF-staging/dw-mode
       * gate); if the output goes nonzero, the CMAC DOES read it, so the real-
       * weight zero is the LAYOUT (real weights land in lanes the CMAC ignores).
       */
      if (getenv("ROCKET_DW_WTEST"))
         memset(weights_out, 0x7f, weights_size);

      if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS)) {
         static int task = 0;
         rkt_dump_buffer(weights_out, "weights", 0, task++, 0, weights_size);
      }

      pipe_buffer_unmap(pcontext, transfer_out);
      pipe_buffer_unmap(pcontext, transfer_in);
      return rsc;
   }

   /*
    * RK3576 first-conv (ARGB) weight layout.
    *
    * Established on hardware by capturing the board's working weight buffer for
    * a first-conv whose kernel encodes its own (oc, ic, ky, kx) position, then
    * reading back which byte tracks which weight. Unlike the generic RK3588
    * packing below, the CNA reads a compact 1536-byte buffer (= 0x101c weight
    * DMA byte count) for this 3-in/32-out 3x3 layer; feeding it the RK3588
    * layout makes the CMAC convolve garbage weights (conv0 output = zero-point).
    *
    * Layout is ky-MAJOR, then oc, then kx, then ic:
    *
    *   buf[ky*(OC*16) + oc*16 + kx*4 + ic] = w[oc][ky][kx][ic] - 0x80   (ic 0..2)
    *   buf[... + kx*4 + 3]                 = pad (weight_zp - 0x80)       (alpha lane)
    *   the 4th kx slot (kx=3, bytes 12..15 of each oc unit)             = pad
    *
    * So each (ky, oc) is a 16-byte unit of three [R,G,B,pad] groups plus a
    * fourth pad group; ky stride = OC*16 = 512, oc stride = 16. Total = KH * OC * 16 = 1536.
    */
   if (is_rk3576_firstconv) {
      uint8_t pad = zero_point - 0x80;
      unsigned oc_n = output_channels_real;

      /*
       * Fill with the NEUTRAL weight, not with zero.
       *
       * Each 16 byte unit holds three [R,G,B,pad] groups and a fourth group
       * that no kx reaches, so those four bytes keep whatever the memset left.
       * A stored byte is w - 0x80 and the hardware subtracts the weight zero
       * point through B, so the effective weight of a lane is
       * stored - (wt_zp - 0x80). Zero therefore means -(wt_zp - 0x80), which
       * is -23 for conv0 whose weight zero point is 151, not nothing: twelve
       * lanes per output channel multiply real input data by -23.
       *
       * The neutral value is pad, which is exactly what the alpha lane beside
       * them already gets. This is the same mistake the depthwise buffer had
       * in its zero point lanes, and it hides on any per-axis tensor because
       * there the zero point is 0 and the two agree.
       *
       * ROCKET_FC_ZERO_PAD restores the memset to zero as the control.
       */
      memset(weights_out, getenv("ROCKET_FC_ZERO_PAD") ? 0 : pad,
             weights_size);

      for (int ky = 0; ky < weights_width; ky++) {
         for (unsigned oc = 0; oc < oc_n; oc++) {
            for (int kx = 0; kx < weights_height; kx++) {
               unsigned base = ky * (oc_n * 16) + oc * 16 + kx * 4;

               for (unsigned ic = 0; ic < 3; ic++)
                  weights_out[base + ic] =
                     ic < input_channels_real
                        ? weights_in[oc][ky][kx][ic] - 0x80 : pad;
               weights_out[base + 3] = pad; /* alpha lane */
            }
         }
      }

      if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS)) {
         static int task = 0;
         rkt_dump_buffer(weights_out, "weights", 0, task++, 0, weights_size);
      }

      pipe_buffer_unmap(pcontext, transfer_out);
      pipe_buffer_unmap(pcontext, transfer_in);
      return rsc;
   }

   /*
    * RK3576 pointwise (1x1) weight layout, captured from the board's working
    * weight buffer with a position-encoded pointwise conv: a plain oc-major,
    * ic-contiguous buffer
    *
    *   buf[oc*IC + ic] = w[oc][ic] - 0x80
    *
    * IC*OC bytes total (= the 0x101c weight-DMA count), no atomic padding or
    * interleave. The generic RK3588 packing below writes oc*ALIGN(ic,32)*2 in a
    * different order, which the CMAC can't consume on a 1x1 layer.
    */
   if (is_rk3576_pointwise) {
      /*
       * THE INPUT CHANNEL COUNT IS PADDED TO THE FEATURE ATOM.
       *
       * Measured on charsiu, which drives this same hardware through rocket
       * with its own register streams and whose int8 matmul is byte exact. A
       * matmul is a 1x1 convolution, so its K is this ic. Sweeping K at N = 64,
       * round 195:
       *
       *   K    16  31  32  33  40  48  63  64  65  96
       *        64  28  63  38  25  64  21  64  39  64    of 64 byte exact
       *
       * Byte exact exactly when K is a multiple of 16, which is
       * FEATURE_ATOMIC_SIZE. 40 is a multiple of 8 and fails, 48 is a multiple
       * of 16 and passes, so the boundary is neither 8 nor 32.
       *
       * The two halves of the packing disagreed about it. The INPUT side pads:
       * task->input_channels is ALIGN(MAX2(ic, 16), 16) and the CNA's weight
       * byte count is computed from it. The WEIGHT side cut the last ic group
       * short at the real count, so every group after the first began where the
       * hardware was not reading, and the buffer was shorter than the count the
       * CNA had been given.
       *
       * Padding costs nothing arithmetically: the padded weights sit at the
       * zero point and meet padded inputs at theirs. charsiu round 196 took
       * K = 31, 33, 40, 63 and 65 from 30, 37, 25, 21 and 43 of 64 to 64 of 64
       * with exactly this change, and left 16, 32, 48, 64, 96 and 512 byte
       * identical.
       *
       * ROCKET_PW_NO_ICPAD restores the cut-short form.
       */
      unsigned ic_n = rkt_pw_ic_padded(input_channels_real);
      /*
       * Padded to a pair, because the CNA is told a whole number of output
       * channel PAIRS and reads the weights for all of them. See the oc_pad
       * comment in rkt_regcmd.c. The extra channel's weights stay zero: the
       * CMAC computes it and the DPU, which is told the real count, never
       * writes it.
       */
      /* rounds to the PAIR by default: round 214 measured the feature atom
       * here and nothing moved, so it stays behind ROCKET_OC_ATOM; see the
       * oc_pad comment in rkt_regcmd.c. The buffer has to be as wide as the
       * count the CNA is given, exactly as the ic side had to be. */
      unsigned oc_n = getenv("ROCKET_OC_ODD")
                         ? output_channels_real
                         : getenv("ROCKET_OC_ATOM")
                              ? ALIGN(output_channels_real, FEATURE_ATOMIC_SIZE)
                              : ALIGN(output_channels_real, 2);

      /*
       * The vendor's 1x1 weight buffer is 32x32 tiles, tiled in BOTH axes:
       *
       *   [oc/32][ic/32][oc%32][ic%32]
       *
       * with the tile edges cut short rather than padded when a channel count
       * is not a multiple of 32.
       *
       * Read off the vendor's own compiler with two position encoded 1x1
       * models of the same shape, one whose weight depends only on the output
       * channel and one only on the input channel. A byte in the blob then
       * names its output channel in the first and its input channel in the
       * second, which lifts the 255 distinct values limit that had kept every
       * earlier reading of this at 32 output channels or fewer. Confirmed at
       * 64 by 64, and at 48 by 40 for the cut tiles.
       *
       * That limit is the whole story of the two wrong layouts before this
       * one. All three agree whenever oc or ic is 32 or less, which is every
       * shape this had ever been checked at:
       *
       *   flat [oc][ic]           3968 of 4096 bytes wrong at 64 by 64
       *   [ic/32][oc][ic%32]      2048 of 4096 wrong, exactly the half with
       *                           ic above 32
       *
       * Board, round 132, is the same statement from the other side. With two
       * live taps in the first group of input channels, output channels 0 to
       * 31 computed and 32 to 63 came out constant; with the taps in the
       * second group the halves swapped. Under the layout above an output
       * channel's weights live in the tile chosen by ITS OWN index, so writing
       * the second input group where the second output group's tile belongs
       * puts each half of the output on the wrong half of the buffer, which is
       * exactly what the surfaces showed.
       *
       * ROCKET_PW_ICGROUP restores the previous form and ROCKET_PW_FLAT the
       * one before that.
       */
      bool pw_flat = getenv("ROCKET_PW_FLAT") != NULL;
      bool pw_icgroup = getenv("ROCKET_PW_ICGROUP") != NULL;

      for (unsigned oc = 0; oc < oc_n; oc++)
         for (unsigned ic = 0; ic < ic_n; ic++) {
            unsigned n;

            if (pw_flat) {
               n = oc * ic_n + ic;
            } else if (pw_icgroup) {
               unsigned g = ic / WEIGHT_ATOMIC_SIZE;
               unsigned r = ic % WEIGHT_ATOMIC_SIZE;
               unsigned gsz = MIN2(ic_n - g * WEIGHT_ATOMIC_SIZE,
                                   (unsigned)WEIGHT_ATOMIC_SIZE);

               n = g * oc_n * WEIGHT_ATOMIC_SIZE + oc * gsz + r;
            } else {
               unsigned og = oc / WEIGHT_ATOMIC_SIZE;
               unsigned ig = ic / WEIGHT_ATOMIC_SIZE;
               unsigned ogsz = MIN2(oc_n - og * WEIGHT_ATOMIC_SIZE,
                                    (unsigned)WEIGHT_ATOMIC_SIZE);
               unsigned igsz = MIN2(ic_n - ig * WEIGHT_ATOMIC_SIZE,
                                    (unsigned)WEIGHT_ATOMIC_SIZE);

               n = og * WEIGHT_ATOMIC_SIZE * ic_n
                   + ig * WEIGHT_ATOMIC_SIZE * ogsz
                   + (oc % WEIGHT_ATOMIC_SIZE) * igsz
                   + ic % WEIGHT_ATOMIC_SIZE;
            }

            /*
             * oc_n can be one past the real count, to give the CNA the whole
             * pair it reads. That channel has no weights of its own, and the
             * weight tensor has none to read, so it stays at the zero point.
             */
            /*
             * oc_n can be one past the real count and ic_n can be up to
             * fifteen past it. Neither has weights of its own in the tensor,
             * and both stay at the zero point.
             */
            weights_out[n] = (oc < output_channels_real &&
                              ic < input_channels_real)
                                ? weights_in[oc][0][0][ic] - 0x80
                                : 0;
         }

      /*
       * ROCKET_PW_WTEST: overwrite the whole pointwise weight buffer with one
       * value. A 1x1 conv's regcmd now matches the vendor byte for byte apart
       * from two registers shown inert and two requant fields that are not
       * comparable across differently quantized models, and this layout is
       * confirmed against the vendor's own compiled buffer (a position-encoded
       * 1x1 compiled on the host reads back oc-major with ic contiguous). Yet
       * the output is constant across different inputs, which no weight value
       * can cause. If the output does not move when every weight becomes 0x7f,
       * the CMAC is not reading this buffer at all.
       */
      if (getenv("ROCKET_PW_WTEST"))
         memset(weights_out, 0x7f, weights_size);

      if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS)) {
         static int task = 0;
         rkt_dump_buffer(weights_out, "weights", 0, task++, 0, weights_size);
      }

      pipe_buffer_unmap(pcontext, transfer_out);
      pipe_buffer_unmap(pcontext, transfer_in);
      return rsc;
   }

   /*
    * How many input channels go in one weight group. Board, round 126: a
    * pointwise is correct at 32 input channels and wrong at 64 and 128, on
    * standalone models under both CBUF budgets, and the width makes no
    * difference at all: 64 to 128 gives the same 40 of 128 channels and the
    * same maxdiff 149 at 56 wide and at 28.
    *
    * 32 is exactly this boundary. At or below it there is one ic1 group and
    * the grouping never has to be right; above it there are two or more and it
    * does. The depthwise path already needed 64 rather than 32 here.
    *
    * ROCKET_WT_GROUP overrides, ROCKET_WT_ORDER=1 walks the taps outside the
    * groups instead of inside them.
    */
   unsigned input_channel_groups = WEIGHT_ATOMIC_SIZE;
   if (rkt_is_depthwise(poperation))
      input_channel_groups *= 2;
   {
      const char *g = getenv("ROCKET_WT_GROUP");
      if (g && !rkt_is_depthwise(poperation))
         input_channel_groups = (unsigned)strtoul(g, NULL, 0);
   }
   bool wt_taps_outside = getenv("ROCKET_WT_ORDER") != NULL;

   unsigned input_channels_1 =
      DIV_ROUND_UP(input_channels, input_channel_groups);
   unsigned input_channels_2 = MIN2(input_channels, input_channel_groups);

   unsigned n = 0;
   for (int oc1 = 0; oc1 < DIV_ROUND_UP(output_channels, WEIGHT_ATOMIC_SIZE);
        oc1++) {
      for (int g1 = 0; g1 < (wt_taps_outside ? ww * wh : input_channels_1); g1++) {
         for (int g2 = 0; g2 < (wt_taps_outside ? input_channels_1 : ww * wh);
              g2++) {
            {
               int ic1 = wt_taps_outside ? g2 : g1;
               int xy  = wt_taps_outside ? g1 : g2;
               int x = xy / wh, y = xy % wh;
               for (int oc2 = 0; oc2 < MIN2(output_channels, WEIGHT_ATOMIC_SIZE);
                    oc2++) {
                  for (int ic2 = 0; ic2 < input_channels_2; ic2++) {
                     unsigned oc = oc1 * WEIGHT_ATOMIC_SIZE + oc2;
                     unsigned ic = ic1 * input_channel_groups + ic2;
                     if (output_channels_real > 2 &&
                         oc >= ALIGN(output_channels_real, 2))
                        continue;

                     if (oc >= output_channels_real)
                        weights_out[n++] = 0x0;
                     else if (ic >= input_channels_real) {
                        if (ic2 < 16 || (input_channels_real % 32) > 16)
                           weights_out[n++] =
                              (uint8_t)(zero_point - pad_sub); /* neutral lane (0) only with ROCKET_WT_ZP_PAD */
                     } else if (pw3 && (x != 1 || y != 1))
                        /* ring tap: w == wt_zp contributes nothing to the MAC */
                        weights_out[n++] = (uint8_t)(zero_point - wt_sub);
                     else
                        weights_out[n++] = weights_in[oc][pw3 ? 0 : x][pw3 ? 0 : y][ic] -
                                           wt_sub; /* w - wt_zp (or legacy w - 0x80) */
                  }
               }
            }
         }
      }
   }

   /*
    * ROCKET_WTEST: overwrite the whole generic weight buffer with one value.
    * The pointwise path has had this since round 8; the generic path needs it
    * now because a 3x3 conv cropped from the model that computes returns
    * out_zp plus 0 to 2, which is what requant(bias) with a MAC of exactly zero
    * would give, and its regcmd and weight layout are both verified against the
    * vendor. If the output does not move when every weight becomes 0x7f, the
    * CMAC is not reading this buffer for k=3 either.
    *
    * ⚠ The control is the SAME knob on conv2d-cal, which computes correctly, so
    * forcing its weights MUST wreck it. A knob that changes nothing anywhere
    * proves nothing, which has cost this project two rounds already.
    */
   if (getenv("ROCKET_WTEST"))
      memset(weights_out, 0x7f, weights_size);

   if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS)) {
      static int task = 0;
      rkt_dump_buffer(weights_out, "weights", 0, task++, 0, weights_size);
   }

   pipe_buffer_unmap(pcontext, transfer_out);

   pipe_buffer_unmap(pcontext, transfer_in);

   return rsc;
}

static int32_t
calculate_bias_correction(struct rkt_ml_subgraph *subgraph,
                          const struct pipe_ml_operation *poperation,
                          unsigned oc, void *map)
{
   unsigned input_channels = poperation->input_tensors[0]->dims[3];
   unsigned input_zero_point = poperation->input_tensors[0]->zero_point;
   unsigned weights_width = poperation->conv.weight_tensor->dims[1];
   unsigned weights_height = poperation->conv.weight_tensor->dims[2];
   unsigned weight_zero_point = poperation->conv.weight_tensor->zero_point;
   uint8_t(*weights)[weights_width][weights_height][input_channels] = map;

   int32_t correction = 0;
   if (rkt_is_depthwise(poperation)) {
      for (unsigned x = 0; x < weights_width; x++) {
         for (unsigned y = 0; y < weights_height; y++) {
            correction += (weights[0][x][y][oc] - weight_zero_point) *
                          (input_zero_point - 0x80);
         }
      }
   } else {
      for (unsigned x = 0; x < weights_width; x++) {
         for (unsigned y = 0; y < weights_height; y++) {
            for (unsigned ic = 0; ic < input_channels; ic++) {
               correction += (weights[oc][x][y][ic] - weight_zero_point) *
                             (input_zero_point - 0x80);
            }
         }
      }
   }

   return correction;
}

/* Sum over the kernel of (weight - weight_zero_point), per output channel. */
static int32_t
calculate_weight_sum(const struct pipe_ml_operation *poperation, unsigned oc,
                     void *map, bool from_npu)
{
   unsigned input_channels = poperation->input_tensors[0]->dims[3];
   unsigned weights_width = poperation->conv.weight_tensor->dims[1];
   unsigned weights_height = poperation->conv.weight_tensor->dims[2];
   unsigned weight_zero_point = poperation->conv.weight_tensor->zero_point;
   uint8_t(*weights)[weights_width][weights_height][input_channels] = map;
   int32_t sum = 0;

   if (rkt_is_depthwise(poperation)) {
      for (unsigned x = 0; x < weights_width; x++)
         for (unsigned y = 0; y < weights_height; y++)
            sum += weights[0][x][y][oc] - weight_zero_point;
   } else {
      for (unsigned x = 0; x < weights_width; x++)
         for (unsigned y = 0; y < weights_height; y++)
            for (unsigned ic = 0; ic < input_channels; ic++)
               sum += weights[oc][x][y][ic] - weight_zero_point;
      /*
       * THE PADDED INPUT CHANNELS ARE IN THE HARDWARE'S SUM, so they have to
       * be in this one.
       *
       * Since round 197 the pointwise weight buffer is laid out to
       * ALIGN(ic, FEATURE_ATOMIC_SIZE) and since round 202 the CNA is told
       * that count, so the hardware accumulates over the padded channels too.
       * Their weights are written as biased zero, which is w_q = 0x80, so each
       * one contributes (0x80 - weight_zero_point) to sum(w_q - wt_zp) and
       * this loop, which walks the real channels only, missed all of them.
       *
       * A[oc] = bias - (in_zp - 0x80) * sw, so a short sw lands as a constant
       * offset on every pixel of the channel. Round 202 left pw33x64w56 at
       * slope 0.9997 with the offset collapsed to -35.3..-30.3, standard
       * deviation 0.85, which is the shape of exactly one missing constant.
       *
       * A shape whose ic is already a multiple of the atom pads by nothing and
       * this term is zero, which is what makes pw64x41w56 and conv2d-cal the
       * control.
       *
       * ROCKET_NO_ICPAD_SUM drops the term.
       */
      /*
       * The term is right for what the input converter writes into the pad
       * channels, zero_point - 0x80, and wrong for what an NPU layer before
       * this one leaves there: the DPU is told the real channel count and
       * writes nothing past it. Round 550 measured MobileNet V2's op 6, a 1x1
       * conv over op 5's 24 channels: alone on op 5's bytes it is within one
       * of the CPU, chained to op 5 it is 27% equal with a largest difference
       * of 54, and chained without this term 99.9% within 5. So the term
       * belongs to the converter, not to the layer.
       *
       * ROCKET_ICPAD_SUM_ALWAYS=1 applies it to every input again, the
       * control.
       */
      if (weights_width == 1 && weights_height == 1 &&
          !getenv("ROCKET_NO_ICPAD_SUM") &&
          (!from_npu || getenv("ROCKET_ICPAD_SUM_ALWAYS"))) {
         unsigned padded = rkt_pw_ic_padded(input_channels);

         sum += (int32_t)(padded - input_channels) *
                ((int32_t)0x80 - (int32_t)weight_zero_point);
      }
   }
   return sum;
}

struct pipe_resource *
rkt_fill_biases(struct rkt_ml_subgraph *subgraph,
                const struct pipe_ml_operation *poperation,
                unsigned *truncate_bits, int32_t lift_out, int32_t lift_acc)
{
   struct pipe_context *pcontext = subgraph->base.context;
   unsigned output_channels = poperation->output_tensors[0]->dims[3];
   unsigned weights_size = poperation->conv.weight_tensor->dims[1];
   struct pipe_transfer *transfer_in, *transfer_out, *transfer_weights;
   int32_t *biases_in =
      pipe_buffer_map(pcontext, poperation->conv.bias_tensor->resource,
                      PIPE_MAP_READ, &transfer_in);
   void *weights =
      pipe_buffer_map(pcontext, poperation->conv.weight_tensor->resource,
                      PIPE_MAP_READ, &transfer_weights);
   struct pipe_resource *rsc;
   /* Is this layer's input written by an NPU layer before it, rather than by
    * the input converter? See the pad term in calculate_weight_sum(). */
   bool from_npu = false;
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, op) {
      if (op->output_index == poperation->input_tensors[0]->index)
         from_npu = true;
   }
   uint32_t *biases;

   /*
    * RK3576 SDP "bias" buffer carries the asymmetric weight-zero-point
    * compensation, not just the bias. Layout established on hardware by
    * capturing the vendor buffer for identifiable convs (symmetric/asymmetric,
    * zero/non-zero bias): per group of 8 output channels, 64 bytes =
    *   [ 8x int32 A | 8x int16 B | 8x int16 C ]
    *   A[oc] = bias_q[oc] - (in_zp - 0x80) * sum_kernel(wt_q - wt_zp)
    *   B     = 0x80 - wt_zp                       (per layer)
    *   C[oc] = 16 * ( wt_sc[oc] / max_oc(wt_sc) )  (a Q4 ratio, so 1.0 = 16)
    * The CMAC accumulates with the (wt_q - 0x80) stored weights and the HW adds
    * B * per-output-input-sum + bias, which corrects for wt_zp != 0x80. mesa's
    * old single-uint32-per-channel bias left this uncompensated, so every layer
    * with an asymmetric weight zero point drifted/saturated.
    */
   if (rkt_screen(subgraph->base.context->screen)->soc == RKT_SOC_RK3576 &&
       !getenv("ROCKET_RK3588_SDP")) {
      unsigned wt_zp = poperation->conv.weight_tensor->zero_point;
      int32_t in_zp = poperation->input_tensors[0]->zero_point;
      unsigned groups = DIV_ROUND_UP(output_channels, 8);
      /*
       * Where the fp16 weight scale table starts, which is the end of the
       * per-channel record table and differs between a regular conv and a
       * depthwise one. rkt_regcmd.c points 0x5024 past the same two regions,
       * so both files call the same helper and cannot drift apart.
       */
      unsigned table_bytes =
         rkt_coef_table_bytes(rkt_is_depthwise(poperation), output_channels);
      /*
       * The DPU_RDMA reads a per-channel BS *float* surface from 0x5024 (=
       * bias + groups*64) for ALL output channels. The vendor's buffer for this
       * conv is 20800B; ours was groups*64+0x100 = 1280B, so the RDMA read ran
       * ~19.5KB past the BO end -> IOMMU fault / RDMA stall -> the CMAC read zero
       * weights (core wt_rd=0) = the wall. Size the BO to cover the read: the int
       * A/B/C table (groups*64) plus a float region bounded by the full weight
       * count (the float surface can hold no more floats than there are weights).
       * The float content stays zeroed here -- filling it with the dequant-weight
       * surface is a separate TODO; this only stops the out-of-bounds stall.
       */
      unsigned wt_elems = poperation->conv.weight_tensor->dims[0] *
                          poperation->conv.weight_tensor->dims[1] *
                          poperation->conv.weight_tensor->dims[2] *
                          poperation->conv.weight_tensor->dims[3];
      /* The vendor float surface is ~5192 floats regardless of conv size, so for
       * small (e.g. 1x1) convs wt_elems alone under-allocates and the SDP reads
       * past the BO -> stall. Floor the float region generously. */
      /*
       * ROCKET_FS_ELEMS: override the float region's element count.
       *
       * This is the one thing left in the coefficient buffer that depends on the
       * kernel size, and the kernel size is the dividing line: 5x5 computes and
       * 3x3 and 1x1 do not, on the same model with only the kernel cropped. The
       * buffer comes out 206080, 75008 and 34048 bytes for k=5, 3 and 1, because
       * wt_elems is ic*oc*k*k. Everything else about those three models is
       * verified identical or verified correct against the vendor: the regcmd,
       * the weight layout including the 32-channel grouping, the bias tensor,
       * the requant, A, B and C.
       *
       * On a constant input at in_zp the MAC is zero by construction, so all
       * three must return requant(bias). They do not: k=5 is exactly right, k=3
       * is clamped to the zero point everywhere, and k=1 goes below it. Forcing
       * this count equal across the three makes the coefficient buffer identical
       * and leaves the kernel as the only difference, which is the experiment.
       */
      if (getenv("ROCKET_FS_ELEMS"))
         wt_elems = (unsigned)strtoul(getenv("ROCKET_FS_ELEMS"), NULL, 0);
      unsigned bufsize =
         table_bytes + MAX2(wt_elems, 8192) * sizeof(float) + 0x100;
      uint8_t *b8;

      /*
       * A = 0x80 * (sw + bias). The 0x80 (2^7) matches the RK3576 CMAC
       * accumulator, which runs 2^7 hotter than an unscaled integer conv; the
       * OUT_CVT shift carries a matching +7 to divide both the conv and this
       * bias back down (see rkt_out_shift_add). Dropping the 0x80 here was
       * tried on the board and did not de-saturate (the conv accumulator is
       * scaled regardless of A), confirming the factor belongs on both terms.
       * The default drops it; ROCKET_BIAS_SCALE80=1 applies it for comparison.
       */
      int a_scale = getenv("ROCKET_BIAS_SCALE80") ? 0x80 : 1; /* default 1: the HW does not scale A by 0x80 */

      *truncate_bits = 0;
      rsc = pipe_buffer_create(pcontext->screen, 0, PIPE_USAGE_DEFAULT, bufsize);
      b8 = pipe_buffer_map(pcontext, rsc, PIPE_MAP_WRITE, &transfer_out);
      memset(b8, 0, bufsize);

      const char *bf = getenv("ROCKET_BIAS_FILE");
      if (bf) {
         /* MILESTONE: load the known-good vendor BS surface verbatim, to confirm
          * the live Teflon path computes a correct conv given the right bytes. */
         FILE *f = fopen(bf, "rb");
         if (f) {
            size_t n = fread(b8, 1, bufsize, f);
            fclose(f);
            fprintf(stderr, "rocket: loaded %zu bias bytes from %s\n", n, bf);
         } else {
            fprintf(stderr, "rocket: ROCKET_BIAS_FILE %s: open failed\n", bf);
         }
      } else {
         /*
          * Interleaved [8x int32 A | 8x int16 B | 8x int16 C] per 8-oc group --
          * the layout the RK3576 SDP wants, matched byte-for-byte to the vendor's
          * captured buffer for position-encoded per-axis convs. A and B were
          * already right:
          *    A[oc] = 0x80 * (sum_kernel(wq - wt_zp) + bias[oc])  (a_scale*(sw+bias))
          *    B     = 0x80 - wt_zp
          * The missing piece is C, the per-channel requant multiplier, validated
          * byte-exact on the board (pw_oc/pw_ic, 256/256):
          *    C[oc] = round(2^14 * wt_sc[oc] / max_oc(wt_sc))
          * It is *relative* (the max-scale channel = 0x4000); the absolute scale
          * rides the per-layer OUT_CVT shift. For a per-tensor conv every scale is
          * equal -> C = 0x4000 for all channels. The float surface (@groups*64)
          * stays zeroed -- the board test is whether ABC alone now computes, i.e.
          * whether that surface is even load-bearing once C is correct.
          */
         const float *wscales = poperation->conv.weight_tensor->scales;
         float max_sc = wscales ? wscales[0] : 1.0f;
         if (wscales)
            for (unsigned oc = 1; oc < output_channels; oc++)
               if (wscales[oc] > max_sc)
                  max_sc = wscales[oc];

         /*
          * ROCKET_DW_FLOATBIAS: a DEPTHWISE layer takes a float32 bias per
          * output channel, not the int32 A/B/C table.
          *
          * Captured from the vendor runtime with the single-variable pair
          * sv_rgu and sv_dwu, ic = oc = 32 at 112x112, k=3, s=1, only `groups`
          * differing, whose biases are known here exactly:
          *
          *   regular    int32 A/B/C table at bo01+0x2400, correlating +0.9972
          *              with the per-channel weight sum, and NO float bias
          *              anywhere in the buffer
          *   depthwise  the float32 bias array BYTE FOR BYTE at bo01+0x3198,
          *              and NO A/B/C table (+0.0000 where the regular one
          *              gives +0.9972)
          *
          * The two formats are mutually exclusive, and the register that
          * selects between them is one this driver already sets correctly:
          * 0x501c is 0x0710 for a regular conv and 0x0510 for depthwise, which
          * rkt_regcmd.c emits. So mesa has been telling the DPU to read this
          * surface in depthwise mode and then filling it with the regular
          * integer table. That is why a depthwise layer fires and saturates,
          * collapsing to 6 distinct values against a 101-value reference,
          * rather than producing nothing.
          */
         /*
          * A DEPTHWISE layer uses a 48 byte coefficient record, not the 64
          * byte one.
          *
          * Decoded from the vendor runtime capture (sv_dwu, ic = oc = 32 at
          * 112x112, k=3, s=1, weights and bias known here exactly). The
          * register 0x5020 points at bo01+0x240, which is immediately after the
          * 576 byte depthwise weight buffer, and the table there decodes as
          *
          *    A   8 x int32  at +0     the bias plus the weight sum term
          *    C   8 x int16  at +32    the per-channel multiplier
          *    (no B)                   record is 48 bytes, not 64
          *
          * against a regular conv's A at +0, B at +32, C at +48 in 64 bytes.
          * With the 48 byte record A correlates +0.9696 with the known
          * per-channel weight sum and C peaks at exactly 0x4000, which is the
          * layout's own signature; with the 64 byte record both collapse, to
          * -0.15 and a maximum that is not 0x4000.
          *
          * ⚠ This corrects two earlier conclusions in FINDINGS.md that said the
          * vendor emits no per-channel coefficient table for depthwise. Both
          * scans tried 64, 32 and 128 byte blocks and never 48, so they missed
          * a table that was there.
          *
          * mesa writing 64 byte records means every channel's A and C are read
          * from the wrong offsets, which is why a depthwise layer fires and
          * saturates rather than producing nothing.
          */
         /*
          * DEFAULT for depthwise: the 48 byte record, decoded element for
          * element from the vendor runtime capture.
          *
          * sv_dwu's 0x5020 points at bo01+0x240, immediately past its 576 byte
          * weight buffer, and its 0x5024 448 bytes later. Taking the last 64 of
          * those as the fp16 scale table leaves 384 bytes, which read as eight
          * records of
          *
          *    A   8 x int32  at +0
          *    C   8 x int16  at +32
          *    (no B)
          *
          * in plain channel order, records four to seven zero. C came back as
          * round(0x4000 * wt_sc[oc] / max(wt_sc)) for all 32 channels, and A as
          *
          *    A[oc] = round(bias / (in_sc * wt_sc[oc]))
          *            + (in_zp - 0x80) * (N * wt_zp[oc] - sum(w_q))
          *
          * for all 32 channels of BOTH models, with nothing fitted: the
          * calibration set was generated here so in_sc and in_zp are known.
          * Since calculate_weight_sum() already returns sum(w_q - wt_zp), that
          * is exactly `bias - (in_zp - 0x80) * sw`, the expression this file
          * has used for A all along. So A needed no change; the record shape,
          * the record count and where the fp16 table lands after it did.
          *
          * ⚠ This corrects the earlier conclusion, in FINDINGS.md and in the
          * ROCKET_DW_FLOATBIAS comment below, that the vendor emits no
          * per-channel table for depthwise. It emits one; it is not in the
          * .rknn, librknnrt builds it at load time, and every search that
          * looked for it in the model file was looking in the wrong place.
          *
          * ROCKET_DW_REC64 restores the regular 64 byte record, which is the
          * control: it has to reproduce the old depthwise behaviour exactly.
          *
          * ROCKET_DW_ASHIFT=N scales A alone, left for N > 0 and right for
          * N < 0.
          *
          * Round 57 swept the OUT_CVT shift from -3 to +3 on the honest
          * metric and COMPUTED never moved off 1 on mn_dw1 or 2 on mn_dw25,
          * while the same knob at +1 takes conv2d-cal from 128 of 128 to 0, so
          * it does reach the hardware. A global scale cannot be what is left.
          *
          * What a global output shift CANNOT fix is a mismatch between the two
          * things that are added before it. A is added to the MAC, and if the
          * depthwise accumulator runs at a different power of two from the
          * regular one then A and the MAC are in different units and shifting
          * the sum moves both together. The signature is already visible
          * offline: sorting mn_dw1's channels by |A| puts every channel whose
          * output saturates at one end, which is what an A that is far too
          * large for its MAC looks like. rkt_fill_biases carries the same idea
          * for regular convs as ROCKET_BIAS_SCALE80, defaulting off because it
          * measured wrong there.
          */
         if (rkt_is_depthwise(poperation) && !getenv("ROCKET_DW_REC64")) {
            const char *ash = getenv("ROCKET_DW_ASHIFT");
            int a_sh = ash ? atoi(ash) : 0;
            const char *dwc = getenv("ROCKET_DW_C_VALUE");

            for (unsigned oc = 0; oc < output_channels; oc++) {
               int32_t sw = calculate_weight_sum(poperation, oc, weights, from_npu);
               unsigned g = oc / 8, i = oc % 8;
               int32_t *A = (int32_t *)(b8 + g * 48 + i * 4);
               int16_t *C = (int16_t *)(b8 + g * 48 + 32 + i * 2);
               float rel = wscales ? (wscales[oc] / max_sc) : 1.0f;
               int64_t a = (int64_t)biases_in[oc] - (int64_t)(in_zp - 0x80) * sw;

               if (a_sh > 0)
                  a <<= a_sh;
               else if (a_sh < 0)
                  a >>= -a_sh;
               /*
                * THE LIFT BELONGS HERE TOO, and round 251 is what leaving it
                * out looks like. rkt_fill_regcmd takes the lift back out of the
                * output offset for EVERY task, this record included, so a
                * depthwise whose A was never lifted gets the compensation
                * without the thing being compensated. Every MobileNet layer
                * carrying a depthwise broke that way while mn_L00, a plain
                * first convolution, stayed correct at 32 of 32.
                *
                * Added after the ASHIFT because the lift is defined in the
                * requant domain, which is where A lands. ASHIFT defaults to 0
                * and deliberately warps A against the MAC when it does not, so
                * the two do not compose and this is only right at 0.
                */
               {
                  float in_sc = poperation->input_tensors[0]->scale;
                  float wt_sc = wscales
                                   ? wscales[oc]
                                   : poperation->conv.weight_tensor->scale;
                  float out_sc = poperation->output_tensors[0]->scale;
                  float mult = in_sc * wt_sc / out_sc;
                  float lift = (float)lift_out;
                  /*
                   * The offset takes the LIFT back out and knows nothing about
                   * the rounding term, which is the point: one is compensated
                   * and the other is a correction that has to survive.
                   */
                  float bias = lift + rkt_out_round();

                  if (lift_acc >= 0)
                     a += lift_acc;   /* rkt_out_lift_search: no knob set */
                  else if (mult > 0.0f && bias != 0.0f)
                     a += (int64_t)(bias / mult + (bias > 0 ? 0.5f : -0.5f));
                  a += rkt_a_bias();
               }
               *A = (int32_t)a;
               /*
                * Q4, matching the regular path a few lines below rather than
                * the vendor's Q14. The vendor writes 0x4000 * rel, but this
                * driver's OUT_CVT is its own and the regular path is byte
                * exact on hardware with 16 * rel while 0x4000 * rel railed the
                * output. Keeping one convention across both records is what
                * makes the depthwise result comparable with the regular one.
                * ROCKET_DW_C14 writes the vendor's Q14 instead.
                *
                * ⚠ ROCKET_DW_C_VALUE, not ROCKET_C_VALUE. Round 57 swept
                * ROCKET_C_VALUE on a depthwise model and got results identical
                * to the default at 4 and at 64, which looked like C being
                * inert. It is not evidence: that variable is only read by the
                * regular branch below, so the sweep never changed anything.
                * Those two tests are void, the same way round 50 was void.
                */
               *C = dwc ? (int16_t)strtol(dwc, NULL, 0)
                        : getenv("ROCKET_DW_C14") ? (int16_t)(0x4000 * rel)
                                                  : (int16_t)(16.0f * rel + 0.5f);
            }
            goto biases_done;
         }

         if (rkt_is_depthwise(poperation) && getenv("ROCKET_DW_FLOATBIAS")) {
            float *fb = (float *)b8;
            const float *bsc = poperation->conv.weight_tensor->scales;
            float wt_sc = poperation->conv.weight_tensor->scale;
            float in_sc = poperation->input_tensors[0]->scale;
            for (unsigned oc = 0; oc < output_channels; oc++) {
               float sc = (bsc ? bsc[oc] : wt_sc) * in_sc;
               fb[oc] = (float)biases_in[oc] * sc;
            }
            goto biases_done;
         }

         for (unsigned oc = 0; oc < output_channels; oc++) {
            int32_t sw = calculate_weight_sum(poperation, oc, weights, from_npu);
            unsigned g = oc / 8, i = oc % 8;
            int32_t *A = (int32_t *)(b8 + g * 64 + i * 4);
            int16_t *B = (int16_t *)(b8 + g * 64 + 32 + i * 2);
            int16_t *C = (int16_t *)(b8 + g * 64 + 48 + i * 2);
            float rel = wscales ? (wscales[oc] / max_sc) : 1.0f;
            /*
             * A (BS ALU add operand) = bias_in - (in_zp-0x80)*sw. The HW MAC computes
             * Sum(in-0x80)(w-wt_zp) (the B term corrects wt_zp); the true conv numerator
             * is Sum(in-in_zp)(w-wt_zp) = MAC - (in_zp-0x80)*sw, a per-channel constant
             * that folds into the bias. For in_zp=0x80 this is just bias_in. The old
             * A = 0x80*(sw+bias) was wrong on both counts (the 0x80 railed A; +sw had the
             * wrong sign/coefficient). ROCKET_BIAS_NOSW drops the in_zp correction.
             */
            int32_t inzp_corr = ((int32_t)in_zp - 0x80) * sw;
            int32_t bterm = getenv("ROCKET_BIAS_NOSW") ? biases_in[oc]
                                                       : (biases_in[oc] - inzp_corr);
            *A = a_scale * bterm;
            /*
             * ROCKET_DW_ATEST: for depthwise ONLY, force A (the BS ALU add operand,
             * added to the MAC before requant) to a huge constant. output = requant(MAC
             * + A). If dw1 output goes NONZERO -> the DPU/requant/output path is alive and
             * A flows through -> the dw zero is the MAC (CMAC operands not read from CBUF).
             * If output stays 0x00 even with huge A -> the dw DPU/output path itself is dead.
             */
            /*
             * ROCKET_ATEST: the same probe, for any op rather than depthwise only.
             * A 1x1 conv writes a full surface of exactly out_offset, meaning
             * MAC + A came out as 0, and its output is unmoved by the weights, by
             * the input, and by dropping -128*sum(w) from A. If forcing A to a
             * value that must saturate the requant still leaves the output at
             * out_offset, the DPU is not reading the coefficient buffer either
             * and the dead stage is upstream of everything. If the output does
             * move, the DPU reads A fine and only the CNA to CMAC path is dead.
             */
            /*
             * THE LIFT. charsiu round 163 measured the RK3576 output stage on
             * this silicon with a control that separates a floor at zero from a
             * rail at -128, and it is
             *
             *    out = clamp(max(requant, 0) + offset, -128, 127)
             *
             * so the clamp comes BEFORE the offset and a negative requant is
             * gone before the offset can do anything about it. That is the
             * whole of the floor at the output zero point that conv2d-cal has
             * shown since June.
             *
             * Adding 128/mult to A raises the surface by exactly 128 in the
             * requant domain, which puts every value a signed byte can hold
             * above the floor, and offset = out_zp - 0x80, which this driver
             * already emits, takes the same 128 back:
             *
             *    max(rq + 128, 0) + (out_zp - 128) = rq + out_zp for rq >= -128
             *
             * The lift goes into an int32 accumulator and comes out in the
             * output domain, so the only cost is the rounding the requant
             * already had. The per channel multiplier is in_sc * wt_sc[oc] /
             * out_sc, since C carries the channel's share as 16 * relative.
             *
             * ROCKET_NO_LIFT is the control: with it the negative half of a two
             * sided output must come back flat at the output zero point.
             */
            if (!getenv("ROCKET_NO_LIFT")) {
               float in_sc = poperation->input_tensors[0]->scale;
               float wt_sc = wscales ? wscales[oc]
                                     : poperation->conv.weight_tensor->scale;
               float out_sc = poperation->output_tensors[0]->scale;
               float mult = in_sc * wt_sc / out_sc;
               /*
                * ROCKET_LIFT is the amount, in the requant domain, and it is a
                * knob rather than a constant because charsiu's 128 was measured
                * against charsiu's own output convention. If the two drivers
                * agree, 128 is right and 0 reproduces today's floor; if they do
                * not, the response across a sweep says by how much.
                */
               float lift = (float)lift_out;
               /*
                * The offset takes the LIFT back out and knows nothing about
                * the rounding term, which is the point: one is compensated and
                * the other is a correction that has to survive.
                */
               float bias = lift + rkt_out_round();

               if (lift_acc >= 0)
                  *A += lift_acc;   /* rkt_out_lift_search: no knob set */
               else if (mult > 0.0f && bias != 0.0f)
                  *A += (int32_t)(bias / mult + (bias > 0 ? 0.5f : -0.5f));
               *A += rkt_a_bias();
            }
            if (getenv("ROCKET_ATEST"))
               *A = (int32_t)strtoul(getenv("ROCKET_ATEST"), NULL, 0);
            if (getenv("ROCKET_DW_ATEST") && rkt_is_depthwise(poperation)) {
               /* MODERATE A: big enough that requant(0+A) clearly saturates the
                * output (~255) but small enough to NOT overflow (A*cvt_scale). For
                * dw1 (cvt_scale~0x4ace shift 0x10): A=0x2000 -> ~255. (0x40000000
                * was too large -> ambiguous wrap.) ROCKET_DW_ATEST=<hex> overrides. */
               uint32_t av = (uint32_t)strtoul(getenv("ROCKET_DW_ATEST"), NULL, 0);
               *A = (av > 1) ? (int32_t)av : 0x2000;
            }
            /*
             * ROCKET_B_VALUE: force the wt_zp correction operand. The hardware
             * MAC computes sum((in - 0x80) * (w - 0x80)) while the true conv is
             * sum((in - in_zp) * (w - wt_zp)), and B carries the difference,
             * which is proportional to the input sum over the kernel window and
             * therefore to the TAP COUNT: 400 taps at 5x5, 144 at 3x3, 16 at
             * 1x1.
             *
             * That matters because a constant input at exactly in_zp makes
             * (in - 0x80) zero, so the MAC is zero by construction and the
             * output has to be requant(bias), identical for every kernel size,
             * since cropping conv2d-cal's kernel leaves its bias and its
             * requant untouched. On hardware it is not identical: the baseline
             * comes back with 12 distinct values at 5x5, 45 at 1x1, and a flat
             * zero point at 3x3. Something k-dependent is being added to a MAC
             * that should be zero, and B is the only k-dependent term.
             */
            /*
             * ROCKET_B_PERCH: B is PER CHANNEL in the vendor, not per layer.
             *
             * Decoded from the runtime capture. sv_rgu's B column holds 26
             * distinct values across 32 channels, ranging -25 to 23 with a mean
             * of 0.16, and correlates with nothing: not the bias, the weight
             * sum, A, C or the scale. A small spread centred on zero is exactly
             * what 0x80 - wt_zp[oc] looks like when the per-channel zero points
             * sit near 128, which is what an asymmetric uint8 quantiser
             * produces.
             *
             * This file has only ever used the scalar
             * `weight_tensor->zero_point`, but `pipe_tensor` carries a
             * `zero_points` array beside `scales`, and rkt_ml.c already tests
             * it to decide whether a tensor is per-axis quantised. So the
             * per-channel zero point is available and has never been used here.
             */
            const int *wzp = poperation->conv.weight_tensor->zero_points;
            int zp_oc = (wzp && getenv("ROCKET_B_PERCH")) ? wzp[oc] : (int)wt_zp;
            *B = getenv("ROCKET_B_VALUE")
                    ? (int16_t)strtol(getenv("ROCKET_B_VALUE"), NULL, 0)
                    : (int16_t)(0x80 - zp_oc);
            /*
             * C is a Q14 per-channel scale ratio (=0x4000 for the max-scale channel).
             * If the HW does NOT apply a built-in >>14 after the BS C-multiply, this
             * 2^14 compounds with the OUT_CVT cvt_scale -> ~2^14 over-scale -> the
             * output rails (binary, amplitude-invariant). ROCKET_C_VALUE forces C so we
             * can test: C=1 -> if output de-saturates/correct, the >>14 is missing and
             * the 2^14 was the over-scale; if it collapses to out_zp, the HW does shift
             * and C=0x4000 was right (bug elsewhere).
             */
            /*
             * C is the per-channel scale RATIO (max-scale channel = 1.0) applied by the
             * BS stage, which then shifts right by 4 (Q4) -- so 1.0 = 16, NOT 0x4000.
             * Emitting Q14 (16384*rel) over-scaled by 2^10 and railed the output; Q4
             * (16*rel) gives 93.8% byte-exact vs the relu reference on conv2d-cal. The
             * absolute scale lives in the OUT_CVT cvt_scale (which already = conv_scale).
             * NB Q4 is coarse for per-axis (1/16 ratio steps); fine if per-tensor (rel=1).
             */
            const char *cval = getenv("ROCKET_C_VALUE");
            *C = cval ? (int16_t)strtol(cval, NULL, 0)
                      : (int16_t)(16.0f * rel + 0.5f);
         }

         /*
          * The per-channel record table is read in whole groups of 8 channels,
          * and the loop above only fills the channels the layer really has, so
          * an output channel count that is not a multiple of 8 leaves the rest
          * of the last group at zero. A zero C is a zero requant multiplier.
          *
          * Board, round 136: with 64 input channels at 56 wide, 40 and 64
          * output channels are correct and 34, 36, 41 and 47 are EMPTY
          * convolutions, every channel pinned at the output zero point rather
          * than merely wrong past 34. 33 comes back a flat 128. Those are
          * exactly the counts that leave a partial group, and the two that
          * work are exactly the multiples of 8.
          *
          * So carry the last real channel's record across the rest of its
          * group. Nothing reads those channels, so any valid record will do,
          * and a copy is the one that cannot introduce a new value.
          *
          * ROCKET_OC_NOPAD leaves them zero, which is the control: it has to
          * put the empty convolution back.
          */
         if (!rkt_is_depthwise(poperation) && !getenv("ROCKET_OC_NOPAD") &&
             output_channels % 8) {
            unsigned last = output_channels - 1;
            unsigned lg = last / 8, li = last % 8;
            int32_t a_last = *(int32_t *)(b8 + lg * 64 + li * 4);
            int16_t b_last = *(int16_t *)(b8 + lg * 64 + 32 + li * 2);
            int16_t c_last = *(int16_t *)(b8 + lg * 64 + 48 + li * 2);

            for (unsigned oc = output_channels; oc < ALIGN(output_channels, 8);
                 oc++) {
               unsigned g = oc / 8, i = oc % 8;

               *(int32_t *)(b8 + g * 64 + i * 4) = a_last;
               *(int16_t *)(b8 + g * 64 + 32 + i * 2) = b_last;
               *(int16_t *)(b8 + g * 64 + 48 + i * 2) = c_last;
            }
         }
biases_done:

         /*
          * (b) board test: the zeroed float surface stalls the SDP (core
          * wt_rd=0) -- it is load-bearing. Fill it with a DERIVABLE candidate
          * (the dense dequant weights) to ask whether a correct ABC + any valid
          * derivable surface computes, or whether the vendor's exact (blob)
          * tiling is required. ROCKET_FS_ZERO=1 reverts to the zeroed surface.
          */
         if (getenv("ROCKET_FS_SKELETON")) {
            /*
             * DERIVABLE SKELETON ONLY: the in_sc constant block + the per-channel
             * bias array (= -bias_float[oc]); the data-dependent weight scatter is
             * left zeroed. Tests whether that scatter is load-bearing or whether
             * the engine computes on the skeleton alone (=> per-axis fully
             * derivable). Offsets are the captured layout of the 16->128 pointwise
             * float surface (bias contiguous @ slot 2674+oc; in_sc block @1216).
             */
            float *fs = (float *)(b8 + groups * 64);
            unsigned fcap = (bufsize - groups * 64) / sizeof(float);
            float in_sc = poperation->input_tensors[0]->scale;
            const float *wsc = poperation->conv.weight_tensor->scales;
            for (unsigned i = 1216; i < 1216 + 1456 && i < fcap; i++)
               fs[i] = in_sc;
            for (unsigned oc = 0; oc < output_channels; oc++) {
               float wt = wsc ? wsc[oc] : poperation->conv.weight_tensor->scale;
               unsigned slot = 2674 + oc;
               if (slot < fcap)
                  fs[slot] = -(float)biases_in[oc] * in_sc * wt;
            }
         } else if (!getenv("ROCKET_FS_ZERO") &&
                    !getenv("ROCKET_FS_FLOATS") &&
                    !getenv("ROCKET_FS_TABLE_OVER") &&
                    !getenv("ROCKET_FS_HOLE")) {
            /*
             * ONE CONSTANT WORD at groups*64, and nothing else in the region.
             *
             * What used to be here was a float32 array with one entry per
             * weight, MAX2(ic*oc*k*k, 8192) of them, 197888 bytes for
             * conv2d-cal. Measured on hardware, per output channel:
             *
             *   keep 1936, 1600, 1024, 512, 256, 128, 64, 32, 16, 8, 4 bytes
             *       of it and zero the rest        every channel still correct
             *   keep 0                             no channel correct
             *
             * so only the first four bytes were ever doing anything. Varying
             * that word then showed it is not read as a float at all: flipping
             * its sign changes nothing, doubling it changes nothing, and
             * clearing its low byte, worth 0.0005 as a float, destroys every
             * output channel. Twenty four words later the requirement is
             *
             *   (w & 0x3f) == 0x04   and   ((w >> 6) & 0xff) >= T
             *
             * with T somewhere in (0x21, 0x3f]; bits 14, 15 and everything
             * above them are free. 0x1004 satisfies it and is used here.
             *
             * ⚠ This is why the 3x3 kernel never worked. The old code filled
             * that word with a dequantised weight, so whether a model computed
             * came down to whether its FIRST WEIGHT happened to carry the right
             * bits. conv2d-cal's did and cal_k3's did not, and every attempt to
             * explain the difference in terms of kernel size was chasing that
             * coincidence. With the constant, conv2d-cal, cal_s1, cal_oc16 and
             * cal_k3 are all correct on every output channel.
             *
             * ROCKET_FS_FLOATS restores the old surface, ROCKET_FS_F0 sets this
             * word to something else.
             */
            /*
             * ROCKET_FS_FILL=<n>: write the word into the first n slots
             * instead of just the first, 0 meaning fill the whole region.
             *
             * One word is enough at 128 output channels and at 16, measured
             * both ways. It is NOT enough at 1024: mn_pw24 gets 297 of its
             * 1024 channels with any single known-good word and 408 with the
             * old per-weight float surface, which is worse than the surface it
             * replaced. Whatever is consumed there scales with something this
             * layer has more of, and the floats satisfy the requirement for
             * more channels by accident than one word does on purpose.
             */
            /*
             * Write the per-channel weight scale as fp16, one entry per
             * output channel, which is what the vendor puts here.
             *
             * Decoded from the runtime capture. The surface 0x5020 points at is
             *
             *    [A/B/C table]                 64 B per 8 channels regular,
             *                                  48 B per 8 channels depthwise
             *    [oc x fp16 weight scale]      2 bytes per channel
             *    0x5024 ->  0x0E0E, then zeros
             *
             * and the 32 uint16 immediately before the 0x5024 target decode as
             * fp16 matching the per-channel scale implied by A at +0.998.
             *
             * That is what this driver has been writing a single magic word
             * into: mesa's 0x5024 is bias_addr + groups*64, which lands ON this
             * table rather than past it, and the constant 0x1004 found by
             * sweeping is simply fp16 0.00049, a plausible small scale. So the
             * bitfield rule fitted in rounds 36 and 37 was describing valid
             * fp16 encodings all along.
             */
            uint32_t *fs32 = (uint32_t *)(b8 + table_bytes);
            /*
             * ⚠ No `goto biases_done` here: that label is EARLIER in the
             * function, so jumping to it re-executes everything between and
             * spins forever. It did, on the board, and looked like a hang.
             * Write the table and skip the constant word with a flag instead.
             */
            /*
             * The slot holds the per-channel REQUANT MULTIPLIER, in_sc *
             * wt_sc[oc] / out_sc, as fp16. Not the weight scale.
             *
             * Round 47 wrote the weight scale and every working shape broke,
             * because conv2d-cal's weight scale is 3.9125464 and fp16 of that
             * is 0x43d3, the value round 28 already proved fails. Reading the
             * words rounds 36 and 37 swept, as fp16, gives the window directly:
             *
             *   pass   0.000474 0.00049 0.000521 0.002937 0.003059 0.003181 0.008331
             *   fail   0.00013 and below, 2.13 and above
             *
             * and in_sc * wt_sc / out_sc for conv2d-cal is 0.00095521, inside
             * it, while wt_sc alone is far outside. That also explains the
             * magic word: 0x1004 is 0.00049, the same order as the real
             * multiplier, and the vendor's captured entries are around 0.0012.
             *
             * ROCKET_SCALE_TABLE_WT writes the weight scale instead, which is
             * what round 47 tested and is kept only so the comparison can be
             * repeated.
             */
            /*
             * DEFAULT since round 52, which measured it: the fp16 per-channel
             * weight scale table, with the second operand moved past it, gives
             * 128/128 on conv2d-cal, cal_k3 and cal_k1, the same as the old
             * arrangement, and it is the vendor's layout rather than a
             * constant sitting where a table belongs.
             *
             * ROCKET_SCALE_OFF restores the single word at groups*64.
             */
            /*
             * The FIRST CONV wants this region left ZERO.
             *
             * conv0 is 32 of 32 channels constant with the arrangement round
             * 52 made the default, and its output is exactly 128 plus the
             * OUT_CVT offset with no accumulator contribution at all: sweeping
             * the output shift over 2^16 does not move a bit of it. Both knobs
             * that skip this block entirely, ROCKET_FS_ZERO and
             * ROCKET_FS_FLOATS, bring the MAC back and bring it back
             * IDENTICALLY, distinct 254 with 4 constant channels, so the
             * content of the region is irrelevant and only writing to it is
             * not. ROCKET_SCALE_OFF, which still writes one word there, sits
             * in between at distinct 60.
             *
             * The mechanism is an address collision. fill_first_regcmd_rk3576_firstconv
             * points 0x5024, the second SDP operand, at bias_addr + 0x100 and
             * always has, while the generic path computes it. For 32 output
             * channels rkt_coef_table_bytes() is 4 * 64 = 256, which IS 0x100,
             * so round 52 began writing the fp16 scale entries exactly on top
             * of the first conv's operand.
             *
             * Round 52 changed this for every operation and was regression
             * tested only on the shapes that already passed. conv0 was not
             * among them, so this went unseen; it is in the regression set
             * permanently now.
             *
             * ROCKET_FC_SCALE_TABLE forces the table on for a first conv, as
             * the control.
             */
            bool first_conv = rkt_screen(pcontext->screen)->soc == RKT_SOC_RK3576 &&
                              !rkt_is_depthwise(poperation) &&
                              poperation->input_tensors[0]->dims[3] <= 4;
            bool scale_table = getenv("ROCKET_SCALE_OFF") == NULL &&
                               (!first_conv || getenv("ROCKET_FC_SCALE_TABLE"));
            if (scale_table) {
               uint16_t *sc16 = (uint16_t *)(b8 + table_bytes);
               const float *wsc = poperation->conv.weight_tensor->scales;
               float wt_sc = poperation->conv.weight_tensor->scale;
               float in_sc = poperation->input_tensors[0]->scale;
               float out_sc = poperation->output_tensors[0]->scale;
               /* The capture's entries match the scale implied by A at +0.998,
                * so the weight scale is the content; the requant multiplier is
                * kept behind ROCKET_SCALE_MUL for comparison. */
               bool raw = getenv("ROCKET_SCALE_MUL") == NULL;
               unsigned sc_n = rkt_scale_table_bytes(output_channels) / 2;
               for (unsigned oc = 0; oc < sc_n; oc++) {
                  unsigned src = MIN2(oc, output_channels - 1);
                  float w = wsc ? wsc[src] : wt_sc;
                  sc16[oc] = _mesa_float_to_half(raw ? w
                                                     : in_sc * w / out_sc);
               }
               /*
                * And the SECOND OPERAND surface, which round 46 forgot.
                *
                * The vendor's layout is [A/B/C][oc fp16 scales][0x0E0E, zeros],
                * with 0x5024 pointing at that last part. mesa's 0x5024 points
                * at groups*64, which is where the fp16 scales belong, so the
                * word this driver writes there has been serving as the second
                * operand all along. That is why sweeping it mattered and why
                * the "bitfield rule" of round 36 exists at all: it describes
                * what mesa's second operand tolerates, not a scale format.
                *
                * The vendor's second operand starts with 0x0E0E and is zero
                * after it, identically in both captured models. Round 46 moved
                * the pointer past the scale table but never wrote anything at
                * the new target, so the DPU read zeros. Write it.
                */
               if (getenv("ROCKET_SCALE_OFF") == NULL) {
                  /*
                   * ⚠ The operand VALUE stays mesa's, not the vendor's.
                   *
                   * Round 49 wrote the vendor's 0x0E0E into the slot mesa's
                   * 0x5024 already points at and got an empty convolution,
                   * because 0x0E0E violates the round 36 rule that mesa's
                   * configuration imposes. Round 51 then moved the pointer with
                   * 0x0E0E at the new target and failed identically, whichever
                   * content the table held. Same failure, same cause.
                   *
                   * So move the pointer but keep a value mesa's own
                   * configuration accepts. ROCKET_OP2 overrides it.
                   */
                  const char *o2 = getenv("ROCKET_OP2");
                  uint32_t *op2 =
                     (uint32_t *)(b8 + table_bytes +
                                  rkt_scale_table_bytes(output_channels));
                  op2[0] = o2 ? (uint32_t)strtoul(o2, NULL, 0) : 0x1004;
               }
            }
            unsigned cap = (bufsize - table_bytes) / sizeof(uint32_t);
            const char *fill = getenv("ROCKET_FS_FILL");
            unsigned n = fill ? strtoul(fill, NULL, 0) : 1;
            if (n == 0 || n > cap)
               n = cap;
            if (!scale_table && !first_conv)
               for (unsigned i = 0; i < n; i++)
                  fs32[i] = 0x1004;
         } else if (getenv("ROCKET_FS_FLOATS") ||
                    getenv("ROCKET_FS_TABLE_OVER") || getenv("ROCKET_FS_HOLE")) {
            const float *wsc = poperation->conv.weight_tensor->scales; /* per-axis */
            float wt_sc = poperation->conv.weight_tensor->scale;
            unsigned iw = poperation->conv.weight_tensor->dims[1];
            unsigned ih = poperation->conv.weight_tensor->dims[2];
            unsigned icn = poperation->input_tensors[0]->dims[3];
            int8_t (*wqi)[iw][ih][icn] = weights;  /* per-axis weights: int8, wt_zp=0 */
            uint8_t (*wqu)[iw][ih][icn] = weights; /* per-tensor weights: uint8 */
            float *fs = (float *)(b8 + groups * 64);
            unsigned fcap = (bufsize - groups * 64) / sizeof(float);
            unsigned fi = 0;
            for (unsigned oc = 0; oc < output_channels; oc++) {
               float sc = wsc ? wsc[oc] : wt_sc;
               for (unsigned x = 0; x < iw; x++)
                  for (unsigned y = 0; y < ih; y++)
                     for (unsigned c = 0; c < icn; c++)
                        if (fi < fcap)
                           fs[fi++] = wsc ? sc * (int)wqi[oc][x][y][c]
                                          : wt_sc * ((int)wqu[oc][x][y][c] - (int)wt_zp);
            }
         }
      }

      /*
       * ROCKET_FS_PERCH=<u16>: write the region at groups*64 the way the VENDOR
       * writes it, instead of as a float array.
       *
       * A vendor capture on 2026-08-09, of two convolutions with 128 output
       * channels, shows that region holding 256 bytes of 128 uint16, one per
       * output channel, values around 5400 to 6400 and correlating +0.87 with
       * the per-channel weight scale, followed by 0e 0e and then zeros. It is a
       * per-channel 16-bit multiplier.
       *
       * What this code writes by default is a float32 dequantised weight
       * surface, thousands of entries, sized MAX2(ic*oc*k*k, 8192) floats. Same
       * address, different element type, different length, different meaning.
       *
       * The value is passed in rather than derived because the exact formula is
       * not known yet: the capture correlates with the weight scale but the two
       * captured models carry different weights, so nothing separates the
       * per-channel part from the geometry. A single constant is enough to ask
       * whether the region is load bearing at all.
       */
      /*
       * ROCKET_FS_TAIL=<path>: graft the vendor's coefficient tail on.
       *
       * A full 8192-byte dump of the vendor's buffer for two convolutions that
       * differ in kernel size AND in weights is byte identical from 0x0b90
       * onward: 5232 bytes made of a 13-byte pattern repeated 54 times, more
       * constant content, zeros, and finally 1280 uint16 all equal to 0x3c00,
       * which is fp16 1.0. Model independent, and the vendor's whole buffer is
       * about 8 KB.
       *
       * What this file writes at the same address is one float32 per weight,
       * MAX2(ic*oc*k*k, 8192) of them, which is 204800 bytes for conv2d-cal. So
       * this writes the vendor's tail at its own offset and zeroes everything
       * past the end of it, giving the buffer the vendor's shape while keeping
       * the A/B/C table this driver computes.
       *
       * ⚠ conv2d-cal is the control and it must survive: it computes today with
       * the float surface and fails when that surface is zeroed, so those floats
       * are doing something for it. If it survives this, mesa's 200 KB of floats
       * are not needed and the buffer is far simpler than assumed. If it breaks,
       * the vendor's structure cannot be grafted on piecemeal.
       */
      /*
       * ROCKET_FS_MIDZERO: zero the slice between the A/B/C table and the tail.
       *
       * With the tail grafted, everything from 0x0b90 on is byte identical
       * between models, conv2d-cal is correct and cal_k3 is still flat at the
       * zero point, so the kernel dependence is not in the tail. What is left
       * k-dependent in this buffer is 0x400 to 0x0b90, still holding the first
       * 1936 bytes of the float surface. Zeroing exactly that slice says
       * whether the buffer carries the dependence at all.
       */
      if (getenv("ROCKET_FS_MIDZERO") && bufsize > 0x0b90)
         memset(b8 + 0x400, 0, 0x0b90 - 0x400);

      /*
       * ROCKET_FS_KEEP=<n>: keep the first n bytes of the float surface and
       * zero the rest of it, up to 0x0b90.
       *
       * The extent of what this driver actually needs there has never been
       * measured. 0x0b90 was picked because that is where the VENDOR's constant
       * tail begins, which says nothing about mesa. What is known is only that
       * keeping 0x400..0x0b90 works and zeroing all of it fails, so the answer
       * is somewhere in those 1936 bytes.
       *
       * Round 30 ruled out reading it as a per-channel table: changing the first
       * 256 bytes destroys all 128 output channels uniformly rather than the 64
       * a 4-byte-per-channel layout would touch, and substituting a plausible
       * large float fails exactly like substituting zero. So stop assigning it a
       * meaning and measure its size instead.
       *
       * Sizes worth landing on, for conv2d-cal at ic=16 oc=128 k=5:
       *    512 = 128 floats = one per output channel
       *   1600 = 400 floats = ic*k*k, one output channel's worth of weights
       *   1936 = the whole slice, which must pass, and 0 must fail
       */
      /*
       * ROCKET_FS_F0=<value>: overwrite the FIRST float of the surface, and
       * nothing else. Accepts a decimal float or a 0x raw word, because it is
       * not yet established that the hardware reads it as a float at all.
       *
       * Round 32 bisected the slice down to this one word: keeping 4 bytes
       * leaves all 128 output channels correct and keeping 0 leaves none. A
       * different nonzero value there fails too, 0x43d343d3 which is about
       * 423.3, while the value mesa happens to write, -109.55, works. So one
       * scalar decides the whole layer and it has to be the right one, and the
       * question is what "right" means: the exact dequantised weight, a sign, a
       * magnitude, or a bit pattern that is not a float at all.
       */
      const char *f0 = getenv("ROCKET_FS_F0");

      /*
       * ⚠ The surface starts at groups*64, which is 0x400 only because oc=128
       * in every model probed so far. With oc=16 it is 0x80, and the knobs
       * below would have written into the A/B/C table instead of the surface,
       * making any result on such a model meaningless.
       */
      unsigned fs_off = groups * 64;
      const char *keep = getenv("ROCKET_FS_KEEP");
      if (keep && bufsize > 0x0b90) {
         unsigned n = strtoul(keep, NULL, 0);
         if (fs_off + n < 0x0b90)
            memset(b8 + fs_off + n, 0, 0x0b90 - fs_off - n);
      }

      if (f0) {
         uint32_t w;
         if (f0[0] == '0' && (f0[1] == 'x' || f0[1] == 'X')) {
            w = strtoul(f0, NULL, 16);
         } else {
            float v = strtof(f0, NULL);
            memcpy(&w, &v, sizeof(w));
         }
         memcpy(b8 + fs_off, &w, sizeof(w));
      }

      /*
       * ROCKET_FS_TABLE_OVER / ROCKET_FS_HOLE: separate the two things round 28
       * changed together.
       *
       * Round 27 zeroed 0x400..0x0b90 and conv2d-cal broke. Round 28 wrote the
       * per-channel fp16 table at 0x400 and left everything after it zero, and
       * it broke too, while the old float surface computes and the zeroed-table
       * control fails as it should. Neither round says whether what the model
       * needs is the table's own bytes or the rest of the surface behind it,
       * because both rounds moved both.
       *
       * TABLE_OVER writes the float surface exactly as the configuration that
       * computes does, then overwrites only the table's 2*oc bytes, so the
       * table is the ONLY difference from a passing run. HOLE is its
       * complement: the same surface with only those bytes zeroed.
       *
       *   TABLE_OVER computes  the table is compatible and the earlier
       *                        breakage was the zeroed remainder
       *   TABLE_OVER breaks    those bytes must hold mesa's floats, and the
       *                        offline reading does not carry over to what this
       *                        driver puts in the rest of the buffer
       *   HOLE breaks          confirms the slice is load bearing by itself,
       *                        which is what makes TABLE_OVER readable
       *   HOLE computes        the slice is NOT load bearing on its own and
       *                        round 27's failure was entirely the remainder
       */
      if (getenv("ROCKET_FS_TABLE_OVER") || getenv("ROCKET_FS_HOLE")) {
         const float *wsc = poperation->conv.weight_tensor->scales;
         float wt_sc = poperation->conv.weight_tensor->scale;
         uint16_t *fs16 = (uint16_t *)(b8 + groups * 64);
         for (unsigned oc = 0; oc < output_channels; oc++)
            fs16[oc] = getenv("ROCKET_FS_HOLE")
                          ? 0
                          : _mesa_float_to_half(wsc ? wsc[oc] : wt_sc);
      }

      const char *tailf = getenv("ROCKET_FS_TAIL");
      if (tailf && bufsize > 0x0b90) {
         FILE *f = fopen(tailf, "rb");
         if (f) {
            size_t n = fread(b8 + 0x0b90, 1, bufsize - 0x0b90, f);
            fclose(f);
            if (0x0b90 + n < bufsize)
               memset(b8 + 0x0b90 + n, 0, bufsize - 0x0b90 - n);
         }
      }

      if (getenv("ROCKET_FS_PERCH")) {
         uint16_t v = (uint16_t)strtoul(getenv("ROCKET_FS_PERCH"), NULL, 0);
         uint8_t *p8 = b8 + groups * 64;
         memset(p8, 0, bufsize - groups * 64);
         for (unsigned oc = 0; oc < output_channels; oc++)
            ((uint16_t *)p8)[oc] = v;
         ((uint16_t *)p8)[output_channels] = 0x0e0e;
      }

      if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS)) {
         static int task = 0;
         rkt_dump_buffer(b8, "biases", 0, task++, 0, bufsize);
      }
      pipe_buffer_unmap(pcontext, transfer_out);
      pipe_buffer_unmap(pcontext, transfer_weights);
      pipe_buffer_unmap(pcontext, transfer_in);
      return rsc;
   }

   rsc = pipe_buffer_create(pcontext->screen, 0, PIPE_USAGE_DEFAULT,
                            output_channels * sizeof(uint32_t));
   biases = pipe_buffer_map(pcontext, rsc, PIPE_MAP_WRITE, &transfer_out);

   // DBG("weight_scale %x\n",
   // fui(poperation->conv.weight_tensor->scale));
   /* TODO: Figure out when exactly we need to truncate */
   /* From
    * http://nvdla.org/hw/v1/ias/unit_description.html#convolution-accumulator :
    *
    * The final result of accumulator in CACC is 48bits for INT16 and 34bits for
    * INT8. The bit width between CACC and SDP is 32. For precisions INT8 and
    * INT16, there is a round and saturation operation before sending the result
    * to SDP. The precision of rounding is configured by field CLIP_TRUNCATE in
    * register D_CLIP_CFG. For FP16, the value is just converted from FP48 to
    * FP32.
    */
   if (fui(poperation->conv.weight_tensor->scale) == 0x3a88323f ||
       fui(poperation->conv.weight_tensor->scale) == 0x3c0060de ||
       fui(poperation->conv.weight_tensor->scale) == 0x3c06022d ||
       fui(poperation->conv.weight_tensor->scale) == 0x3c1642e3 ||
       fui(poperation->conv.weight_tensor->scale) == 0x3c1e3f51 ||
       fui(poperation->conv.weight_tensor->scale) == 0x3c5c8aa8 ||
       fui(poperation->conv.weight_tensor->scale) == 0x3c615e93 ||
       fui(poperation->conv.weight_tensor->scale) == 0x3c7326a2 ||
       fui(poperation->conv.weight_tensor->scale) == 0x3c783013 ||
       fui(poperation->conv.weight_tensor->scale) == 0x3d1748e6 ||
       fui(poperation->conv.weight_tensor->scale) == 0x3d282992 ||
       fui(poperation->conv.weight_tensor->scale) == 0x3d2e87ae ||
       fui(poperation->conv.weight_tensor->scale) == 0x3d77f5f6 ||
       fui(poperation->conv.weight_tensor->scale) == 0x3a9a5956 ||
       fui(poperation->conv.weight_tensor->scale) == 0x3caebc56)
      *truncate_bits = 1;
   else
      *truncate_bits = 0;

   int32_t max_bias = 0;
   int32_t max_corr = 0;
   unsigned max_num_bits = 0;
   bool retry = true;
   while (retry) {
      for (int oc = 0; oc < output_channels; oc++) {
         int32_t corr =
            calculate_bias_correction(subgraph, poperation, oc, weights);
         biases[oc] = (biases_in[oc] - corr) / (1 << *truncate_bits);

         int64_t max_val =
            (biases_in[oc] - corr + 255 * 255 * weights_size * weights_size) /
            (1 << *truncate_bits);
         unsigned num_bits = ceil(log(abs((int32_t)max_val)) / log(2)) + 1;
         max_bias = MAX2(max_bias, biases[oc]);
         max_corr = MAX2(max_corr, corr);
         max_num_bits = MAX2(max_num_bits, num_bits);

         /* TODO: This doesn't actually work, num_bits doesn't go above 19, and the
          * blob sometimes truncates way below */
         if (num_bits > 32) {
            (*truncate_bits)++;
            retry = true;
         } else
            retry = false;
      }
   }

   if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS)) {
      static int task = 0;
      rkt_dump_buffer((uint8_t *)biases, "biases", 0, task++, 0,
                      output_channels * sizeof(uint32_t));
   }

   pipe_buffer_unmap(pcontext, transfer_out);

   pipe_buffer_unmap(pcontext, transfer_weights);

   pipe_buffer_unmap(pcontext, transfer_in);

   return rsc;
}
