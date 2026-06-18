/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include <string.h>

#include "util/u_inlines.h"

#include "rkt_coefs.h"
#include "rkt_ml.h"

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
   bool is_rk3576_pointwise = soc == RKT_SOC_RK3576 &&
                              !rkt_is_depthwise(poperation) &&
                              input_channels_real > 4 &&
                              weights_width == 1 && weights_height == 1;

   if (is_rk3576_firstconv)
      weights_size = weights_width * output_channels_real * 4 * 4;
   else if (is_rk3576_pointwise)
      weights_size = input_channels_real * output_channels_real;
   else
      weights_size = weights_width * weights_height * output_channels *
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
    * followed by two weight-zero-point pad bytes, i.e. two bytes per channel:
    *
    *   buf[p*block + g*4 + 0] = w[2g  ][ky][kx]   (p = ky*KW + kx)
    *   buf[p*block + g*4 + 1] = w[2g+1][ky][kx]
    *   buf[p*block + g*4 + 2] = zp
    *   buf[p*block + g*4 + 3] = zp
    *
    * block = DIV_ROUND_UP(channels, 2) * 4, so for the 32-channel layers the
    * block is 64 bytes and the whole buffer is 9*64 = 576 bytes, matching the
    * size the CNA weight DMA is programmed with (0x101c).
    */
   if (soc == RKT_SOC_RK3576 && rkt_is_depthwise(poperation)) {
      unsigned channels = input_channels_real;
      uint8_t pad = zero_point - 0x80;
      unsigned n = 0;

      for (int y = 0; y < weights_width; y++) {        /* ky (dims[1]) */
         for (int x = 0; x < weights_height; x++) {     /* kx (dims[2]) */
            for (unsigned g = 0; g < DIV_ROUND_UP(channels, 2); g++) {
               for (unsigned s = 0; s < 2; s++) {
                  unsigned c = g * 2 + s;
                  weights_out[n++] =
                     c < channels ? weights_in[0][y][x][c] - 0x80 : pad;
               }
               weights_out[n++] = pad;
               weights_out[n++] = pad;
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
    *   the 4th kx slot (kx=3, bytes 12..15 of each oc unit)             = 0
    *
    * So each (ky, oc) is a 16-byte unit of three [R,G,B,pad] groups plus a zero
    * group; ky stride = OC*16 = 512, oc stride = 16. Total = KH * OC * 16 = 1536.
    */
   if (is_rk3576_firstconv) {
      uint8_t pad = zero_point - 0x80;
      unsigned oc_n = output_channels_real;

      memset(weights_out, 0, weights_size);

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
      unsigned ic_n = input_channels_real;
      unsigned oc_n = output_channels_real;

      for (unsigned oc = 0; oc < oc_n; oc++)
         for (unsigned ic = 0; ic < ic_n; ic++)
            weights_out[oc * ic_n + ic] = weights_in[oc][0][0][ic] - 0x80;

      if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS)) {
         static int task = 0;
         rkt_dump_buffer(weights_out, "weights", 0, task++, 0, weights_size);
      }

      pipe_buffer_unmap(pcontext, transfer_out);
      pipe_buffer_unmap(pcontext, transfer_in);
      return rsc;
   }

   unsigned input_channel_groups = WEIGHT_ATOMIC_SIZE;
   if (rkt_is_depthwise(poperation))
      input_channel_groups *= 2;

   unsigned input_channels_1 =
      DIV_ROUND_UP(input_channels, input_channel_groups);
   unsigned input_channels_2 = MIN2(input_channels, input_channel_groups);

   unsigned n = 0;
   for (int oc1 = 0; oc1 < DIV_ROUND_UP(output_channels, WEIGHT_ATOMIC_SIZE);
        oc1++) {
      for (int ic1 = 0; ic1 < input_channels_1; ic1++) {
         for (int x = 0; x < weights_width; x++) {
            for (int y = 0; y < weights_height; y++) {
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
                              zero_point - 0x80; /* TODO: Why is the blob converting to
                                                    signed? It should be unsigned. */
                     } else
                        weights_out[n++] = weights_in[oc][x][y][ic] -
                                           0x80; /* TODO: Why is the blob converting to
                                                    signed? It should be unsigned. */
                  }
               }
            }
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
                     void *map)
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
   }
   return sum;
}

struct pipe_resource *
rkt_fill_biases(struct rkt_ml_subgraph *subgraph,
                const struct pipe_ml_operation *poperation,
                unsigned *truncate_bits)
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
   uint32_t *biases;

   /*
    * RK3576 SDP "bias" buffer carries the asymmetric weight-zero-point
    * compensation, not just the bias. Layout established on hardware by
    * capturing the vendor buffer for identifiable convs (symmetric/asymmetric,
    * zero/non-zero bias): per group of 8 output channels, 64 bytes =
    *   [ 8x int32 A | 8x int16 B | 8x int16 C ]
    *   A[oc] = 0x80 * ( sum_kernel(wt_q - wt_zp) + bias_q[oc] )
    *   B     = 0x80 - wt_zp                       (per layer)
    *   C[oc] = 0x4000 - (in_zp - 0x80) * sum_kernel(wt_q - wt_zp)
    * The CMAC accumulates with the (wt_q - 0x80) stored weights and the HW adds
    * B * per-output-input-sum + bias, which corrects for wt_zp != 0x80. mesa's
    * old single-uint32-per-channel bias left this uncompensated, so every layer
    * with an asymmetric weight zero point drifted/saturated.
    */
   if (rkt_screen(subgraph->base.context->screen)->soc == RKT_SOC_RK3576) {
      unsigned wt_zp = poperation->conv.weight_tensor->zero_point;
      int32_t in_zp = poperation->input_tensors[0]->zero_point;
      unsigned groups = DIV_ROUND_UP(output_channels, 8);
      unsigned bufsize = groups * 64 + 0x100;   /* structure + zeroed X2 pad */
      uint8_t *b8;

      /*
       * A = 0x80 * (sw + bias). The 0x80 (2^7) matches the RK3576 CMAC
       * accumulator, which runs 2^7 hotter than an unscaled integer conv; the
       * OUT_CVT shift carries a matching +7 to divide both the conv and this
       * bias back down (see rkt_out_shift_add). Dropping the 0x80 here was
       * tried on the board and did not de-saturate (the conv accumulator is
       * scaled regardless of A), confirming the factor belongs on both terms.
       * ROCKET_BIAS_NOSCALE=1 drops it for comparison.
       */
      int a_scale = getenv("ROCKET_BIAS_NOSCALE") ? 1 : 0x80;

      *truncate_bits = 0;
      rsc = pipe_buffer_create(pcontext->screen, 0, PIPE_USAGE_DEFAULT, bufsize);
      b8 = pipe_buffer_map(pcontext, rsc, PIPE_MAP_WRITE, &transfer_out);
      memset(b8, 0, bufsize);

      for (unsigned oc = 0; oc < output_channels; oc++) {
         int32_t sw = calculate_weight_sum(poperation, oc, weights);
         int32_t A = a_scale * (sw + biases_in[oc]);
         int16_t B = (int16_t)(0x80 - (int32_t)wt_zp);
         int16_t C = (int16_t)(0x4000 - (in_zp - 0x80) * sw);
         uint8_t *gb = b8 + (oc / 8) * 64;
         unsigned i = oc % 8;

         *(int32_t *)(gb + 0 + i * 4) = A;
         *(int16_t *)(gb + 32 + i * 2) = B;
         *(int16_t *)(gb + 48 + i * 2) = C;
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
