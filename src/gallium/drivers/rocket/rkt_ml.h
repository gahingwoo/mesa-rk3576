/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#ifndef RKT_ML_H
#define RKT_ML_H

#include <util/u_dynarray.h>

#include "rkt_device.h"

// http://nvdla.org/hw/v1/ias/unit_description.html#convolution-buffer
#define CBUF_BANK_SIZE        32768
#define CBUF_BANKS_RK3588     12
#define CBUF_BANKS_RK356X     8
#define CBUF_ENTRIES_PER_BANK 256
#define CBUF_ENTRY_SIZE       (CBUF_BANK_SIZE / CBUF_ENTRIES_PER_BANK)
#define FEATURE_ATOMIC_SIZE   16
#define WEIGHT_ATOMIC_SIZE    32
#define ATOMIC_K_SIZE         16
#define RKT_BS_SHIFT          14

struct split_task {
   unsigned num;

   unsigned top_slice;
   unsigned bottom_slice;
   unsigned num_overlap_slices;
   unsigned num_retain_slices;
   unsigned convolutions;

   unsigned pad_top;
   unsigned pad_bottom;
   unsigned pad_left;
   unsigned pad_right;

   unsigned stride_x;
   unsigned stride_y;

   unsigned input_width;
   unsigned input_height;
   unsigned input_channels;
   unsigned input_channels_real;
   unsigned input_zero_point;
   float input_scale;
   unsigned input_data_entries;
   int input_line_stride;
   int input_surface_stride;
   unsigned input_offset;

   unsigned output_width;
   unsigned output_height;
   unsigned output_channels;
   unsigned output_channels_real;
   unsigned output_zero_point;
   float output_scale;
   int output_surface_stride;
   unsigned output_offset;

   unsigned weights_width;
   unsigned weights_height;
   unsigned weights_kernels;
   unsigned weights_zero_point;
   float weights_scale;

   unsigned input_banks;
   unsigned weights_banks;

   unsigned atomic_count;
   unsigned surfaces_per_row;

   unsigned regcfg_amount;
   uint32_t regcfg_addr;
};

struct rkt_operation {
   struct pipe_resource *regcmd;
   struct pipe_resource *weights;
   struct pipe_resource *biases;

   bool depthwise;
   bool per_channel;
   bool reuse_weights_cbuf;
   unsigned truncate_bits;
   unsigned padding_top;
   unsigned padding_bottom;
   unsigned padding_left;
   unsigned padding_right;
   unsigned stride;

   bool addition_input;
   int addition_offset;
   float addition_scale;

   unsigned input_index;
   unsigned input_width;
   unsigned input_height;
   unsigned input_channels;
   uint8_t input_zero_point;
   float input_scale;

   unsigned output_index;
   unsigned output_width;
   unsigned output_height;
   unsigned output_channels;
   uint8_t output_zero_point;
   float output_scale;

   unsigned weights_width;
   unsigned weights_height;
   uint8_t weights_zero_point;
   float weights_scale;

   int add_tensor;

   struct util_dynarray tasks; /* struct split_task */
};

struct rkt_ml_subgraph {
   struct pipe_ml_subgraph base;

   struct pipe_context *context;
   struct util_dynarray operations; /* rkt_operation */
   struct util_dynarray tensors;    /* pipe_resource* */
};

static inline struct rkt_screen *
rkt_ml_subgraph_screen(const struct rkt_ml_subgraph *subgraph)
{
   return rkt_screen(subgraph->context->screen);
}

static inline bool
rkt_is_rk356x(const struct rkt_ml_subgraph *subgraph)
{
   return rkt_ml_subgraph_screen(subgraph)->soc == RKT_SOC_RK356X;
}

/*
 * Pixels between two 16-channel surfaces of a feature map in NPU memory.
 * The RK356x DPU counts DST_SURF_STRIDE in 32-byte units, and the vendor
 * rk3566 compiler pads every surface to a multiple of 4 pixels (a 7x7 map
 * is written and read back with a 52-pixel surface stride); RK3588 packs
 * the surfaces.
 */
static inline unsigned
rkt_surface_px(const struct rkt_ml_subgraph *subgraph, unsigned width,
               unsigned height)
{
   return rkt_is_rk356x(subgraph) ? align(width * height, 4) : width * height;
}

/*
 * Channels per surface of a feature map in NPU memory (NC1HWC2's C2): 8 on
 * RK356x, 16 on RK3588. The register values are the same; only the
 * memory layout the CPU writes and reads differs.
 */
static inline unsigned
rkt_feature_c2(const struct rkt_ml_subgraph *subgraph)
{
   return rkt_is_rk356x(subgraph) ? 8 : FEATURE_ATOMIC_SIZE;
}

/*
 * Input channels as the CNA is told about them: padded to 16, except on
 * RK356x where an input of 2 to 8 channels (an RGB image) is padded only
 * to 8, one 8-channel surface, as the vendor rk3566 compiler does
 * (DATA_SIZE1 = 0x20008 for a 3-channel input).
 */
static inline unsigned
rkt_align_input_channels(const struct rkt_ml_subgraph *subgraph, unsigned c)
{
   if (rkt_is_rk356x(subgraph) && c > 1 && c <= 8)
      return 8;
   return align(MAX2(c, FEATURE_ATOMIC_SIZE), FEATURE_ATOMIC_SIZE);
}

/*
 * Output channels per weight atom: the RK356x weight layout groups 16
 * kernels ([kernels/16][channels/32][ky][kx][16][32]), RK3588 32.
 */
static inline unsigned
rkt_weight_kernel_group(const struct rkt_ml_subgraph *subgraph)
{
   return rkt_is_rk356x(subgraph) ? 16 : WEIGHT_ATOMIC_SIZE;
}

/* RK3588: 384 KiB of CBUF, RK3566/RK3568: 256 KiB. Same bank size. */
static inline unsigned
rkt_cbuf_banks(const struct rkt_ml_subgraph *subgraph)
{
   return rkt_is_rk356x(subgraph) ? CBUF_BANKS_RK356X : CBUF_BANKS_RK3588;
}

bool
rkt_ml_operation_supported(struct pipe_ml_device *pdevice, const struct pipe_ml_operation *operation);

struct pipe_ml_subgraph *
rkt_ml_subgraph_create(struct pipe_ml_device *pdevice,
                       const struct pipe_ml_operation *poperations,
                       unsigned count);

void rkt_ml_subgraph_invoke(struct pipe_context *pcontext,
                            struct pipe_ml_subgraph *psubgraph,
                            unsigned inputs_count, unsigned input_idxs[],
                            void *inputs[], bool is_signed[]);

void rkt_ml_subgraph_read_outputs(struct pipe_context *pcontext,
                                  struct pipe_ml_subgraph *psubgraph,
                                  unsigned outputs_count,
                                  unsigned output_idxs[], void *outputs[],
                                  bool is_signed[]);

void rkt_ml_subgraph_destroy(struct pipe_ml_device *pdevice,
                             struct pipe_ml_subgraph *psubgraph);

struct rkt_resource *rkt_get_tensor(struct rkt_ml_subgraph *subgraph,
                                    unsigned idx);

bool rkt_is_depthwise(const struct pipe_ml_operation *poperation);

void rkt_dump_buffer(const uint8_t *ptr, char *name, int operation_nr,
                     int suboperation_nr, int offset, unsigned size);

#endif /* RKT_ML_H */
