/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include "pipe/p_state.h"
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "util/u_inlines.h"

#include <errno.h>
#include <math.h>
#include <string.h>
#include <xf86drm.h>

#include "drm-uapi/rocket_accel.h"

#include "rkt_coefs.h"
#include "rkt_ml.h"
#include "rkt_regcmd.h"
#include "rkt_task.h"

void
rkt_dump_buffer(const uint8_t *ptr, char *name, int operation_nr,
                int suboperation_nr, int offset, unsigned size)
{
   char buffer[255];

   snprintf(buffer, sizeof(buffer), "mesa-%s-%03u-%03u.bin", name, operation_nr,
            suboperation_nr);

   FILE *f = fopen(buffer, "wb");
   assert(f);
   fwrite(ptr + offset, 1, size, f);
   if (ferror(f)) {
      DBG("Error in writing to file: %s\n", strerror(errno));
   }
   fflush(f);
   fclose(f);
}

static void
create_tensor(struct rkt_ml_subgraph *subgraph, unsigned idx,
              unsigned size)
{
   struct pipe_context *context = subgraph->context;
   struct pipe_resource **tensors = util_dynarray_begin(&subgraph->tensors);

   assert(idx < util_dynarray_num_elements(&subgraph->tensors,
                                           struct pipe_resource *));

   struct pipe_resource *res = tensors[idx];

   if (res != NULL) {
      assert(size == pipe_buffer_size(res));
      return;
   }

   res = pipe_buffer_create(context->screen, 0, PIPE_USAGE_DEFAULT, size);
   tensors[idx] = res;
}

struct rkt_resource *
rkt_get_tensor(struct rkt_ml_subgraph *subgraph,
               unsigned idx)
{
   return rkt_resource(
      *util_dynarray_element(&subgraph->tensors, struct pipe_resource *, idx));
}

bool
rkt_is_depthwise(const struct pipe_ml_operation *poperation)
{
   unsigned input_channels = poperation->input_tensors[0]->dims[3];
   unsigned output_channels = poperation->output_tensors[0]->dims[3];

   return poperation->conv.depthwise && input_channels > 1 &&
          output_channels > 1;
}

static unsigned
calc_raw_input_size(struct rkt_ml_subgraph *subgraph,
                    struct rkt_operation *operation)
{
   unsigned input_channels_1 =
      DIV_ROUND_UP(operation->input_channels, FEATURE_ATOMIC_SIZE) * 2;
   unsigned input_channels_2 = FEATURE_ATOMIC_SIZE;

   /*
    * RK356x: exactly the padded surfaces. The doubled RK3588 size cost
    * a 1.6 MiB input buffer for a 224x224 RGB image, all of it cache
    * maintained on every inference.
    */
   if (rkt_is_rk356x(subgraph))
      return rkt_surface_px(subgraph, operation->input_width,
                            operation->input_height) *
             rkt_align_input_channels(subgraph, operation->input_channels);

   return rkt_surface_px(subgraph, operation->input_width,
                         operation->input_height) *
          input_channels_1 * input_channels_2;
}

static unsigned
calc_raw_output_size(struct rkt_ml_subgraph *subgraph,
                     struct rkt_operation *operation)
{
   unsigned output_channels_1 =
      DIV_ROUND_UP(operation->output_channels, FEATURE_ATOMIC_SIZE) * 2;
   unsigned output_channels_2 = FEATURE_ATOMIC_SIZE;

   if (rkt_is_rk356x(subgraph))
      return rkt_surface_px(subgraph, operation->output_width,
                            operation->output_height) *
             align(MAX2(operation->output_channels, 16), 16);

   return rkt_surface_px(subgraph, operation->output_width,
                         operation->output_height) *
          output_channels_1 * output_channels_2;
}

static void
compile_operation(struct rkt_ml_subgraph *subgraph,
                  struct rkt_operation *operation)
{
   struct pipe_context *pcontext = subgraph->context;
   unsigned regcfg_total_size = 0;
   struct util_dynarray *regcfgs;
   struct pipe_transfer *transfer = NULL;
   unsigned num_tasks =
      util_dynarray_num_elements(&operation->tasks, struct split_task);

   regcfgs = calloc(num_tasks, sizeof(struct util_dynarray));

   for (int i = 0; i < num_tasks; i++) {
      regcfgs[i] = UTIL_DYNARRAY_INIT;
      rkt_fill_regcmd(subgraph, operation, &regcfgs[i], i);

      unsigned size =
         util_dynarray_num_elements(&regcfgs[i], uint64_t) * sizeof(uint64_t);
      regcfg_total_size += align(size, 64);
   }

   operation->regcmd = pipe_buffer_create(pcontext->screen, 0,
                                          PIPE_USAGE_DEFAULT, regcfg_total_size);
   uint8_t *regcmd =
      pipe_buffer_map(pcontext, operation->regcmd, PIPE_MAP_WRITE, &transfer);

   unsigned regcmd_offset = 0;
   for (int i = 0; i < num_tasks; i++) {
      unsigned size = util_dynarray_num_elements(&regcfgs[i], uint64_t);
      struct split_task *task =
         util_dynarray_element(&operation->tasks, struct split_task, i);

      if (i < num_tasks - 1) {
         /* Patch next address and amount of regs to fetch, positions are relative
          * to end */
         unsigned reg_count = util_dynarray_num_elements(&regcfgs[i], uint64_t);
         uint64_t *next_address_reg =
            util_dynarray_element(&regcfgs[i], uint64_t, reg_count - 4);
         uint64_t *reg_count_reg =
            util_dynarray_element(&regcfgs[i], uint64_t, reg_count - 3);

         uint64_t addr = rkt_resource(operation->regcmd)->phys_addr +
                         regcmd_offset + align(size * sizeof(uint64_t), 64);
         *next_address_reg |= addr << 16;

         unsigned regs_to_fetch =
            util_dynarray_num_elements(&regcfgs[i + 1], uint64_t);
         if (rkt_is_rk356x(subgraph)) {
            /*
             * RK356x fetches one 64-bit entry per unit
             * (pc_data_amount_scale 1 in the vendor driver): the vendor
             * rk3566 stream asks for 0x48 to chain to a 73-entry task.
             */
            regs_to_fetch -= 1;
         } else {
            regs_to_fetch -= 4;
            regs_to_fetch = align(regs_to_fetch / 2, 2);
         }
         *reg_count_reg |= regs_to_fetch << 16;
      }

      memcpy(regcmd + regcmd_offset, util_dynarray_begin(&regcfgs[i]),
             size * sizeof(uint64_t));
      util_dynarray_fini(&regcfgs[i]);

      task->regcfg_amount = size;
      task->regcfg_addr =
         rkt_resource(operation->regcmd)->phys_addr + regcmd_offset;

      if (getenv("ROCKET_DUMP_REGCMD"))
         rkt_print_regcmd(stderr, i, (const uint64_t *)(regcmd + regcmd_offset),
                          size);

      if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS))
         rkt_dump_buffer(regcmd, "regcmd", 0, i, regcmd_offset,
                         (size + 4) * sizeof(uint64_t));

      regcmd_offset += align(size * sizeof(uint64_t), 64);
   }

   pipe_buffer_unmap(pcontext, transfer);

   for (int i = 0; i < num_tasks; i++) {
      util_dynarray_fini(&regcfgs[i]);
   }

   free(regcfgs);
}

static void
lower_convolution(struct rkt_ml_subgraph *subgraph,
                  const struct pipe_ml_operation *poperation,
                  struct rkt_operation *operation)
{
   operation->tasks = UTIL_DYNARRAY_INIT;

   operation->depthwise = rkt_is_depthwise(poperation);
   operation->padding_top = poperation->conv.padding_top;
   operation->padding_bottom = poperation->conv.padding_bottom;
   operation->padding_left = poperation->conv.padding_left;
   operation->padding_right = poperation->conv.padding_right;
   operation->stride = poperation->conv.stride_x;

   operation->input_index = poperation->input_tensors[0]->index;
   operation->input_width = poperation->input_tensors[0]->dims[1];
   operation->input_height = poperation->input_tensors[0]->dims[2];
   operation->input_channels = poperation->input_tensors[0]->dims[3];
   operation->input_zero_point = poperation->input_tensors[0]->zero_point;
   operation->input_scale = poperation->input_tensors[0]->scale;

   operation->output_index = poperation->output_tensors[0]->index;
   operation->output_width = poperation->output_tensors[0]->dims[1];
   operation->output_height = poperation->output_tensors[0]->dims[2];
   operation->output_channels = poperation->output_tensors[0]->dims[3];
   operation->output_zero_point = poperation->output_tensors[0]->zero_point;
   operation->output_scale = poperation->output_tensors[0]->scale;

   operation->weights_width = poperation->conv.weight_tensor->dims[1];
   operation->weights_height = poperation->conv.weight_tensor->dims[2];
   operation->weights_zero_point = poperation->conv.weight_tensor->zero_point;
   operation->weights_scale = poperation->conv.weight_tensor->scale;

   const struct pipe_tensor *w = poperation->conv.weight_tensor;
   operation->per_channel = w->scales != NULL;
   if (operation->per_channel) {
      /* The pad and offset registers are programmed from unsigned zero
       * points. The activations and weights themselves are already signed.
       */
      operation->input_zero_point += 128;
      operation->output_zero_point += 128;
      operation->weights_zero_point = 128;
      for (unsigned i = 0; i < w->num_scales; ++i)
         operation->weights_scale = MAX2(operation->weights_scale, w->scales[i]);
   }

   operation->weights = rkt_fill_weights(subgraph, poperation);
   operation->biases =
      rkt_fill_biases(subgraph, poperation, operation);
}

static struct rkt_operation *
find_first_consumer(struct rkt_ml_subgraph *subgraph, unsigned tensor_index)
{
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      if (operation->input_index == tensor_index)
         return operation;
   }

   return NULL;
}

static struct rkt_operation *
find_producer(struct rkt_ml_subgraph *subgraph,
              unsigned tensor_index)
{
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      if (operation->output_index == tensor_index)
         return operation;
   }

   return NULL;
}

static unsigned
count_tensors(const struct pipe_ml_operation *poperations,
              unsigned count)
{
   unsigned tensor_count = 0;

   for (unsigned i = 0; i < count; i++) {
      const struct pipe_ml_operation *poperation = &poperations[i];
      tensor_count = MAX2(tensor_count, poperation->input_tensors[0]->index);
      tensor_count = MAX2(tensor_count, poperation->output_tensors[0]->index);
      switch (poperation->type) {
      case PIPE_ML_OPERATION_TYPE_CONVOLUTION:
         tensor_count = MAX2(tensor_count, poperation->conv.weight_tensor->index);
         tensor_count = MAX2(tensor_count, poperation->conv.bias_tensor->index);
         break;
      case PIPE_ML_OPERATION_TYPE_ADD:
         tensor_count = MAX2(tensor_count, poperation->input_tensors[1]->index);
         break;
      case PIPE_ML_OPERATION_TYPE_POOLING:
         break;
      default:
         DBG("poperation->type %d\n", poperation->type);
         UNREACHABLE("Unsupported ML operation type");
      }
   }

   return tensor_count + 1;
}

static bool
tensor_quantization_supported(struct pipe_tensor *tensor)
{
   return tensor->scales == NULL && tensor->zero_points == NULL;
}

static bool
signed_activation(const struct pipe_tensor *t)
{
   return t->rank == 4 && t->dims[0] == 1 && t->is_signed &&
          t->type_size == 1 && !t->scales && !t->zero_points &&
          t->scale > 0 && isfinite(t->scale) &&
          t->zero_point >= INT8_MIN && t->zero_point <= INT8_MAX;
}

static bool
per_channel_supported(const struct pipe_ml_operation *op)
{
   const struct pipe_tensor *x = op->input_tensors[0];
   const struct pipe_tensor *y = op->output_tensors[0];
   const struct pipe_tensor *w = op->conv.weight_tensor;
   const struct pipe_tensor *b = op->conv.bias_tensor;
   if (x->is_constant || !signed_activation(x) || !signed_activation(y) ||
       op->conv.depthwise || op->conv.relu ||
       op->conv.stride_x != 1 || op->conv.stride_y != 1 ||
       op->conv.dilation_width_factor != 1 || op->conv.dilation_height_factor != 1)
      return false;

   /* Start with ungrouped OHWI filters and complete kernel groups. Keep
    * the input and weights within the unsplit RK356x path.
    */
   unsigned ic = x->dims[3], oc = y->dims[3], k = w->dims[1];
   if (w->rank != 4 || w->dims[0] != oc || w->dims[2] != k || w->dims[3] != ic ||
       (k != 1 && k != 3) || !ic || (ic != 16 && ic % 32) ||
       !oc || oc % ATOMIC_K_SIZE || ic > 128 || oc > 128 ||
       x->dims[1] < k || x->dims[1] > 64 || x->dims[1] % 2 ||
       x->dims[1] != x->dims[2] ||
       x->dims[1] != y->dims[1] || x->dims[2] != y->dims[2] ||
       op->conv.padding_top != k / 2 || op->conv.padding_bottom != k / 2 ||
       op->conv.padding_left != k / 2 || op->conv.padding_right != k / 2)
      return false;

   unsigned taps = k * k * ic;
   /* As in rkt_split_tasks, round each row and reserve an extra weight bank. */
   unsigned row = DIV_ROUND_UP(x->dims[1] * ic, CBUF_ENTRY_SIZE);
   unsigned banks = DIV_ROUND_UP(row * x->dims[2], CBUF_ENTRIES_PER_BANK);
   if (banks + DIV_ROUND_UP(taps * oc, CBUF_BANK_SIZE) + 1 > CBUF_BANKS_RK356X)
      return false;

   if (!b || b->rank != 1 || b->dims[3] != oc ||
       !w->is_constant || !w->data || !w->is_signed || w->type_size != 1 ||
       !b->is_constant || !b->data || !b->is_signed || b->type_size != 4 ||
       !w->zero_points || !b->scales || !b->zero_points ||
       w->num_scales != oc || b->num_scales != oc ||
       w->quantized_dimension != 0 || b->quantized_dimension != 0)
      return false;

   float lo = w->scales[0], hi = lo;
   const int32_t *bias = (const int32_t *)b->data;
   for (unsigned i = 0; i < oc; ++i) {
      double expected = (double)x->scale * w->scales[i];
      if (w->zero_points[i] || b->zero_points[i] ||
          !(w->scales[i] > 0) || !isfinite(w->scales[i]) ||
          !(fabs(b->scales[i] - expected) <= expected * 1e-5) ||
          llabs(bias[i]) + taps * 255 * 128 > INT32_MAX)
         return false;
      lo = MIN2(lo, w->scales[i]);
      hi = MAX2(hi, w->scales[i]);
   }

   /* A positive Q14 multiplier per channel and a shared 15-bit
    * significand with at most 31 bits of output right shift.
    */
   double ratio = (double)x->scale * hi / y->scale;
   return (double)lo * (1 << RKT_BS_SHIFT) >= 0.5 * hi &&
          ratio >= 0x1p-16 && ratio < 1.0;
}

bool
rkt_ml_operation_supported(struct pipe_ml_device *pdevice,
                           const struct pipe_ml_operation *operation)
{
   bool supported = false;

   /* A shared activation must have one representation across a partition.
    * Only per-channel Conv2D below accepts signed RK356x activations. The
    * other paths (including ADD fusion) use unsigned zero points.
    */
   if (rkt_ml_device_screen(pdevice)->soc == RKT_SOC_RK356X &&
       operation->input_count && operation->input_tensors[0]->is_signed &&
       (operation->type != PIPE_ML_OPERATION_TYPE_CONVOLUTION ||
        !operation->conv.weight_tensor->scales))
      return false;

   switch (operation->type) {
   case PIPE_ML_OPERATION_TYPE_CONVOLUTION: {
      struct pipe_tensor *input_tensor = operation->input_tensors[0];
      struct pipe_tensor *weight_tensor = operation->conv.weight_tensor;
      struct pipe_tensor *bias_tensor = operation->conv.bias_tensor;
      struct pipe_tensor *output_tensor = operation->output_tensors[0];

      if (weight_tensor->scales)
         return rkt_ml_device_screen(pdevice)->soc == RKT_SOC_RK356X &&
                per_channel_supported(operation);

      if (bias_tensor &&
          tensor_quantization_supported(input_tensor) &&
          tensor_quantization_supported(weight_tensor) &&
          tensor_quantization_supported(bias_tensor) &&
          tensor_quantization_supported(output_tensor) &&
          operation->conv.dilation_width_factor == 1 &&
          operation->conv.dilation_height_factor == 1)
         supported = true;

      break;
   }
   case PIPE_ML_OPERATION_TYPE_ADD:
      supported = operation->input_tensors[0]->data == NULL &&
                  operation->input_tensors[1]->data == NULL;
      break;
   case PIPE_ML_OPERATION_TYPE_POOLING: {
      struct pipe_tensor *input_tensor = operation->input_tensors[0];
      struct pipe_tensor *output_tensor = operation->output_tensors[0];
      unsigned filter_width = operation->pooling.filter_width;
      unsigned filter_height = operation->pooling.filter_height;

      /* Padding is excluded from the average, which a convolution can't do */
      supported = operation->pooling.type == PIPE_ML_POOLING_TYPE_AVG &&
                  input_tensor->dims[3] == output_tensor->dims[3] &&
                  tensor_quantization_supported(input_tensor) &&
                  tensor_quantization_supported(output_tensor) &&
                  filter_width == filter_height &&
                  filter_width <= 31 &&
                  filter_width % 2 == 1 &&
                  operation->pooling.stride_x == operation->pooling.stride_y &&
                  operation->pooling.padding_top == 0 &&
                  operation->pooling.padding_bottom == 0 &&
                  operation->pooling.padding_left == 0 &&
                  operation->pooling.padding_right == 0;
      break;
   }
   default:
      supported = false;
   }

   return supported;
}

struct pipe_ml_subgraph *
rkt_ml_subgraph_create(struct pipe_ml_device *pdevice,
                       const struct pipe_ml_operation *poperations,
                       unsigned count)
{
   struct rkt_screen *screen = rkt_ml_device_screen(pdevice);
   struct rkt_ml_device *dev = rkt_ml_device(pdevice);
   struct rkt_ml_subgraph *subgraph;
   unsigned tensor_count;

   if (!dev->context)
      dev->context = screen->pscreen.context_create(&screen->pscreen, NULL, 0);

   subgraph = calloc(1, sizeof(*subgraph));
   subgraph->base.device = pdevice;
   subgraph->context = dev->context;

   tensor_count = count_tensors(poperations, count);
   subgraph->tensors = UTIL_DYNARRAY_INIT;
   subgraph->operations = UTIL_DYNARRAY_INIT;
   if (!util_dynarray_resize(&subgraph->tensors, struct pipe_resource *,
                             tensor_count))
      return NULL;
   memset(util_dynarray_begin(&subgraph->tensors), 0, subgraph->tensors.size);

   /* Lower */
   for (int i = 0; i < count; i++) {
      struct rkt_operation operation = {0};
      operation.add_tensor = -1;

      switch (poperations[i].type) {
      case PIPE_ML_OPERATION_TYPE_CONVOLUTION:
         /* Teflon may recreate a partition after a shape change. */
         if (poperations[i].conv.weight_tensor->scales &&
             !rkt_ml_operation_supported(pdevice, &poperations[i])) {
            rkt_ml_subgraph_destroy(pdevice, &subgraph->base);
            return NULL;
         }
         lower_convolution(subgraph, &poperations[i], &operation);
         util_dynarray_append(&subgraph->operations, operation);
         if (!operation.weights || !operation.biases) {
            rkt_ml_subgraph_destroy(pdevice, &subgraph->base);
            return NULL;
         }
         break;
      case PIPE_ML_OPERATION_TYPE_POOLING: {
         /* Average pooling is implemented as a depthwise convolution whose
          * every tap holds the constant weight 1/(fw*fh) -- this is how the
          * vendor blob does it too, and it reuses the tested convolution path
          * (and completes on the DPU, so no PPU or kernel changes). The tap is
          * stored as 16 in the hardware's signed weight domain (uint8 144 with
          * zero_point 128) and the 1/(fw*fh*16) factor is folded into the
          * weight scale; the DPU requantization then yields the average. */
         const struct pipe_ml_operation *poperation = &poperations[i];
         unsigned fw = poperation->pooling.filter_width;
         unsigned fh = poperation->pooling.filter_height;
         unsigned channels = poperation->input_tensors[0]->dims[3];
         const uint8_t weight_step = 16;

         uint8_t *weights = malloc(fw * fh * channels);
         memset(weights, 0x80 + weight_step, fw * fh * channels);
         int32_t *biases = calloc(channels, sizeof(int32_t));

         struct pipe_tensor weight_tensor = {0};
         weight_tensor.data = weights;
         weight_tensor.dims[0] = 1;
         weight_tensor.dims[1] = fh;
         weight_tensor.dims[2] = fw;
         weight_tensor.dims[3] = channels;
         weight_tensor.zero_point = 0x80;
         weight_tensor.scale = 1.0f / ((float)(fw * fh) * (float)weight_step);

         struct pipe_tensor bias_tensor = {0};
         bias_tensor.data = (uint8_t *)biases;
         bias_tensor.dims[0] = channels;
         bias_tensor.scale =
            poperation->input_tensors[0]->scale * weight_tensor.scale;

         struct pipe_ml_operation conv = *poperation;
         conv.type = PIPE_ML_OPERATION_TYPE_CONVOLUTION;
         conv.conv.weight_tensor = &weight_tensor;
         conv.conv.bias_tensor = &bias_tensor;
         conv.conv.stride_x = poperation->pooling.stride_x;
         conv.conv.stride_y = poperation->pooling.stride_y;
         conv.conv.padding_top = poperation->pooling.padding_top;
         conv.conv.padding_bottom = poperation->pooling.padding_bottom;
         conv.conv.padding_left = poperation->pooling.padding_left;
         conv.conv.padding_right = poperation->pooling.padding_right;
         conv.conv.depthwise = true;
         conv.conv.pointwise = fw == 1 && fh == 1;
         conv.conv.relu = false;
         conv.conv.dilation_width_factor = 1;
         conv.conv.dilation_height_factor = 1;

         lower_convolution(subgraph, &conv, &operation);
         util_dynarray_append(&subgraph->operations, operation);

         free(weights);
         free(biases);
         if (!operation.weights || !operation.biases) {
            rkt_ml_subgraph_destroy(pdevice, &subgraph->base);
            return NULL;
         }
         break;
      }
      case PIPE_ML_OPERATION_TYPE_ADD: {
         /* Fuse tensor addition into convolution*/
         struct rkt_operation *input_op_1 =
            find_producer(subgraph, poperations[i].input_tensors[1]->index);
         struct rkt_operation *input_op_2 =
            find_producer(subgraph, poperations[i].input_tensors[0]->index);

         assert(input_op_2);

         if (input_op_1 == NULL) {
            /* Graph input */
            input_op_2->add_tensor = poperations[i].input_tensors[1]->index;
         } else {
            input_op_1->addition_input = true;
            input_op_2->add_tensor = input_op_1->output_index;
         }

         input_op_2->output_index = poperations[i].output_tensors[0]->index;
         input_op_2->addition_offset =
            0x80 - poperations[i].input_tensors[1]->zero_point;
         input_op_2->addition_scale = poperations[i].input_tensors[1]->scale;
         input_op_2->output_scale = poperations[i].output_tensors[0]->scale;
         input_op_2->output_zero_point =
            poperations[i].output_tensors[0]->zero_point;

         break;
      }
      default:
         DBG("poperation->type %d\n", poperations[i].type);
         UNREACHABLE("Unsupported ML operation type");
      }
   }

   /* Create input and output tensors */
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      create_tensor(subgraph, operation->input_index,
                    calc_raw_input_size(subgraph, operation));

      if (rkt_get_tensor(subgraph, operation->output_index) == NULL) {
         create_tensor(subgraph, operation->output_index,
                       calc_raw_output_size(subgraph, operation));
      }
   }

   /* Compile */
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      rkt_split_tasks(subgraph, operation);
      compile_operation(subgraph, operation);
   }

   return &subgraph->base;
}

static void
add_handle(struct util_dynarray *list, uint32_t handle)
{
   util_dynarray_foreach (list, uint32_t, h)
      if (*h == handle)
         return;
   util_dynarray_append(list, handle);
}

/*
 * Submit the whole graph as one job. The tasks of an operation run as one
 * chain on the NPU (linked by compile_operation()); every operation after
 * the first starts with DRM_ROCKET_TASK_CHAIN_BREAK, because chained back
 * to back the next operation's units start before the previous DPU has
 * written all of its output. The kernel starts each chain from its
 * interrupt handler, with no scheduler round trip between operations.
 * Returns false if the kernel does not take the flag, after which the
 * task-by-task path is used for good.
 */
static bool
submit_chained(struct rkt_ml_subgraph *subgraph, struct rkt_screen *screen)
{
   struct util_dynarray tasks = UTIL_DYNARRAY_INIT;
   struct util_dynarray in = UTIL_DYNARRAY_INIT;
   struct util_dynarray out = UTIL_DYNARRAY_INIT;

   /*
    * Every tensor an operation writes is an output of the job; only the
    * tensors no operation of the graph writes are inputs. A buffer must
    * not be on both lists: the kernel locks each reservation once.
    */
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, op)
      add_handle(&out, rkt_get_tensor(subgraph, op->output_index)->handle);

   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, op) {
      int reads[2] = { op->input_index, op->add_tensor };
      for (unsigned r = 0; r < 2; r++) {
         if (reads[r] == -1 || find_producer(subgraph, reads[r]))
            continue;
         add_handle(&in, rkt_get_tensor(subgraph, reads[r])->handle);
      }

      bool first = true;
      util_dynarray_foreach (&op->tasks, struct split_task, task) {
         struct drm_rocket_task t = {
            .regcmd = task->regcfg_addr,
            .regcmd_count = task->regcfg_amount,
            .flags = first && util_dynarray_num_elements(&tasks,
                                                         struct drm_rocket_task)
                        ? DRM_ROCKET_TASK_CHAIN_BREAK : 0,
         };
         util_dynarray_append(&tasks, t);
         first = false;
      }
   }

   struct drm_rocket_job job = {
      .tasks = (uint64_t)(uintptr_t)util_dynarray_begin(&tasks),
      .in_bo_handles = (uint64_t)(uintptr_t)util_dynarray_begin(&in),
      .out_bo_handles = (uint64_t)(uintptr_t)util_dynarray_begin(&out),
      .task_count = util_dynarray_num_elements(&tasks, struct drm_rocket_task),
      .task_struct_size = sizeof(struct drm_rocket_task),
      .in_bo_handle_count = util_dynarray_num_elements(&in, uint32_t),
      .out_bo_handle_count = util_dynarray_num_elements(&out, uint32_t),
   };
   struct drm_rocket_submit submit = {
      .jobs = (uint64_t)(uintptr_t)&job,
      .job_count = 1,
      .job_struct_size = sizeof(job),
      .flags = DRM_ROCKET_SUBMIT_CHAIN_TASKS,
   };

   int ret = drmIoctl(screen->fd, DRM_IOCTL_ROCKET_SUBMIT, &submit);

   util_dynarray_fini(&tasks);
   util_dynarray_fini(&in);
   util_dynarray_fini(&out);

   if (ret) {
      DBG("chained submit refused (%d), submitting task by task\n", errno);
      screen->chain_tasks = false;
      return false;
   }

   return true;
}

void
rkt_ml_subgraph_invoke(struct pipe_context *pcontext,
                       struct pipe_ml_subgraph *psubgraph,
                       unsigned inputs_count, unsigned input_idxs[],
                       void *inputs[], bool is_signed[])
{
   struct rkt_screen *screen = rkt_screen(pcontext->screen);
   struct rkt_ml_subgraph *subgraph = (struct rkt_ml_subgraph *)(psubgraph);
   int ret;

   DBG("Processing input\n");

   for (int i = 0; i < inputs_count; i++) {
      struct rkt_operation *operation =
         find_first_consumer(subgraph, input_idxs[i]);
      struct pipe_resource *input =
         &rkt_get_tensor(subgraph, input_idxs[i])->base;
      unsigned input_channels = operation->input_channels;
      unsigned output_channels = operation->output_channels;

      struct rkt_resource *input_tensor =
         rkt_get_tensor(subgraph, operation->input_index);
      if (output_channels == 1 && input_channels == 1 &&
          !operation->addition_input && (operation->add_tensor == -1)) {
         pipe_buffer_copy(pcontext, &input_tensor->base, input, 0, 0,
                          pipe_buffer_size(input));
      } else {
         unsigned input_width = operation->input_width;
         unsigned input_height = operation->input_height;
         unsigned zero_point = operation->input_zero_point;
         struct pipe_transfer *transfer_out;
         uint8_t(*input_in)[input_height][input_channels] = inputs[i];
         uint8_t *map = pipe_buffer_map(pcontext, &input_tensor->base,
                                        PIPE_MAP_WRITE, &transfer_out);

         DBG("Converting data\n");

         /*
          * From the NVDLA docs: "For int8, one element of data refers to an 8-bit
          * signed integer." But only when transposing do we seem to need to
          * convert to signed. The DMA unit seems to be able to convert from
          * unsigned to signed though.
          */
         if (input_channels == 1) {
            unsigned n = 0;
            for (int x = 0; x < input_width; x++) {
               for (int y = 0; y < MAX2(input_height, FEATURE_ATOMIC_SIZE); y++) {
                  if (y < input_height)
                     map[n++] = input_in[x][y][0];
                  else
                     map[n++] = zero_point;
               }
            }
         } else {
            /*
             * NHWC uint8 to the NPU's int8 surfaces of c2 channels. The
             * pixels go in the order the old per-element loop wrote them,
             * which is the flat NHWC pixel index. Channels are padded to 16
             * (two 8-channel surfaces on RK356x), surfaces to their stride.
             */
            const uint8_t *src = inputs[i];
            unsigned c2 = rkt_feature_c2(subgraph);
            unsigned npx = input_width * input_height;
            unsigned spx = rkt_surface_px(subgraph, input_width, input_height);
            unsigned surfaces = DIV_ROUND_UP(
               rkt_align_input_channels(subgraph, input_channels), c2);
            uint8_t pad = zero_point - 0x80;

            for (unsigned u = 0; u < surfaces; u++) {
               uint8_t *dst = map + u * spx * c2;
               unsigned c0 = u * c2;
               unsigned nc = c0 >= input_channels ? 0
                                                  : MIN2(c2, input_channels - c0);

               if (nc == 0) {
                  memset(dst, pad, spx * c2);
                  continue;
               }

               const uint8_t *s = src + c0;
               if (nc == c2) {
                  for (unsigned p = 0; p < npx; p++, dst += c2, s += input_channels)
                     for (unsigned c = 0; c < c2; c++)
                        dst[c] = operation->per_channel ? s[c] : s[c] ^ 0x80;
               } else if (c2 == 8) {
                  /* An RGB image on RK356x: one 8-byte store per pixel. */
                  uint64_t padw = 0x0101010101010101ull * pad;
                  if (nc == 3 && input_channels == 3) {
                     /* RGB: the common case, kept free of inner loops. */
                     uint64_t base = padw & ~0xffffffull;
                     uint64_t *d64 = (uint64_t *)dst;
                     for (unsigned p = 0; p < npx; p++, s += 3)
                        d64[p] = base | (uint64_t)(s[0] ^ 0x80) |
                                 (uint64_t)(s[1] ^ 0x80) << 8 |
                                 (uint64_t)(s[2] ^ 0x80) << 16;
                     dst += npx * c2;
                  } else
                  for (unsigned p = 0; p < npx; p++, dst += c2, s += input_channels) {
                     uint64_t v = padw;
                     for (unsigned c = 0; c < nc; c++) {
                        v &= ~(0xffull << (8 * c));
                        v |= (uint64_t)(s[c] ^ 0x80) << (8 * c);
                     }
                     memcpy(dst, &v, 8);
                  }
               } else {
                  for (unsigned p = 0; p < npx; p++, dst += c2, s += input_channels) {
                     for (unsigned c = 0; c < nc; c++)
                        dst[c] = s[c] ^ 0x80;
                     memset(dst + nc, pad, c2 - nc);
                  }
               }
               memset(dst, pad, (spx - npx) * c2);
            }
         }

         if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS))
            rkt_dump_buffer(map, "input", 0, 0, 0,
                            rkt_get_tensor(subgraph, input_idxs[i])->bo_size);

         DBG("Converted data\n");

         pipe_buffer_unmap(pcontext, transfer_out);
      }
   }
   DBG("Processed input\n");

   DBG("Submitting graph\n");

   if (screen->chain_tasks && submit_chained(subgraph, screen)) {
      DBG("Submitted graph as one chain\n");
      return;
   }

   struct util_dynarray jobs = UTIL_DYNARRAY_INIT;

   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      unsigned num_inputs = operation->add_tensor != -1 ? 2 : 1;
      uint32_t input_handle =
         rkt_get_tensor(subgraph, operation->input_index)->handle;
      uint32_t add_handle =
         operation->add_tensor != -1
            ? rkt_get_tensor(subgraph, operation->add_tensor)->handle : 0;
      uint32_t output_handle =
         rkt_get_tensor(subgraph, operation->output_index)->handle;

      if (operation->reuse_weights_cbuf) {
         /* Submit all tasks to the same core, so weights can be reused */
         uint32_t *in_bo_handles = calloc(num_inputs, sizeof(uint32_t));
         uint32_t *out_bo_handles = malloc(sizeof(uint32_t));
         in_bo_handles[0] = input_handle;
         if (operation->add_tensor != -1)
            in_bo_handles[1] = add_handle;
         out_bo_handles[0] = output_handle;

         unsigned num_tasks =
            util_dynarray_num_elements(&operation->tasks, struct split_task);
         struct drm_rocket_task *tasks = calloc(num_tasks, sizeof(*tasks));
         unsigned task_count = 0;
         util_dynarray_foreach (&operation->tasks, struct split_task, task) {
            tasks[task_count].regcmd = task->regcfg_addr;
            tasks[task_count].regcmd_count = task->regcfg_amount;
            task_count++;
         }
         struct drm_rocket_job job = {0};
         job.task_struct_size = sizeof(struct drm_rocket_task);
         job.in_bo_handles = (uint64_t)(uintptr_t)in_bo_handles;
         job.in_bo_handle_count = num_inputs;
         job.out_bo_handles = (uint64_t)(uintptr_t)out_bo_handles;
         job.out_bo_handle_count = 1;
         job.tasks = (uint64_t)tasks;
         job.task_count = task_count;
         util_dynarray_append(&jobs, job);
      } else {
         /* Spread tasks among cores, for parallelism */
         util_dynarray_foreach (&operation->tasks, struct split_task, task) {
            uint32_t *in_bo_handles = calloc(num_inputs, sizeof(uint32_t));
            uint32_t *out_bo_handles = malloc(sizeof(uint32_t));
            in_bo_handles[0] = input_handle;
            if (operation->add_tensor != -1)
               in_bo_handles[1] = add_handle;
            out_bo_handles[0] = output_handle;

            struct drm_rocket_task *ktask = calloc(1, sizeof(*ktask));
            ktask->regcmd = task->regcfg_addr;
            ktask->regcmd_count = task->regcfg_amount;

            struct drm_rocket_job job = {0};
            job.task_struct_size = sizeof(struct drm_rocket_task);
            job.in_bo_handles = (uint64_t)(uintptr_t)in_bo_handles;
            job.in_bo_handle_count = num_inputs;
            job.out_bo_handles = (uint64_t)(uintptr_t)out_bo_handles;
            job.out_bo_handle_count = 1;
            job.tasks = (uint64_t)ktask;
            job.task_count = 1;
            util_dynarray_append(&jobs, job);
         }
      }
   }

   struct drm_rocket_submit submit = {0};
   submit.job_struct_size = sizeof(struct drm_rocket_job);
   submit.jobs = (uint64_t)util_dynarray_begin(&jobs);
   submit.job_count = util_dynarray_num_elements(&jobs, struct drm_rocket_job);

   ret = drmIoctl(screen->fd, DRM_IOCTL_ROCKET_SUBMIT, &submit);
   assert(ret == 0);

   util_dynarray_foreach (&jobs, struct drm_rocket_job, job) {
      free((void *)job->in_bo_handles);
      free((void *)job->out_bo_handles);
      free((void *)job->tasks);
   }
   util_dynarray_fini(&jobs);

   DBG("Submitted graph\n");
}

void
rkt_ml_subgraph_read_outputs(struct pipe_context *pcontext,
                             struct pipe_ml_subgraph *psubgraph,
                             unsigned outputs_count,
                             unsigned output_idxs[], void *outputs[],
                             bool is_signed[])
{
   struct rkt_ml_subgraph *subgraph = (struct rkt_ml_subgraph *)(psubgraph);

   DBG("Processing output\n");

   for (int i = 0; i < outputs_count; i++) {

      struct rkt_operation *operation = find_producer(subgraph, output_idxs[i]);
      struct rkt_resource *output_tensor =
         rkt_get_tensor(subgraph, output_idxs[i]);
      struct pipe_transfer *transfer = NULL;
      uint8_t *raw_output;
      uint8_t(*output_out)[operation->output_width][operation->output_channels];

      DBG("Before pipe_buffer_map\n");
      raw_output = pipe_buffer_map(pcontext, &output_tensor->base, PIPE_MAP_READ,
                                   &transfer);
      DBG("After pipe_buffer_map\n");

      DBG("Converting data\n");

      output_out = (void *)outputs[i];

      if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS))
         rkt_dump_buffer(raw_output, "output", 0, 0, 0, output_tensor->bo_size);

      unsigned surface_px = rkt_surface_px(subgraph, operation->output_width,
                                           operation->output_height);
      unsigned c2 = rkt_feature_c2(subgraph);
      for (int oc = 0; oc < operation->output_channels; oc++) {
         for (int x = 0; x < operation->output_width; x++) {
            for (int y = 0; y < operation->output_height; y++) {
               unsigned c = oc % c2;
               unsigned g = oc / c2;
               unsigned px = g * surface_px + y * operation->output_width + x;
               output_out[y][x][oc] = raw_output[px * c2 + c] +
                                      (operation->per_channel ? 0 : 0x80);
            }
         }
      }

      DBG("Converted data\n");

      pipe_buffer_unmap(pcontext, transfer);
   }

   DBG("Processed output\n");
}

static void
free_operation(struct rkt_operation *operation)
{
   util_dynarray_fini(&operation->tasks);
   pipe_resource_reference(&operation->regcmd, NULL);
   pipe_resource_reference(&operation->weights, NULL);
   pipe_resource_reference(&operation->biases, NULL);
}

void
rkt_ml_subgraph_destroy(struct pipe_ml_device *pdevice,
                        struct pipe_ml_subgraph *psubgraph)
{
   struct rkt_ml_subgraph *subgraph = (struct rkt_ml_subgraph *)(psubgraph);

   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, operation)
      free_operation(operation);
   util_dynarray_fini(&subgraph->operations);

   util_dynarray_foreach (&subgraph->tensors, struct pipe_resource *, tensor)
      if (tensor)
         pipe_resource_reference(tensor, NULL);
   util_dynarray_fini(&subgraph->tensors);

   free(subgraph);
}
