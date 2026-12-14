/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pipe/p_state.h"
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "util/u_inlines.h"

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
   struct pipe_context *context = subgraph->base.context;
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
calc_raw_output_size(struct rkt_operation *operation)
{
   unsigned output_channels_1 =
      DIV_ROUND_UP(operation->output_channels, FEATURE_ATOMIC_SIZE) * 2;
   unsigned output_channels_2 = FEATURE_ATOMIC_SIZE;

   return operation->output_width * operation->output_height *
          output_channels_1 * output_channels_2;
}

/*
 * RK3576: repack every operation's per-task regcmds into ONE subgraph buffer at a
 * uniform stride, so rkt_ml_subgraph_invoke can dispatch the whole graph as a
 * single PC job (task_number = total tasks, one OP_EN) the way the vendor does.
 *
 * The PC sequencer, given PC_DATA_ADDR = first task's regcmd and task_number = N,
 * runs N tasks back-to-back by striding a fixed (pc_data_amount+1)*scale u64 each
 * time; pc_data_amount is derived (in the kernel) from task[0]'s regcmd_count. So
 * every task must occupy the SAME stride. We size the stride from the largest task
 * and zero-pad the rest (the PC reads padding entries as NOPs: tgt=0/reg=0/val=0).
 *
 * Each per-task regcmd ends with an in-stream broadcast OP_EN (target 0x81, reg
 * 0x08 = 0x1d). The vendor's per-task regcmd has none because the vendor PC reads
 * a per-task enable_mask from its DMA task descriptor; rocket does NOT replicate
 * that descriptor path, so this in-stream broadcast OP_EN is what actually engages
 * the CNA/CORE/DPU units for each task. Keep it (dropping it leaves every task
 * configured-but-never-running: STAT=0, no bit16 engage, all-zero output).
 */
static void
rkt_pack_graph_regcmd(struct rkt_ml_subgraph *subgraph)
{
   struct pipe_context *pcontext = subgraph->base.context;
   unsigned total_tasks = 0;
   unsigned max_amount = 0;

   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, operation) {
      if (operation->soc != RKT_SOC_RK3576)
         return;
      util_dynarray_foreach (&operation->tasks, struct split_task, task) {
         total_tasks++;
         max_amount = MAX2(max_amount, task->regcfg_amount);
      }
   }

   if (total_tasks == 0)
      return;

   /*
    * ROCKET_DUP_TASK=N: replicate the WHOLE packed task region N times, so a
    * single PROVEN op (conv2d-cal, byte-exact per-op) becomes N REAL identical
    * tasks in ONE whole-graph job. Tests "does the PC run >1 REAL valid task"
    * in the proven uint8/zp=128 regime -- WITHOUT the force=2 phantom garbage-
    * task confound and WITHOUT a new (int8-activation) model. Default 1 = off.
    */
   unsigned dup = getenv("ROCKET_DUP_TASK")
                     ? (unsigned)strtoul(getenv("ROCKET_DUP_TASK"), NULL, 0) : 1;
   if (dup < 1)
      dup = 1;

   /* Uniform stride (u64) = (pc_data_amount + 1) * scale, matching the kernel's
    * PC_DATA_AMOUNT = (amount + EXTRA(4) + scale(2) - 1)/scale - 1 from the max. */
   unsigned stride_amount = ((max_amount + 4 + 2 - 1) / 2) * 2;
   unsigned stride_bytes = stride_amount * sizeof(uint64_t);

   subgraph->graph_regcmd =
      pipe_buffer_create(pcontext->screen, 0, PIPE_USAGE_DEFAULT,
                         stride_bytes * total_tasks * dup);
   subgraph->graph_task_count = total_tasks * dup;
   subgraph->graph_stride_amount = stride_amount;

   struct pipe_transfer *wtransfer = NULL;
   uint8_t *dst = pipe_buffer_map(pcontext, subgraph->graph_regcmd,
                                  PIPE_MAP_WRITE, &wtransfer);
   memset(dst, 0, stride_bytes * total_tasks * dup);

   uint64_t graph_addr = rkt_resource(subgraph->graph_regcmd)->phys_addr;
   unsigned g = 0;

   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, operation) {
      struct pipe_transfer *rtransfer = NULL;
      uint8_t *src = pipe_buffer_map(pcontext, operation->regcmd,
                                     PIPE_MAP_READ, &rtransfer);
      uint64_t op_addr = rkt_resource(operation->regcmd)->phys_addr;

      util_dynarray_foreach (&operation->tasks, struct split_task, task) {
         unsigned src_off = task->regcfg_addr - op_addr;
         /* copy the whole task regcmd incl. its trailing in-stream OP_EN */
         memcpy(dst + g * stride_bytes, src + src_off,
                task->regcfg_amount * sizeof(uint64_t));

         /*
          * Phase B (2026-07-05, runtime-CONFIRMED): emit the vendor's per-task
          * self-iteration TRAILER in place of the single broadcast OP_EN the fill
          * appended. A runtime dump of the vendor's task_number=8 submit buffer
          * (rknpu.trailer_dump) matched the .rknn exactly -- each task ends with
          *   [PC 0x10 = ABSOLUTE next task's packed addr]  (tgt 0x0101 reg 0x0010)
          *   [PC 0x14 = next task's fetch amount]          (tgt 0x0101 reg 0x0014)
          *   [SYNC 0x41]                                   (tgt 0x0041)
          *   [BROADCAST OP_EN 0x1d]                        (tgt 0x0081 reg 0x0008)
          * and the PC self-iterates: the next-pointer repoints the PC's own fetch,
          * then the broadcast re-fires it INTO the next task. ORDER IS LOAD-BEARING
          * -- the next-pointer must precede the broadcast, else the broadcast re-
          * fires with reg 0x10 still on the current task (the old "broadcast
          * restarts the PC" confound). The fill appends the broadcast right after
          * the config, so its slot marks the config end; overwrite it + the next 3
          * zero-pad slots with the trailer. Last task: next-ptr/amount = 0 to
          * terminate. ROCKET_STRIP_OPEN keeps the old "no in-stream OP_EN" escape
          * hatch. Kernel is unchanged: it still submits task_number=N as a stop-
          * count and the PC walks the trailer chain.
          */
         uint64_t *task_dst = (uint64_t *)(dst + g * stride_bytes);
         bool do_strip = getenv("ROCKET_STRIP_OPEN") != NULL;
         uint32_t next_addr =
            (g + 1 < total_tasks)
               ? (uint32_t)(graph_addr + (uint64_t)(g + 1) * stride_bytes)
               : 0;
         uint32_t next_amt =
            (g + 1 < total_tasks) ? ((max_amount + 4 + 2 - 1) / 2 - 1) : 0;
         for (unsigned e = 0; e < task->regcfg_amount; e++) {
            uint16_t etgt = (uint16_t)((task_dst[e] >> 48) & 0xffff);
            uint16_t ereg = (uint16_t)(task_dst[e] & 0xffff);
            /*
             * Config end = the FIRST in-stream OP_EN the fill appended. conv0's
             * firstconv fill emits the BROADCAST (tgt 0x81 reg 0x08); the dw/pw
             * NORMAL fill emits FOUR PER-UNIT OP_ENs (reg 0x1008/0x3008/0x4008/
             * 0x5008) by default. Match EITHER, so every task gets the trailer.
             * (Keying only on the broadcast gave a next-pointer to conv0 alone --
             * the sole firstconv task -- so the chain broke after one hop: board
             * trlchk showed task0 match=YES but task1+ NO-PC10.) The trailer
             * overwrites the OP_EN entries in place: for per-unit the 4 slots
             * become [0x10][0x14][SYNC][broadcast]; for the broadcast, 1 slot + 3
             * zero-pad.
             */
            bool is_open = (etgt == 0x81 && ereg == 0x08) ||
                           ereg == 0x1008 || ereg == 0x3008 ||
                           ereg == 0x4008 || ereg == 0x5008;
            if (!is_open)
               continue;
            if (do_strip) {
               for (unsigned k = 0; k < 4 && (e + k) < stride_amount; k++)
                  task_dst[e + k] = 0; /* NOP */
            } else if (e + 3 < stride_amount) {
               task_dst[e + 0] = ((uint64_t)0x0101 << 48) |
                                 ((uint64_t)next_addr << 16) | 0x0010;
               task_dst[e + 1] = ((uint64_t)0x0101 << 48) |
                                 ((uint64_t)next_amt << 16) | 0x0014;
               task_dst[e + 2] = ((uint64_t)0x0041 << 48);
               task_dst[e + 3] = ((uint64_t)0x0081 << 48) |
                                 ((uint64_t)0x1d << 16) | 0x0008;
            }
            break;
         }

         /*
          * ROCKET_CSC_REARM (measure-first, per-task CSC re-arm test). The cold-
          * start pp_state_init issues S_POINTER POINTER_PP_CLEAR (0x1e) ONCE; the
          * self-iterating whole-graph walk never re-arms the CSC/ping-pong per
          * task (S_POINTER stays 0x0e). HYPOTHESIS (flagged, unproven -- RK3576
          * compute regs undocumented, and the vendor does NOT itself emit PP_CLEAR
          * per task, so this is a guess not a copy): set POINTER_PP_CLEAR (bit4,
          * 0x0e -> 0x1e) in the CNA 0x1004 / CORE 0x3004 config entries of every
          * CHAINED task (g>0), leaving task 0's cold-start unchanged, so the CSC
          * weight-loader/consumer state re-arms per task. Oracle = the per-task
          * output distinct (core wt_rd=0 is NORMAL, not an oracle). Default off.
          */
         if (getenv("ROCKET_CSC_REARM") && g > 0) {
            for (unsigned e = 0; e < task->regcfg_amount; e++) {
               uint16_t etgt = (uint16_t)((task_dst[e] >> 48) & 0xffff);
               uint16_t ereg = (uint16_t)(task_dst[e] & 0xffff);

               if ((etgt == 0x201 && ereg == 0x1004) ||
                   (etgt == 0x801 && ereg == 0x3004)) {
                  uint32_t v = (uint32_t)((task_dst[e] >> 16) & 0xffffffff);

                  v |= 0x10; /* POINTER_PP_CLEAR: 0x0e -> 0x1e */
                  task_dst[e] = ((uint64_t)etgt << 48) |
                                ((uint64_t)v << 16) | ereg;
               }
            }
         }

         task->regcfg_addr = graph_addr + g * stride_bytes;
         /*
          * Report the (uniform) REAL amount, not the padded stride: the kernel
          * derives PC_DATA_AMOUNT = (regcmd_count + EXTRA(4) + scale(2) - 1)/scale
          * - 1 from task[0], and the PC then strides (PC_DATA_AMOUNT + 1)*scale
          * u64. With max_amount that stride equals stride_amount (our packing
          * pitch); passing stride_amount here would add EXTRA twice and make the
          * PC stride 4 u64 too far, misaligning every task after the first.
          */
         task->regcfg_amount = max_amount;
         g++;
      }

      pipe_buffer_unmap(pcontext, rtransfer);
   }

   /* ROCKET_DUP_TASK: replicate the packed total_tasks-block region dup-1 more
    * times so the job has total_tasks*dup REAL contiguous tasks at the uniform
    * stride (the PC strides through them; no phantom/garbage slot). */
   for (unsigned d = 1; d < dup; d++)
      memcpy(dst + (size_t)d * total_tasks * stride_bytes, dst,
             (size_t)total_tasks * stride_bytes);

   pipe_buffer_unmap(pcontext, wtransfer);
}

static void
compile_operation(struct rkt_ml_subgraph *subgraph,
                  struct rkt_operation *operation)
{
   struct pipe_context *pcontext = subgraph->base.context;
   unsigned regcfg_total_size = 0;
   struct util_dynarray *regcfgs;
   struct pipe_transfer *transfer = NULL;
   unsigned num_tasks =
      util_dynarray_num_elements(&operation->tasks, struct split_task);

   regcfgs = calloc(num_tasks, sizeof(struct util_dynarray));

   for (int i = 0; i < num_tasks; i++) {
      util_dynarray_init(&regcfgs[i], NULL);
      rkt_fill_regcmd(subgraph, operation, &regcfgs[i], i);

      unsigned size =
         util_dynarray_num_elements(&regcfgs[i], uint64_t) * sizeof(uint64_t);
      regcfg_total_size += ALIGN(size, 64);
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

      if (i < num_tasks - 1 && operation->soc != RKT_SOC_RK3576) {
         /*
          * RK3588 chains tasks inside one PC run by patching the next task's
          * regcmd address into the trailing PC_BASE_ADDRESS/PC_REGISTER_AMOUNTS
          * slots. RK3576 instead dispatches each task as its own PC submit (the
          * kernel iterates the drm_rocket_task array), and the per-window regcmd
          * ends in real unit registers -- so this patch would corrupt them.
          *
          * Patch next address and amount of regs to fetch, positions are relative
          * to end */
         unsigned reg_count = util_dynarray_num_elements(&regcfgs[i], uint64_t);
         uint64_t *next_address_reg =
            util_dynarray_element(&regcfgs[i], uint64_t, reg_count - 4);
         uint64_t *reg_count_reg =
            util_dynarray_element(&regcfgs[i], uint64_t, reg_count - 3);

         uint64_t addr = rkt_resource(operation->regcmd)->phys_addr +
                         regcmd_offset + ALIGN(size * sizeof(uint64_t), 64);
         *next_address_reg |= addr << 16;

         unsigned regs_to_fetch =
            util_dynarray_num_elements(&regcfgs[i + 1], uint64_t);
         regs_to_fetch -= 4;
         regs_to_fetch = ALIGN(regs_to_fetch / 2, 2);
         *reg_count_reg |= regs_to_fetch << 16;
      }

      memcpy(regcmd + regcmd_offset, util_dynarray_begin(&regcfgs[i]),
             size * sizeof(uint64_t));
      util_dynarray_fini(&regcfgs[i]);

      task->regcfg_amount = size;
      task->regcfg_addr =
         rkt_resource(operation->regcmd)->phys_addr + regcmd_offset;

      if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS))
         rkt_dump_buffer(regcmd, "regcmd", 0, i, regcmd_offset,
                         (size + 4) * sizeof(uint64_t));

      /*
       * ROCKET_DUMP_REGCMD=1 prints the assembled register stream to stderr,
       * one entry per line, so two runs that differ in one model parameter can
       * be diffed from the console log alone. dump_bos writes files, which do
       * not come back from the board.
       *
       * The same ordered-write diff against the vendor is what found the
       * PC_TASK_CON field layout; this is the same instrument pointed at two
       * of our own runs instead.
       */
      if (getenv("ROCKET_DUMP_REGCMD")) {
         const uint64_t *rc = (const uint64_t *)(regcmd + regcmd_offset);
         for (unsigned e = 0; e < size; e++) {
            uint64_t w = rc[e];
            fprintf(stderr, "RC t%u %02u t=%04x r=%04x v=%08x\n", i, e,
                    (unsigned)(w >> 48), (unsigned)(w & 0xffff),
                    (unsigned)((w >> 16) & 0xffffffff));
         }
      }

      regcmd_offset += ALIGN(size * sizeof(uint64_t), 64);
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
   util_dynarray_init(&operation->tasks, NULL);

   struct rkt_screen *screen = rkt_screen(subgraph->base.context->screen);
   operation->soc = screen->soc;
   operation->cbuf_banks = screen->cbuf_banks;
   operation->cbuf_entries_per_bank = screen->cbuf_entries_per_bank;
   operation->cbuf_bank_size = screen->cbuf_bank_size;

   operation->depthwise = rkt_is_depthwise(poperation);
   operation->padding_same = poperation->conv.padding_same;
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
   /*
    * ROCKET_PW_AS_3X3: rkt_fill_weights synthesises a 3x3 kernel for a 1x1
    * conv, with the outer ring at the weight zero point so it contributes
    * nothing to the MAC. Widen the geometry here too so every derived value
    * follows: the weight DMA counts, the CBUF weight bytes per kernel, the
    * kernel word in 0x1024, and the SAME padding, which becomes 1 on each side
    * and cancels against the ring.
    */
   if (getenv("ROCKET_PW_AS_3X3") && !operation->depthwise &&
       operation->input_channels > 4 &&
       operation->weights_width == 1 && operation->weights_height == 1) {
      operation->weights_width = 3;
      operation->weights_height = 3;
      operation->padding_same = true;
   }
   operation->weights_zero_point = poperation->conv.weight_tensor->zero_point;
   /*
    * MobileNet conv/depthwise weights are PER-AXIS quantized: the real scales
    * live in weight_tensor->scales[output_channel], while the singular
    * ->scale field is left ~1.0. Using the singular scale made the OUT_CVT
    * requant multiplier ~320x too large, so every normal-path layer saturated
    * to the output offset (depthwise -> 0x80, pointwise -> 0x00) and the whole
    * graph after the first conv came out constant/zero. The DPU OUT_CVT is a
    * single global scale, so collapse the per-channel scales to their mean as
    * a first-order requant (per-channel correction belongs in the weight-buffer
    * tail, like the vendor, and is a TODO).
    */
   if (poperation->conv.weight_tensor->scales) {
      unsigned n = poperation->output_tensors[0]->dims[3];
      float sum = 0.0f;
      for (unsigned c = 0; c < n; c++)
         sum += poperation->conv.weight_tensor->scales[c];
      operation->weights_scale = n ? sum / n : poperation->conv.weight_tensor->scale;
   } else {
      operation->weights_scale = poperation->conv.weight_tensor->scale;
   }

   /*
    * The lift, once, for both the coefficient table (A) and the output offset
    * the emitter writes. Searched only where one multiplier serves every
    * channel and the generic emitter programs it: not for per-axis weights
    * whose scales differ, and not for the RK3576 first convolution, whose
    * emitter scales and shifts differently. Elsewhere it is the output zero
    * point, as before.
    */
   int32_t lift_acc = -1;
   operation->out_lift = rkt_out_lift(operation->output_zero_point);
   {
      const float *ws = poperation->conv.weight_tensor->scales;
      bool one_scale = true;

      if (ws)
         for (unsigned c = 1; c < operation->output_channels; c++)
            if (ws[c] != ws[0])
               one_scale = false;
      if (rkt_screen(subgraph->base.context->screen)->soc == RKT_SOC_RK3576 &&
          one_scale &&
          !(!operation->depthwise && operation->input_channels <= 4))
         operation->out_lift = rkt_out_lift_search(
            operation->output_zero_point,
            (operation->input_scale * operation->weights_scale) /
               operation->output_scale,
            &lift_acc);
   }

   operation->weights = rkt_fill_weights(subgraph, poperation);
   operation->biases =
      rkt_fill_biases(subgraph, poperation, &operation->truncate_bits,
                      operation->out_lift, lift_acc);
}

static struct rkt_operation *
find_first_consumer(struct rkt_ml_subgraph *subgraph, unsigned tensor_index)
{
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      if (operation->input_index == tensor_index ||
          ((operation->ew_add || operation->ew_fused) &&
           operation->add_tensor == (int)tensor_index))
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
   /*
    * Per-axis quantization not supported. Only the ACTIVATIONS are held to
    * this: rkt_ml_operation_supported() calls it on the input and output
    * tensors only, because per-axis weights and biases are handled (see the
    * comment at the call site). For details see:
    * https://ai.google.dev/edge/litert/models/quantization_spec#per-axis_vs_per-tensor
    */
   return tensor->scales == NULL && tensor->zero_points == NULL;
}

bool
rkt_ml_operation_supported(struct pipe_context *pcontext,
                           const struct pipe_ml_operation *operation)
{
   bool supported = false;

   switch (operation->type) {
   case PIPE_ML_OPERATION_TYPE_CONVOLUTION: {
      struct pipe_tensor *input_tensor = operation->input_tensors[0];
      struct pipe_tensor *weight_tensor = operation->conv.weight_tensor;
      struct pipe_tensor *bias_tensor = operation->conv.bias_tensor;
      struct pipe_tensor *output_tensor = operation->output_tensors[0];

      // Dilation not yet implemented. Per-axis WEIGHTS/BIAS are now handled
      // (rkt_coefs.c emits the per-channel C[oc] from weight_tensor->scales[],
      // validated byte-exact on the board); activations stay per-tensor.
      (void) weight_tensor;
      (void) bias_tensor;
      if (tensor_quantization_supported(input_tensor) &&
          tensor_quantization_supported(output_tensor) &&
          operation->conv.dilation_width_factor == 1 &&
          operation->conv.dilation_height_factor == 1)
         supported = true;

      break;
   }
   case PIPE_ML_OPERATION_TYPE_ADD:
      supported = operation->input_tensors[0]->resource == NULL &&
                  operation->input_tensors[1]->resource == NULL;
      /*
       * An add is fused into the convolution before it, as the DPU's element
       * wise stage, and only the RK3588 emitter programs that stage.
       * fill_regcmd_rk3576_normal() writes none of it, so on the RK3576 the
       * add was dropped and its output was the convolution's: round 551
       * measured MobileNet V2's first add equal to op 8's output in every
       * one of 75264 bytes. Decline it so it runs on the CPU until the
       * RK3576 element wise stage is written.
       *
       * ROCKET_RK3576_ADD=1 accepts it again.
       */
      /*
       * Round 553 wrote that stage as its own task (fill_regcmd_rk3576_ew),
       * the way the vendor's toolkit emits it, and round 571 made it right
       * with the main operand's conversion record the vendor runtime keeps
       * at 0x5024: MobileNet V2 top-1 653 as the CPU, largest difference 3,
       * 6.4 ms against 8.7 with the adds on the CPU. ROCKET_RK3576_ADD=0
       * declines it, the control. A tensor of four channels or fewer, which
       * the RK3576 keeps tight rather than in atoms, stays on the CPU.
       */
      if (rkt_screen(pcontext->screen)->soc == RKT_SOC_RK3576) {
         const char *ra = getenv("ROCKET_RK3576_ADD");
         if ((ra && !strcmp(ra, "0")) ||
             operation->output_tensors[0]->dims[3] <= 4)
            supported = false;
      }
      break;
   default:
      supported = false;
   }

   return supported;
}

/*
 * The RK3576 add as an identity 1x1 convolution over the main operand, with
 * the other operand brought in by the DPU's element-wise stage.
 *
 * Rounds 553-560 ran the add as its own DPU/RDMA task, the way the vendor's
 * toolkit emits it, and read the element-wise operand exactly but never the
 * main one: on this stack the MRDMA does not deliver it. The conv path's main
 * data, CORE into DPU, is what every layer already uses. So the main operand
 * goes through a 1x1 conv whose weights are the identity at weight scale 1
 * and zero bias, which leaves the accumulator in units of the main operand's
 * scale, and the element-wise stage adds the other operand converted to those
 * units before the output conversion the conv already does.
 */
static void
lower_add_rk3576(struct rkt_ml_subgraph *subgraph,
                 const struct pipe_ml_operation *padd,
                 struct rkt_operation *operation)
{
   struct pipe_context *pcontext = subgraph->base.context;
   struct pipe_tensor *t0 = padd->input_tensors[0];
   struct pipe_tensor *t1 = padd->input_tensors[1];
   bool swap = t1->scale > t0->scale;
   if (getenv("ROCKET_EW_SWAP"))
      swap = !swap;
   struct pipe_tensor *tm = swap ? t1 : t0;
   struct pipe_tensor *te = swap ? t0 : t1;
   unsigned c = tm->dims[3];

   struct pipe_tensor wt = {0}, bt = {0};
   wt.dims[0] = c; wt.dims[1] = 1; wt.dims[2] = 1; wt.dims[3] = c;
   wt.scale = 1.0f;
   wt.zero_point = 0x80;
   wt.resource = pipe_buffer_create(pcontext->screen, 0, PIPE_USAGE_DEFAULT, c * c);
   uint8_t *w = malloc(c * c);
   memset(w, 0x80, c * c);
   for (unsigned i = 0; i < c; i++)
      w[i * c + i] = 0x81;
   pipe_buffer_write(pcontext, wt.resource, 0, c * c, w);
   free(w);

   bt.dims[0] = c;
   bt.scale = tm->scale;
   bt.resource = pipe_buffer_create(pcontext->screen, 0, PIPE_USAGE_DEFAULT, c * 4);
   int32_t *b = calloc(c, 4);
   pipe_buffer_write(pcontext, bt.resource, 0, c * 4, b);
   free(b);

   struct pipe_tensor *ins[1] = { tm };
   struct pipe_tensor *outs[1] = { padd->output_tensors[0] };
   struct pipe_ml_operation conv = {0};
   conv.type = PIPE_ML_OPERATION_TYPE_CONVOLUTION;
   conv.input_tensors = ins;
   conv.input_count = 1;
   conv.output_tensors = outs;
   conv.output_count = 1;
   conv.conv.weight_tensor = &wt;
   conv.conv.bias_tensor = &bt;
   conv.conv.stride_x = 1;
   conv.conv.stride_y = 1;
   conv.conv.padding_same = true;
   conv.conv.pointwise = true;
   conv.conv.dilation_width_factor = 1;
   conv.conv.dilation_height_factor = 1;

   lower_convolution(subgraph, &conv, operation);

   pipe_resource_reference(&wt.resource, NULL);
   pipe_resource_reference(&bt.resource, NULL);

   operation->ew_fused = true;
   operation->add_tensor = te->index;
   operation->add_zero_point = te->zero_point;
   operation->add_scale = te->scale;
}

struct pipe_ml_subgraph *
rkt_ml_subgraph_create(struct pipe_context *pcontext,
                       const struct pipe_ml_operation *poperations,
                       unsigned count)
{
   struct rkt_ml_subgraph *subgraph;
   unsigned tensor_count;

   subgraph = calloc(1, sizeof(*subgraph));
   subgraph->base.context = pcontext;

   tensor_count = count_tensors(poperations, count);
   util_dynarray_init(&subgraph->tensors, NULL);
   util_dynarray_init(&subgraph->operations, NULL);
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
         lower_convolution(subgraph, &poperations[i], &operation);
         util_dynarray_append(&subgraph->operations, struct rkt_operation,
                              operation);
         break;
      case PIPE_ML_OPERATION_TYPE_ADD:
         if (rkt_screen(subgraph->base.context->screen)->soc == RKT_SOC_RK3576 &&
             getenv("ROCKET_EW_FUSED")) {
            lower_add_rk3576(subgraph, &poperations[i], &operation);
            util_dynarray_append(&subgraph->operations, struct rkt_operation,
                                 operation);
            break;
         }
         if (rkt_screen(subgraph->base.context->screen)->soc == RKT_SOC_RK3576) {
            /*
             * Its own task, as the vendor runs it: the RK3576 conv emitter has no element-wise stage
             * to fuse into. The operand with the smaller scale goes through
             * the element-wise conversion, so its multiplier relative to the
             * main operand is at most one. ROCKET_EW_SWAP=1 swaps them.
             */
            const struct pipe_ml_operation *po = &poperations[i];
            struct pipe_tensor *t0 = po->input_tensors[0];
            struct pipe_tensor *t1 = po->input_tensors[1];
            bool swap = t1->scale > t0->scale;
            if (getenv("ROCKET_EW_SWAP"))
               swap = !swap;
            struct pipe_tensor *tm = swap ? t1 : t0;
            struct pipe_tensor *te = swap ? t0 : t1;
            struct pipe_tensor *to = po->output_tensors[0];

            operation.ew_add = true;
            operation.soc = RKT_SOC_RK3576;
            operation.input_index = tm->index;
            operation.input_width = tm->dims[1];
            operation.input_height = tm->dims[2];
            operation.input_channels = tm->dims[3];
            operation.input_zero_point = tm->zero_point;
            operation.input_scale = tm->scale;
            operation.add_tensor = te->index;
            operation.add_zero_point = te->zero_point;
            operation.add_scale = te->scale;
            operation.output_index = to->index;
            operation.output_width = to->dims[1];
            operation.output_height = to->dims[2];
            operation.output_channels = to->dims[3];
            operation.output_zero_point = to->zero_point;
            operation.output_scale = to->scale;
            /*
             * The main operand's own conversion, which the BRDMA reads from
             * 0x5024 (501c = 0x1a). Captured from the vendor runtime on the
             * TaishanPi 3M (board r570, rknpu through Kiln, mainline kernel):
             * a 64 byte record holding -z_main as an int32 at +0 and +16 and
             * 2^14 as an int16 at +32. That is the main operand's zero point
             * and the 2^14 the conversion below assumes, which rounds 554-560
             * could not find in any register because it is not one.
             */
            {
               uint8_t rec[64] = {0};
               int32_t a = -((int)tm->zero_point - 0x80);
               uint16_t c = 0x4000;
               memcpy(rec + 0, &a, 4);
               memcpy(rec + 16, &a, 4);
               memcpy(rec + 32, &c, 2);
               struct pipe_context *pc = subgraph->base.context;
               operation.biases = pipe_buffer_create(pc->screen, 0,
                                                     PIPE_USAGE_DEFAULT, 64);
               pipe_buffer_write(pc, operation.biases, 0, 64, rec);
            }
            util_dynarray_init(&operation.tasks, NULL);
            util_dynarray_append(&subgraph->operations, struct rkt_operation,
                                 operation);
            break;
         }
      {
         /* Fuse tensor addition into convolution*/
         struct rkt_operation *input_op_1 =
            find_producer(subgraph, poperations[i].input_tensors[1]->index);
         struct rkt_operation *input_op_2 =
            find_producer(subgraph, poperations[i].input_tensors[0]->index);

         assert(input_op_1);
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

         break;
      }
      default:
         DBG("poperation->type %d\n", poperations[i].type);
         UNREACHABLE("Unsupported ML operation type");
      }
   }

   /* Create input tensors */
   enum rkt_soc soc = rkt_screen(subgraph->base.context->screen)->soc;
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      unsigned input_size;

      if (soc == RKT_SOC_RK3576 && !operation->depthwise &&
          operation->input_channels <= 4) {
         /*
          * RK3576 first-conv (ARGB) reads a TIGHT NHWC input -- 3 bytes/pixel,
          * row-major buf[(h*W+w)*3+c], no 16-byte-atomic padding (captured from
          * the board's feature BO). The generic atomic layout (32 B/pixel) makes
          * the CNA read garbage and the conv output collapses to the zero-point.
          */
         input_size = rkt_fc_width(operation->input_width) *
                      operation->input_height * operation->input_channels;
      } else {
         unsigned input_channels_1 =
            DIV_ROUND_UP(operation->input_channels, FEATURE_ATOMIC_SIZE) * 2;
         unsigned input_channels_2 = FEATURE_ATOMIC_SIZE;
         input_size = operation->input_width * operation->input_height *
                      input_channels_1 * input_channels_2;
      }

      create_tensor(subgraph, operation->input_index, input_size);
      if (operation->ew_add || operation->ew_fused)
         create_tensor(subgraph, operation->add_tensor, input_size);
   }

   /* Create output tensors */
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      struct rkt_resource *res =
         rkt_get_tensor(subgraph, operation->output_index);
      if (res != NULL)
         continue;

      create_tensor(subgraph, operation->output_index,
                    calc_raw_output_size(operation));
   }

   /* Compile */
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      rkt_split_tasks(subgraph, operation);
      compile_operation(subgraph, operation);
   }

   /*
    * RK3576 whole-graph single-job dispatch -- DISABLED again. Re-enabling it
    * (even with the per-resume soft-reset now in place) made the kernel re-kick
    * each task from a mid-graph regcmd address and mis-stride the PC: ALL layers,
    * conv0 included, went to distinct=1. The vendor runs the whole graph in ONE
    * PC submit (task_number=N) and its PC iterates task_number off ONE OP_EN with
    * a commit sequence byte-identical to rocket's -- but rocket's PC stops after
    * ~1 task. Per-op keeps conv0 working (distinct=163); the chain breaks because
    * intermediate layers in their own submit don't read their DRAM input. The
    * remaining work is making rocket's PC actually iterate task_number off one
    * OP_EN (true whole-graph), not the per-task re-kick. Keep per-op for now.
    */
   /*
    * RK3576 whole-graph single-job dispatch -- DISABLED (back to per-op).
    * Whole-graph needs the PC to iterate task_number tasks off one OP_EN, but
    * rocket's units only engage via an in-stream broadcast OP_EN (target 0x81 ->
    * all units' reg 0x08 = 0x1d), which ALSO hits the PC's reg 0x08 and restarts
    * the PC each task -> PC_TASK_STATUS stays 0/N, nothing iterates. Stripping
    * the in-stream OP_EN and pulsing PC_OP_EN=0x1d from the kernel does NOT
    * engage the units (a plain pc_writel only writes the PC, not the broadcast),
    * so all units stay at exec_ever=0. The vendor's units engage straight from
    * the S_POINTER arming (EXECUTER_PP_EN) with NO in-stream OP_EN; rocket's do
    * not -- that executer-engages-from-arming gap is the single root of both the
    * whole-graph PC stall AND the per-op first-job ping-pong race, and it is
    * undocumented HW state. Keep per-op (conv0 computes occasionally) until it's
    * cracked. The kernel rocket.multitask_poll path + the strip in
    * rkt_pack_graph_regcmd remain for the next attempt.
    */
   /*
    * RK3576 whole-graph, gated on ROCKET_WHOLE_GRAPH so the DEFAULT stays the
    * known-good per-op path (normal inference still runs without the env).
    * The vendor-exact test: ROCKET_WHOLE_GRAPH=1 + ROCKET_STRIP_OPEN=1 (that
    * second one is what strips the in-stream OP_EN; WHOLE_GRAPH alone only
    * packs the graph) + kernel rocket.multitask_poll=1 + rocket.perjob_ppinit=0 (the vendor
    * never re-inits the PP state per job) + rocket.wg_open=0x1 (vendor PC_OP_EN
    * pulse) -- let the units engage from the arming the way the vendor's do,
    * instead of the in-stream broadcast that restarts the PC.
    */
   if (getenv("ROCKET_WHOLE_GRAPH"))
      rkt_pack_graph_regcmd(subgraph);

   return &subgraph->base;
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
      } else if (screen->soc == RKT_SOC_RK3576 && !operation->depthwise &&
                 input_channels <= 4) {
         /*
          * RK3576 first-conv: copy the NHWC image into the input BO TIGHT and
          * RAW -- buf[(h*W+w)*3+c] = input[(h*W+w)*3+c], 3 bytes/pixel, no atomic
          * padding and no -0x80 centering (the captured feature BO holds the raw
          * pixel bytes; the CNA subtracts the input zero-point itself).
          */
         struct pipe_transfer *transfer_out;
         uint8_t *map = pipe_buffer_map(pcontext, &input_tensor->base,
                                        PIPE_MAP_WRITE, &transfer_out);

         unsigned row = operation->input_width * input_channels;
         unsigned stride = rkt_fc_width(operation->input_width) *
                           input_channels;

         if (stride == row) {
            memcpy(map, inputs[i], row * operation->input_height);
         } else {
            /*
             * The widened first-conv input. Every row keeps its real pixels and
             * the columns past them hold the input zero point, so the last
             * window reads a real byte where the hardware would otherwise
             * generate a pad of zero. See rkt_fc_width().
             */
            const uint8_t *src = inputs[i];
            for (unsigned y = 0; y < operation->input_height; y++) {
               memcpy(map + y * stride, src + y * row, row);
               memset(map + y * stride + row,
                      (uint8_t)operation->input_zero_point, stride - row);
            }
         }
         pipe_buffer_unmap(pcontext, transfer_out);

         if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS))
            rkt_dump_buffer(map, "input", 0, 0, 0,
                            rkt_get_tensor(subgraph, input_idxs[i])->bo_size);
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
            unsigned n = 0;
            for (int u = 0; u < DIV_ROUND_UP(input_channels, FEATURE_ATOMIC_SIZE);
                 u++) {
               for (int x = 0; x < input_width; x++) {
                  for (int y = 0; y < input_height; y++) {
                     for (int c = 0; c < FEATURE_ATOMIC_SIZE; c++) {
                        unsigned input_channel = c + u * FEATURE_ATOMIC_SIZE;
                        if (input_channel < input_channels)
                           map[n++] = input_in[x][y][input_channel] - 0x80;
                        else
                           map[n++] = zero_point - 0x80;
                     }
                  }
               }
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

   struct util_dynarray jobs = {0};
   util_dynarray_init(&jobs, NULL);

   if (subgraph->graph_regcmd) {
      /*
       * RK3576: dispatch the ENTIRE graph as ONE PC job (vendor model). All tasks
       * were repacked at a uniform stride by rkt_pack_graph_regcmd, so the kernel
       * issues one PC submit with task_number = total tasks and a single OP_EN.
       * This keeps the producer/consumer ping-pong in lockstep across the whole
       * graph, so the first layer (conv0) is task 0 of a warm pipeline instead of
       * a cold standalone kick that never engages.
       *
       * BO sync set: outputs = every op's output tensor (each written once);
       * inputs = only EXTERNAL inputs (op inputs / add tensors not produced by any
       * op). Intermediates are ordered by the hardware within the single job, so
       * they must not appear in both lists (that would double-lock the BO).
       */
      struct util_dynarray out_set = {0};
      struct util_dynarray in_set = {0};
      util_dynarray_init(&out_set, NULL);
      util_dynarray_init(&in_set, NULL);

      util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                             operation) {
         uint32_t h = rkt_get_tensor(subgraph, operation->output_index)->handle;
         util_dynarray_append(&out_set, uint32_t, h);
      }

      util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                             operation) {
         unsigned idxs[2];
         unsigned n = 0;
         idxs[n++] = operation->input_index;
         if (operation->add_tensor != -1)
            idxs[n++] = operation->add_tensor;

         for (unsigned k = 0; k < n; k++) {
            uint32_t h = rkt_get_tensor(subgraph, idxs[k])->handle;
            bool skip = false;
            util_dynarray_foreach (&out_set, uint32_t, oh)
               if (*oh == h)
                  skip = true;
            util_dynarray_foreach (&in_set, uint32_t, ih)
               if (*ih == h)
                  skip = true;
            if (!skip)
               util_dynarray_append(&in_set, uint32_t, h);
         }
      }

      unsigned in_count = util_dynarray_num_elements(&in_set, uint32_t);
      unsigned out_count = util_dynarray_num_elements(&out_set, uint32_t);
      uint32_t *in_bo_handles = malloc(in_count * sizeof(uint32_t));
      uint32_t *out_bo_handles = malloc(out_count * sizeof(uint32_t));
      memcpy(in_bo_handles, util_dynarray_begin(&in_set),
             in_count * sizeof(uint32_t));
      memcpy(out_bo_handles, util_dynarray_begin(&out_set),
             out_count * sizeof(uint32_t));
      util_dynarray_fini(&in_set);
      util_dynarray_fini(&out_set);

      struct drm_rocket_task *tasks =
         calloc(subgraph->graph_task_count, sizeof(*tasks));
      unsigned task_count = 0;
      util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                             operation) {
         util_dynarray_foreach (&operation->tasks, struct split_task, task) {
            tasks[task_count].regcmd = task->regcfg_addr;
            tasks[task_count].regcmd_count = task->regcfg_amount;
            task_count++;
         }
      }

      /*
       * ROCKET_DUP_TASK: the packer replicated the region to graph_task_count
       * blocks, but only task_count real split_tasks were iterated above. Fill
       * the duplicate entries by striding from task[0] at the uniform pitch
       * (the packer wrote a real copy of the regcmd at each), so the PC sees
       * graph_task_count REAL contiguous tasks.
       */
      if (task_count > 0) {
         unsigned stride_b = subgraph->graph_stride_amount * sizeof(uint64_t);
         uint64_t base = tasks[0].regcmd;
         uint32_t cnt0 = tasks[0].regcmd_count;
         while (task_count < subgraph->graph_task_count) {
            tasks[task_count].regcmd = base + (uint64_t)task_count * stride_b;
            tasks[task_count].regcmd_count = cnt0;
            task_count++;
         }
      }

      struct drm_rocket_job job = {0};
      job.task_struct_size = sizeof(struct drm_rocket_task);
      job.in_bo_handles = (uint64_t)(uintptr_t)in_bo_handles;
      job.in_bo_handle_count = in_count;
      job.out_bo_handles = (uint64_t)(uintptr_t)out_bo_handles;
      job.out_bo_handle_count = out_count;
      job.tasks = (uint64_t)tasks;
      job.task_count = task_count;
      util_dynarray_append(&jobs, struct drm_rocket_job, job);
   } else
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      unsigned num_inputs = operation->add_tensor != -1 ? 2 : 1;
      uint32_t *in_bo_handles = calloc(num_inputs, sizeof(uint32_t));
      uint32_t *out_bo_handles = malloc(sizeof(uint32_t));

      in_bo_handles[0] = rkt_get_tensor(subgraph, operation->input_index)->handle;

      if (operation->add_tensor != -1)
         in_bo_handles[1] =
            rkt_get_tensor(subgraph, operation->add_tensor)->handle;

      out_bo_handles[0] =
         rkt_get_tensor(subgraph, operation->output_index)->handle;

      if (operation->reuse_weights_cbuf && getenv("ROCKET_TILE_JOBS") == NULL) {
         /* Submit all tasks to the same core, so weights can be reused */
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
         util_dynarray_append(&jobs, struct drm_rocket_job, job);
      } else {
         /* Spread tasks among cores, for parallelism */
         util_dynarray_foreach (&operation->tasks, struct split_task, task) {
            struct drm_rocket_task *ktask = calloc(1, sizeof(*ktask));
            ktask->regcmd = task->regcfg_addr;
            ktask->regcmd_count = task->regcfg_amount;

            /* Each spread job needs its OWN copy of the BO-handle arrays: the
             * cleanup loop frees per-job, so sharing the op-level arrays across
             * N tile jobs would free them N times (double-free / heap corruption).
             * Harmless when only one op-task spreads, but Path B (ROCKET_TILE_JOBS)
             * routes multi-tile reuse ops here, triggering it. */
            uint32_t *in_copy = malloc(num_inputs * sizeof(uint32_t));
            memcpy(in_copy, in_bo_handles, num_inputs * sizeof(uint32_t));
            uint32_t *out_copy = malloc(sizeof(uint32_t));
            *out_copy = out_bo_handles[0];

            struct drm_rocket_job job = {0};
            job.task_struct_size = sizeof(struct drm_rocket_task);
            job.in_bo_handles = (uint64_t)(uintptr_t)in_copy;
            job.in_bo_handle_count = num_inputs;
            job.out_bo_handles = (uint64_t)(uintptr_t)out_copy;
            job.out_bo_handle_count = 1;
            job.tasks = (uint64_t)ktask;
            job.task_count = 1;
            util_dynarray_append(&jobs, struct drm_rocket_job, job);
         }
         /* The op-level arrays are unused now (each job copied them). */
         free(in_bo_handles);
         free(out_bo_handles);
      }
   }

   struct drm_rocket_submit submit = {0};
   submit.job_struct_size = sizeof(struct drm_rocket_job);
   submit.jobs = (uint64_t)util_dynarray_begin(&jobs);
   submit.job_count = util_dynarray_num_elements(&jobs, struct drm_rocket_job);

   /*
    * ROCKET_JOB_STATS=1 prints how the graph was cut up, because the shape of
    * that cut is not observable from a correct result. Round 221 ran MobileNet
    * with and without ROCKET_WHOLE_GRAPH and got byte identical answers, which
    * is equally consistent with the whole graph path running and with it never
    * engaging at all. A count distinguishes them.
    */
   if (getenv("ROCKET_JOB_STATS")) {
      unsigned tasks = 0;
      util_dynarray_foreach (&jobs, struct drm_rocket_job, j)
         tasks += j->task_count;
      fprintf(stderr, "rocket: submit %u job%s, %u task%s, whole_graph=%s\n",
              submit.job_count, submit.job_count == 1 ? "" : "s", tasks,
              tasks == 1 ? "" : "s", subgraph->graph_regcmd ? "yes" : "no");
   }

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
      uint8_t(*output_in)[operation->output_height][operation->output_width]
                         [FEATURE_ATOMIC_SIZE];
      uint8_t(*output_out)[operation->output_width][operation->output_channels];

      DBG("Before pipe_buffer_map\n");
      raw_output = pipe_buffer_map(pcontext, &output_tensor->base, PIPE_MAP_READ,
                                   &transfer);
      DBG("After pipe_buffer_map\n");

      DBG("Converting data\n");

      output_in = (void *)raw_output;
      output_out = (void *)outputs[i];

      if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS))
         rkt_dump_buffer(raw_output, "output", 0, 0, 0, output_tensor->bo_size);

      for (int oc = 0; oc < operation->output_channels; oc++) {
         for (int x = 0; x < operation->output_width; x++) {
            for (int y = 0; y < operation->output_height; y++) {
               unsigned c = oc % FEATURE_ATOMIC_SIZE;
               unsigned g = oc / FEATURE_ATOMIC_SIZE;
               output_out[y][x][oc] = output_in[g][y][x][c] + 0x80;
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
rkt_ml_subgraph_destroy(struct pipe_context *context,
                        struct pipe_ml_subgraph *psubgraph)
{
   struct rkt_ml_subgraph *subgraph = (struct rkt_ml_subgraph *)(psubgraph);

   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, operation)
      free_operation(operation);
   util_dynarray_fini(&subgraph->operations);

   pipe_resource_reference(&subgraph->graph_regcmd, NULL);

   util_dynarray_foreach (&subgraph->tensors, struct pipe_resource *, tensor)
      if (tensor)
         pipe_resource_reference(tensor, NULL);
   util_dynarray_fini(&subgraph->tensors);

   free(subgraph);
}
