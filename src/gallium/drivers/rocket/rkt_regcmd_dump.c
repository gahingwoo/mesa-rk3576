/*
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 * SPDX-License-Identifier: MIT
 */

/*
 * TEST tool: build the register command stream of one convolution on the
 * host, without an NPU or the rocket kernel driver, and print it in the
 * format of rknn_regcmd.py so it can be diffed against a vendor stream.
 *
 * Every BO address is 0, as in a stream compiled into an .rknn file
 * (the vendor runtime relocates them at load).
 *
 *   rocket_regcmd_dump [--soc rk3566|rk3588] [--in W,H,C] [--out C]
 *                      [--kernel K] [--stride S] [--pad P] [--pads T,B,L,R]
 *                      [--zp IN,W,OUT] [--scale IN,W,OUT] [--depthwise]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rkt_ml.h"
#include "rkt_regcmd.h"
#include "rkt_task.h"

int
main(int argc, char **argv)
{
   struct rkt_screen screen = {0};
   struct pipe_context context = {0};
   struct rkt_ml_subgraph subgraph = {0};
   struct rkt_resource tensors[2] = {0};
   struct rkt_resource weights = {0}, biases = {0};
   struct rkt_operation op = {0};
   unsigned in_w = 8, in_h = 8, in_c = 32, out_c = 32, k = 1, stride = 1;
   unsigned pad = 0, izp = 0, wzp = 128, ozp = 0;
   unsigned pt = 0, pb = 0, pl = 0, pr = 0;
   bool has_pads = false;
   float is = 2.0f / 255, ws = (1.0f / 32) / 127, os = 2.0f / 255;
   bool depthwise = false;

   screen.soc = RKT_SOC_RK356X;

   for (int i = 1; i < argc; i++) {
      const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";

      if (!strcmp(a, "--soc")) {
         screen.soc = strcmp(v, "rk3588") ? RKT_SOC_RK356X : RKT_SOC_RK3588;
         i++;
      } else if (!strcmp(a, "--in")) {
         sscanf(v, "%u,%u,%u", &in_w, &in_h, &in_c);
         i++;
      } else if (!strcmp(a, "--out")) {
         out_c = atoi(v);
         i++;
      } else if (!strcmp(a, "--kernel")) {
         k = atoi(v);
         i++;
      } else if (!strcmp(a, "--stride")) {
         stride = atoi(v);
         i++;
      } else if (!strcmp(a, "--pad")) {
         pad = atoi(v);
         i++;
      } else if (!strcmp(a, "--pads")) {
         sscanf(v, "%u,%u,%u,%u", &pt, &pb, &pl, &pr);
         has_pads = true;
         i++;
      } else if (!strcmp(a, "--zp")) {
         sscanf(v, "%u,%u,%u", &izp, &wzp, &ozp);
         i++;
      } else if (!strcmp(a, "--scale")) {
         sscanf(v, "%f,%f,%f", &is, &ws, &os);
         i++;
      } else if (!strcmp(a, "--depthwise")) {
         depthwise = true;
      } else {
         fprintf(stderr, "unknown argument %s\n", a);
         return 1;
      }
   }

   context.screen = &screen.pscreen;
   subgraph.context = &context;
   subgraph.tensors = UTIL_DYNARRAY_INIT;
   for (unsigned i = 0; i < 2; i++) {
      struct pipe_resource *r = &tensors[i].base;
      util_dynarray_append(&subgraph.tensors, r);
   }

   op.tasks = UTIL_DYNARRAY_INIT;
   op.weights = &weights.base;
   op.biases = &biases.base;
   op.depthwise = depthwise;
   if (!has_pads)
      pt = pb = pl = pr = pad;
   op.padding_top = pt;
   op.padding_bottom = pb;
   op.padding_left = pl;
   op.padding_right = pr;
   op.stride = stride;
   op.add_tensor = -1;

   op.input_index = 0;
   op.input_width = in_w;
   op.input_height = in_h;
   op.input_channels = in_c;
   op.input_zero_point = izp;
   op.input_scale = is;

   op.output_index = 1;
   op.output_width = (in_w + pl + pr - k) / stride + 1;
   op.output_height = (in_h + pt + pb - k) / stride + 1;
   op.output_channels = depthwise ? in_c : out_c;
   op.output_zero_point = ozp;
   op.output_scale = os;

   op.weights_width = k;
   op.weights_height = k;
   op.weights_zero_point = wzp;
   op.weights_scale = ws;

   rkt_split_tasks(&subgraph, &op);

   unsigned num_tasks = util_dynarray_num_elements(&op.tasks, struct split_task);
   for (unsigned t = 0; t < num_tasks; t++) {
      struct util_dynarray regs = UTIL_DYNARRAY_INIT;

      rkt_fill_regcmd(&subgraph, &op, &regs, t);
      rkt_print_regcmd(stdout, t, util_dynarray_begin(&regs),
                       util_dynarray_num_elements(&regs, uint64_t));
      util_dynarray_fini(&regs);
   }

   return 0;
}
