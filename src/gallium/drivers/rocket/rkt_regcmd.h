/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#ifndef RKT_REGCMD_H
#define RKT_REGCMD_H

#include <stdio.h>

#include "rkt_ml.h"

void rkt_fill_regcmd(struct rkt_ml_subgraph *subgraph,
                     const struct rkt_operation *operation,
                     struct util_dynarray *regs, unsigned task_num);

/* Prints a task's stream in the format of rknn_regcmd.py, for diffing. */
void rkt_print_regcmd(FILE *f, unsigned task_num, const uint64_t *regs,
                      unsigned count);

#endif /* RKT_REGCMD_H */
