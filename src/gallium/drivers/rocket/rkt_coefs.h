/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 * SPDX-License-Identifier: MIT
 */

#ifndef RKT_COEFS_H
#define RKT_COEFS_H

#include "rkt_ml.h"

struct pipe_resource *
rkt_fill_weights(struct rkt_ml_subgraph *subgraph,
                 const struct pipe_ml_operation *poperation);

struct pipe_resource *
rkt_fill_biases(struct rkt_ml_subgraph *subgraph,
                const struct pipe_ml_operation *poperation,
                unsigned *truncate_bits);

/*
 * RK3576 keeps the per output channel requantisation in a table of 64 byte
 * records, one record per group of eight channels, laid out as eight int32
 * addends, eight int16 multiplicands and eight int16 scales. The SDP reads a
 * second operand from just past the table, so the buffer is larger than the
 * table itself.
 */
#define RKT_COEF_CHANNELS_PER_RECORD 8
#define RKT_COEF_RECORD_SIZE         64

static inline unsigned
rkt_coef_table_bytes(unsigned output_channels)
{
   return DIV_ROUND_UP(output_channels, RKT_COEF_CHANNELS_PER_RECORD) *
          RKT_COEF_RECORD_SIZE;
}

#endif /* RKT_COEFS_H */