/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "renderonly/renderonly.h"
#include "util/log.h"
#include "util/macros.h"

#ifndef RKT_SCREEN_H
#define RKT_SCREEN_H

enum rkt_dbg {
   ROCKET_DBG_MSGS = BITFIELD_BIT(0),
   ROCKET_DBG_DUMP_BOS = BITFIELD_BIT(1),
   ROCKET_DBG_ZERO = BITFIELD_BIT(2),
};

extern int rocket_debug;

#define DBG_ENABLED(flag) unlikely(rocket_debug &(flag))

#define DBG(fmt, ...)                                 \
   do {                                               \
      if (DBG_ENABLED(ROCKET_DBG_MSGS))               \
         mesa_logd("%s:%d: " fmt, __func__, __LINE__, \
                   ##__VA_ARGS__);                    \
   } while (0)

/*
 * The NPU generations rocket knows about. RK3566 and RK3568 carry the same
 * NPU (RK356X); it shares the NVDLA-derived units with RK3588 but has a
 * smaller CBUF, a CMAC unit that has to be programmed and enabled, and a
 * few registers at other offsets or in other units.
 */
enum rkt_soc {
   RKT_SOC_RK3588 = 0,
   RKT_SOC_RK356X,
};

struct rkt_ml_device {
   struct pipe_ml_device base;
   struct pipe_context *context;
};

static inline struct rkt_ml_device *
rkt_ml_device(struct pipe_ml_device *dev)
{
   return (struct rkt_ml_device *)dev;
}

struct rkt_screen {
   struct pipe_screen pscreen;

   int fd;
   struct renderonly *ro;
   struct rkt_ml_device ml_device;

   enum rkt_soc soc;

   /* The kernel took DRM_ROCKET_SUBMIT_CHAIN_TASKS (cleared on -EINVAL). */
   bool chain_tasks;
};

static inline struct rkt_screen *
rkt_screen(struct pipe_screen *p)
{
   return (struct rkt_screen *)p;
}

static inline struct rkt_screen *
rkt_ml_device_screen(struct pipe_ml_device *pdevice)
{
   struct rkt_ml_device *dev = rkt_ml_device(pdevice);
   return container_of(dev, struct rkt_screen, ml_device);
}

struct rkt_context {
   struct pipe_context base;
};

static inline struct rkt_context *
rkt_context(struct pipe_context *pctx)
{
   return (struct rkt_context *)pctx;
}

struct rkt_resource {
   struct pipe_resource base;

   uint32_t handle;
   uint64_t phys_addr;
   uint64_t obj_addr;
   uint64_t fake_offset;
   uint64_t bo_size;
   void *map;
};

static inline struct rkt_resource *
rkt_resource(struct pipe_resource *p)
{
   return (struct rkt_resource *)p;
}

struct pipe_screen *rkt_screen_create(int fd,
                                      const struct pipe_screen_config *config,
                                      struct renderonly *ro);

#endif /* RKT_SCREEN_H */
