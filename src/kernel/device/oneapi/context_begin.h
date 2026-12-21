/* SPDX-FileCopyrightText: 2021-2022 Intel Corporation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#if defined(WITH_NANOVDB)
#  include "kernel/util/nanovdb.h"
#  include <nanovdb/NanoVDB.h>
#endif

/* clang-format off */
struct ONEAPIKernelContext : public KernelParamsOneAPI {
  public:
#ifndef WITH_CYCLES_ONEAPI_SOFTWARE_TEXTURING
#    include "kernel/device/gpu/image.h"
#else
#    include "kernel/util/image.h"
#endif
  /* clang-format on */
