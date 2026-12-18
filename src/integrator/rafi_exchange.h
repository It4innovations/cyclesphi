/* SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* cyclesphi rafi: data-parallel rendering with one MPI rank per GPU, the ray exchange through
 * the rafi library (https://github.com/ingowald/rafi). See docs/RAFI_MULTI_GPU.md.
 *
 * Every rank builds the same scene and keeps only its part of the acceleration structures
 * (Geometry::rafi_owner), renders the image rows y % size == rank with all their samples, and
 * forwards the intersection queries of its paths to the ranks whose part of the scene they can
 * hit (kernel/integrator/rafi.h). At the end of every render the render buffers of all ranks are
 * summed (PathTrace::rafi_reduce_render_buffers()).
 *
 * An application enables it with rafi_mpi_initialize() (built with WITH_CYCLES_RAFI) before it
 * creates the Cycles device, on the device of rafi_select_device(). */

#pragma once

#include "device/memory.h"

#include "util/types.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class Device;
class DeviceInfo;

class RafiExchange {
 public:
  virtual ~RafiExchange() = default;

  /* The exchange of this process, nullptr unless rafi is enabled. */
  static RafiExchange *get()
  {
    return instance();
  }
  static void set(RafiExchange *exchange)
  {
    instance() = exchange;
  }
  /* Enabled with more than one rank: the scene is split and the rays are forwarded. */
  static bool active()
  {
    const RafiExchange *exchange = get();
    return exchange && exchange->size() > 1;
  }

  virtual int rank() const = 0;
  virtual int size() const = 0;
  /* Rank and number of ranks on this node, for the choice of the GPU. */
  virtual int local_rank() const = 0;
  virtual int local_size() const = 0;

  /* Collectives of the render thread. */
  virtual void allreduce_sum(float *data, size_t num) = 0;
  virtual void broadcast(float *data, size_t num, int root) = 0;
  virtual void allreduce_min_max(uint64_t value, uint64_t *min_value, uint64_t *max_value) = 0;

  /* The device of this rank traces the queries of the other ranks while it is registered;
   * `max_num_rays` is the largest number of rays it forwards with one exchange(). */
  virtual void register_device(Device *device, int max_num_rays) = 0;
  virtual void unregister_device(Device *device) = 0;

  /* One render of all ranks (PathTrace). */
  virtual void begin_epoch() = 0;
  virtual void end_epoch() = 0;

  /* Ray routing grid, see GeometryManager::rafi_build_routing(). `cell_masks` has
   * resolution[0] * resolution[1] * resolution[2] entries (bit r: rank r owns geometry in the
   * cell), plus one last entry with the ranks that every ray is sent to. `boxes` are the bounds
   * of large objects outside the grid (min xyz, max xyz each), `box_masks` their ranks. */
  virtual void set_routing(const float3 bounds_min,
                           const float3 bounds_max,
                           const int resolution[3],
                           const vector<uint64_t> &cell_masks,
                           const vector<float> &boxes,
                           const vector<uint64_t> &box_masks) = 0;

  /* Not blocking: forward `num_rays` RafiRays at `rays` to the ranks they can hit and receive
   * the results (RafiClosestResult for closest, RafiShadowResult for shadow rays) into `results`, linked
   * per ray through `head` (num_rays items) and `next` (index + 1, 0 ends a list). `results` and
   * `next` need room for (size() - 1) * num_rays items. Slot 0 is for closest rays, slot 1 for
   * shadow rays; one request per slot at a time. */
  virtual bool submit(int slot,
                      bool shadow,
                      device_ptr rays,
                      int num_rays,
                      device_ptr results,
                      device_ptr head,
                      device_ptr next) = 0;
  /* 1: the results of the slot's request are there, 0: not yet, -1: failed or no request. */
  virtual int poll(int slot) = 0;
  /* Blocking: wait for the results of the slot's request. */
  virtual bool wait(int slot) = 0;

 private:
  static RafiExchange *&instance()
  {
    static RafiExchange *exchange = nullptr;
    return exchange;
  }
};

/* Built with WITH_CYCLES_RAFI (cycles_rafi_comm and integrator/rafi_exchange_mpi.cpp). */
#ifdef WITH_CYCLES_RAFI
/* Initialize MPI and the exchange, and make it RafiExchange::get(). Returns nullptr on failure.
 * Several calls return the same exchange. */
RafiExchange *rafi_mpi_initialize();
/* Stop the exchange (collective) and finalize MPI. */
void rafi_mpi_finalize();
/* The device of this rank among `devices` (GPUs of one type), with DeviceInfo::use_rafi,
 * rafi_rank and rafi_size set. Ranks on one node take the GPUs round robin. */
DeviceInfo rafi_select_device(const vector<DeviceInfo> &devices);
#endif

CCL_NAMESPACE_END
