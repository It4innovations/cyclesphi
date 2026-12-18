/* SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* cyclesphi rafi: RafiExchange on top of the MPI and rafi side (rafi/rafi_comm.h). */

#ifdef WITH_CYCLES_RAFI

#  include "integrator/rafi_exchange.h"

#  include "device/device.h"
#  include "kernel/types.h"
#  include "rafi/rafi_comm.h"

#  include "util/thread.h"

#  include <cstdio>

CCL_NAMESPACE_BEGIN

class RafiExchangeMPI : public RafiExchange {
 public:
  explicit RafiExchangeMPI(rafi_cycles::Comm *comm) : comm_(comm) {}

  int rank() const override
  {
    return comm_->rank();
  }
  int size() const override
  {
    return comm_->size();
  }
  int local_rank() const override
  {
    return comm_->local_rank();
  }
  int local_size() const override
  {
    return comm_->local_size();
  }

  void allreduce_sum(float *data, const size_t num) override
  {
    comm_->allreduce_sum(data, num);
  }
  void broadcast(float *data, const size_t num, const int root) override
  {
    comm_->broadcast(data, num, root);
  }
  void allreduce_min_max(const uint64_t value, uint64_t *min_value, uint64_t *max_value) override
  {
    comm_->allreduce_min_max(value, min_value, max_value);
  }

  void register_device(Device *device, const int max_num_rays) override
  {
    comm_->set_device(
        device->info.num,
        max_num_rays,
        [device](const bool shadow, void *rays, void *results, const int num) {
          return device->rafi_trace(shadow ? DEVICE_KERNEL_INTEGRATOR_RAFI_INTERSECT_SHADOW_REMOTE :
                                             DEVICE_KERNEL_INTEGRATOR_RAFI_INTERSECT_CLOSEST_REMOTE,
                                    reinterpret_cast<device_ptr>(rays),
                                    reinterpret_cast<device_ptr>(results),
                                    num);
        });
  }

  void unregister_device(Device * /*device*/) override
  {
    comm_->print_statistics();
    comm_->clear_device();
  }

  void begin_epoch() override
  {
    comm_->begin_epoch();
  }
  void end_epoch() override
  {
    comm_->end_epoch();
  }

  void set_routing(const float3 bounds_min,
                   const float3 bounds_max,
                   const int resolution[3],
                   const vector<uint64_t> &cell_masks,
                   const vector<float> &boxes,
                   const vector<uint64_t> &box_masks) override
  {
    const float lo[3] = {bounds_min.x, bounds_min.y, bounds_min.z};
    const float hi[3] = {bounds_max.x, bounds_max.y, bounds_max.z};
    comm_->set_routing(lo,
                       hi,
                       resolution,
                       std::vector<uint64_t>(cell_masks.begin(), cell_masks.end()),
                       std::vector<float>(boxes.begin(), boxes.end()),
                       std::vector<uint64_t>(box_masks.begin(), box_masks.end()));
  }

  bool submit(const int slot,
              const bool shadow,
              const device_ptr rays,
              const int num_rays,
              const device_ptr results,
              const device_ptr head,
              const device_ptr next) override
  {
    return comm_->submit(slot,
                         shadow,
                         reinterpret_cast<void *>(rays),
                         num_rays,
                         reinterpret_cast<void *>(results),
                         reinterpret_cast<int *>(head),
                         reinterpret_cast<int *>(next));
  }

  int poll(const int slot) override
  {
    return comm_->poll(slot);
  }

  bool wait(const int slot) override
  {
    return comm_->wait(slot);
  }

  void finalize()
  {
    comm_->finalize();
  }

 private:
  rafi_cycles::Comm *comm_;
};

static thread_mutex rafi_mpi_mutex;
static RafiExchangeMPI *rafi_mpi_exchange = nullptr;

RafiExchange *rafi_mpi_initialize()
{
  const thread_scoped_lock lock(rafi_mpi_mutex);
  if (rafi_mpi_exchange) {
    return rafi_mpi_exchange;
  }
  rafi_cycles::PayloadSizes sizes;
  sizes.ray = int(sizeof(RafiRay));
  sizes.closest_result = int(sizeof(RafiClosestResult));
  sizes.shadow_result = int(sizeof(RafiShadowResult));
  rafi_cycles::Comm *comm = rafi_cycles::Comm::create(sizes);
  if (comm == nullptr) {
    return nullptr;
  }
  rafi_mpi_exchange = new RafiExchangeMPI(comm);
  RafiExchange::set(rafi_mpi_exchange);
  /* Sparse device memory for the object arrays split across the ranks. */
  device_sparse_memory.reserve = rafi_cycles::sparse_reserve;
  device_sparse_memory.map = rafi_cycles::sparse_map;
  device_sparse_memory.mapped_size = rafi_cycles::sparse_mapped_size;
  device_sparse_memory.free = rafi_cycles::sparse_free;
  return rafi_mpi_exchange;
}

void rafi_mpi_finalize()
{
  const thread_scoped_lock lock(rafi_mpi_mutex);
  if (rafi_mpi_exchange == nullptr) {
    return;
  }
  rafi_mpi_exchange->finalize();
  RafiExchange::set(nullptr);
  /* Not deleted: other static destructors may still look at it. */
}

DeviceInfo rafi_select_device(const vector<DeviceInfo> &devices)
{
  const RafiExchange *exchange = RafiExchange::get();
  const int local_rank = exchange ? exchange->local_rank() : 0;
  DeviceInfo info = devices[size_t(local_rank) % devices.size()];
  info.use_rafi = exchange != nullptr;
  info.rafi_rank = exchange ? exchange->rank() : 0;
  info.rafi_size = exchange ? exchange->size() : 1;
  fprintf(stderr,
          "rafi: rank %d of %d renders on %s\n",
          info.rafi_rank,
          info.rafi_size,
          info.description.c_str());
  return info;
}

CCL_NAMESPACE_END

#endif /* WITH_CYCLES_RAFI */
