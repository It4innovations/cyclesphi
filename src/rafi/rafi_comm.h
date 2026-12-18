/* SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* cyclesphi rafi: the MPI and CUDA side of data-parallel rendering (rafi_mpi.cu), behind a plain
 * C++ interface, so that the Cycles code does not include MPI, CUDA runtime or rafi headers and
 * rafi_mpi.cu does not include Cycles headers.
 *
 * Model: one MPI rank per GPU. Every rank renders the image rows y % size == rank and owns
 * those paths. The intersection queries of a path are forwarded through rafi's ray queues
 * (rafi::HostContext::forwardRays()) to the ranks whose part of the scene the ray can hit, which
 * trace them and send the results back through the same queues. */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace rafi_cycles {

/* Sizes of the Cycles structures carried by the messages (kernel/types.h). */
struct PayloadSizes {
  int ray = 0;            /* RafiRay */
  int closest_result = 0; /* RafiHit */
  int shadow_result = 0;  /* RafiShadowResult */
};

class Comm {
 public:
  /* Trace `num` rays (RafiRay items at `rays`, device memory of this rank's GPU), writing
   * RafiHit (closest) or RafiShadowResult (shadow) items to `results`. Called from the exchange
   * thread. */
  using TraceFunction =
      std::function<bool(bool shadow, void *rays, void *results, int num)>;

  virtual ~Comm() = default;

  /* Initialize MPI (MPI_THREAD_MULTIPLE) unless already initialized, and start the exchange
   * thread. Returns nullptr when MPI cannot be initialized. */
  static Comm *create(const PayloadSizes &sizes);

  virtual int rank() const = 0;
  virtual int size() const = 0;
  /* Rank and number of ranks on this node. */
  virtual int local_rank() const = 0;
  virtual int local_size() const = 0;

  /* Collectives of the render thread, on a communicator of their own. */
  virtual void allreduce_sum(float *data, size_t num) = 0;
  virtual void broadcast(float *data, size_t num, int root) = 0;
  virtual void allreduce_min_max(uint64_t value, uint64_t *min_value, uint64_t *max_value) = 0;
  virtual void barrier() = 0;

  /* The GPU of this rank (CUDA runtime ordinal), the largest number of rays it forwards at once,
   * and the function tracing incoming rays on it. */
  virtual void set_device(int cuda_ordinal, int max_num_rays, TraceFunction trace) = 0;
  virtual void clear_device() = 0;

  /* A render of all ranks: rays are exchanged only while every rank has begun the same epoch,
   * end_epoch() is called by every rank when its paths are done (it keeps serving the others). */
  virtual void begin_epoch() = 0;
  virtual void end_epoch() = 0;

  /* Ray routing: a grid over the scene bounds, a bit mask of the ranks per cell (bit r: rank r
   * owns geometry in the cell). Without it every ray goes to every other rank. */
  virtual void set_routing(const float bounds_min[3],
                           const float bounds_max[3],
                           const int resolution[3],
                           const std::vector<uint64_t> &cell_masks,
                           const std::vector<float> &boxes,
                           const std::vector<uint64_t> &box_masks) = 0;

  /* From the render thread, not blocking: forward `num_rays` rays (RafiRay at `rays`) to the
   * ranks whose part of the scene they can hit, and receive their results: `results` gets one
   * item per incoming result, `head[ray]` and `next[result]` link the results of each ray
   * (index + 1, 0 ends). `slot` 0 is for closest, 1 for shadow rays; the requests of both slots
   * that are waiting go through the exchange in the same round. */
  virtual bool submit(int slot,
                      bool shadow,
                      void *rays,
                      int num_rays,
                      void *results,
                      int *head,
                      int *next) = 0;
  /* 1: the results of the slot's request are there, 0: not yet, -1: failed or no request. */
  virtual int poll(int slot) = 0;
  /* Blocking: wait for the slot's request. */
  virtual bool wait(int slot) = 0;

  /* Statistics of this rank. */
  virtual void print_statistics() = 0;

  /* Stop the exchange thread when all ranks have called it, then MPI_Finalize. */
  virtual void finalize() = 0;
};

/* Sparse device memory (CUDA virtual memory management): an address range of `size` bytes is
 * reserved on the current device (`cuda_ordinal`), and physical memory is mapped only to the
 * parts of it that are used on this rank (sparse_map(), in pages of the allocation
 * granularity, typically 2 MiB). Used for the object arrays when the objects are split across
 * the ranks: every rank maps the objects resident on it. Returns false when the device does not
 * support it. */
bool sparse_reserve(int cuda_ordinal, size_t size, void **ptr);
/* Map the pages covering [offset, offset + size) that are not mapped yet. */
bool sparse_map(void *ptr, size_t offset, size_t size);
/* Bytes of physical memory mapped to the range. */
size_t sparse_mapped_size(const void *ptr);
void sparse_free(void *ptr);

}  // namespace rafi_cycles
