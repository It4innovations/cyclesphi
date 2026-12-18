/* SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* cyclesphi rafi: ray exchange between MPI ranks through the rafi library
 * (https://github.com/ingowald/rafi, rafi::HostContext / rafi::DeviceInterface).
 *
 * One exchange thread per rank runs rounds in lock step with all other ranks. A round:
 *
 *   0. MPI_Allreduce of the state of all ranks (epoch, pending request, quit). Rays are only
 *      exchanged when every rank has begun the same epoch (render) and some rank has a request,
 *      so that all ranks agree on whether the round forwards rays.
 *   1. The pending request of this rank (the RafiRays of one intersection kernel of its
 *      integrator) is emitted into rafi's outgoing queue with DeviceInterface::emitOutgoing():
 *      every ray goes to each rank whose cells of the routing grid it crosses (the destination
 *      sort of rafi, paper Sec 3.2.1, does the rest).
 *   2. forwardRays(): the queries reach their destinations.
 *   3. The incoming queries are traced on this rank's GPU (Cycles' REMOTE ray generation
 *      programs), and the results are emitted back to the rank of each query.
 *   4. forwardRays(): the results reach the owners of the rays.
 *   5. The incoming results are written to the request's result array, linked per ray, and the
 *      render thread is woken up; it merges them (MERGE kernels) and goes on.
 */

#include "rafi_comm.h"

#include <mpi.h>
#if __has_include(<mpi-ext.h>)
#  include <mpi-ext.h>
#endif

#include <cassert>
#include <sstream>
#include <vector>

#include "rafi/implementation.h"

#include <cuda.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#if __has_include(<nvtx3/nvToolsExt.h>)
#  include <nvtx3/nvToolsExt.h>
#  define RAFI_CYCLES_NVTX 1
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <condition_variable>
#include <map>
#include <type_traits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace rafi_cycles {

/* --------------------------------------------------------------------
 * Messages.
 */

enum MsgKind {
  MSG_CLOSEST = 0,
  MSG_SHADOW = 1,
  MSG_CLOSEST_RESULT = 2,
  MSG_SHADOW_RESULT = 3,
};

constexpr int MSG_PAYLOAD_SIZE = 112;

/* The item type of rafi's queues: a query (RafiRay) or a result (RafiHit, RafiShadowResult). */
struct alignas(16) Msg {
  int kind;
  /* Rank that sent the message, index of the ray in the request of the owner rank. */
  int src;
  int idx;
  /* Read by rafi::DeviceInterface::getIncoming(). */
  int dbg;
  int payload[MSG_PAYLOAD_SIZE / 4];
};
static_assert(sizeof(Msg) == 128, "unexpected message size");

/* Layout of RafiRay (kernel/types.h), checked against sizeof(RafiRay) at runtime. */
struct RayView {
  float P[3];
  float tmin;
  float D[3];
  float tmax;
  float time;
  unsigned visibility;
  int self[4];
  int state;
  int max_hits;
  int flags;
  int pad[3];
};
static_assert(sizeof(RayView) == 80, "unexpected RafiRay layout");
constexpr int RAY_BLOCKED = 1; /* RAFI_RAY_BLOCKED */

/* Ray routing grid on the device. */
struct Grid {
  float lo[3];
  float hi[3];
  float cell[3];
  int res[3];
  const unsigned long long *masks;
  unsigned long long always;
  /* Large objects outside the grid: min xyz, max xyz, and the ranks of each. */
  const float *boxes;
  const unsigned long long *box_masks;
  int num_boxes;
  /* All ranks except this one: the walk stops when the mask has all of them. */
  unsigned long long others;
};

/* Does the ray segment [t0, t1] cross the box? */
__device__ inline bool ray_box(const RayView &ray, const float *box, float t0, float t1)
{
  for (int a = 0; a < 3; a++) {
    const float inv = 1.0f / ray.D[a];
    float ta = (box[a] - ray.P[a]) * inv;
    float tb = (box[3 + a] - ray.P[a]) * inv;
    if (ta > tb) {
      const float t = ta;
      ta = tb;
      tb = t;
    }
    /* NaN (zero direction with the origin on a slab plane) keeps the interval. */
    t0 = (ta > t0) ? ta : t0;
    t1 = (tb < t1) ? tb : t1;
    if (t0 > t1) {
      return false;
    }
  }
  return true;
}

#define RAFI_CYCLES_CUDA(call) \
  do { \
    const cudaError_t rafi_err_ = (call); \
    if (rafi_err_ != cudaSuccess) { \
      fprintf(stderr, \
              "rafi: CUDA error %s at %s:%d: %s\n", \
              cudaGetErrorName(rafi_err_), \
              __FILE__, \
              __LINE__, \
              #call); \
    } \
  } while (0)

/* NVTX ranges of the phases of a round, for nsys. */
struct NvtxRange {
  explicit NvtxRange(const char *name)
  {
#ifdef RAFI_CYCLES_NVTX
    nvtxRangePushA(name);
#else
    (void)name;
#endif
  }
  ~NvtxRange()
  {
#ifdef RAFI_CYCLES_NVTX
    nvtxRangePop();
#endif
  }
};

/* --------------------------------------------------------------------
 * Kernels.
 */

__device__ inline void copy_words(int *dst, const int *src, const int num_bytes)
{
  for (int i = 0; i < num_bytes / 4; i++) {
    dst[i] = src[i];
  }
}

/* Ranks whose cells the ray segment [tmin, tmax] crosses (3D DDA). */
__device__ unsigned long long route_grid(const Grid &grid, const RayView &ray, unsigned long long mask)
{
  float t0 = ray.tmin;
  float t1 = ray.tmax;
  for (int a = 0; a < 3; a++) {
    if (fabsf(ray.D[a]) < 1e-30f) {
      if (ray.P[a] < grid.lo[a] || ray.P[a] > grid.hi[a]) {
        return mask;
      }
    }
    else {
      const float inv = 1.0f / ray.D[a];
      float ta = (grid.lo[a] - ray.P[a]) * inv;
      float tb = (grid.hi[a] - ray.P[a]) * inv;
      if (ta > tb) {
        const float t = ta;
        ta = tb;
        tb = t;
      }
      t0 = fmaxf(t0, ta);
      t1 = fminf(t1, tb);
    }
  }
  if (!(t0 <= t1)) {
    return mask;
  }

  int c[3], step[3];
  float tnext[3], tdelta[3];
  for (int a = 0; a < 3; a++) {
    const float p = ray.P[a] + ray.D[a] * t0;
    c[a] = min(max(int((p - grid.lo[a]) / grid.cell[a]), 0), grid.res[a] - 1);
    if (ray.D[a] > 0.0f) {
      step[a] = 1;
      tnext[a] = (grid.lo[a] + float(c[a] + 1) * grid.cell[a] - ray.P[a]) / ray.D[a];
      tdelta[a] = grid.cell[a] / ray.D[a];
    }
    else if (ray.D[a] < 0.0f) {
      step[a] = -1;
      tnext[a] = (grid.lo[a] + float(c[a]) * grid.cell[a] - ray.P[a]) / ray.D[a];
      tdelta[a] = -grid.cell[a] / ray.D[a];
    }
    else {
      step[a] = 0;
      tnext[a] = INFINITY;
      tdelta[a] = INFINITY;
    }
  }

  const int max_steps = grid.res[0] + grid.res[1] + grid.res[2] + 3;
  for (int i = 0; i < max_steps; i++) {
    mask |= grid.masks[(size_t(c[2]) * grid.res[1] + c[1]) * grid.res[0] + c[0]];
    if ((mask & grid.others) == grid.others) {
      break;
    }
    int a = 0;
    if (tnext[1] < tnext[a]) {
      a = 1;
    }
    if (tnext[2] < tnext[a]) {
      a = 2;
    }
    if (tnext[a] > t1) {
      break;
    }
    c[a] += step[a];
    if (c[a] < 0 || c[a] >= grid.res[a]) {
      break;
    }
    tnext[a] += tdelta[a];
  }
  return mask;
}

/* Ranks whose part of the scene the ray segment [tmin, tmax] can hit: the large objects, then
 * the cells of the grid it crosses (3D DDA). */
__device__ unsigned long long route_ray(const Grid &grid, const RayView &ray)
{
  unsigned long long mask = grid.always;
  for (int i = 0; i < grid.num_boxes; i++) {
    if ((mask & grid.box_masks[i]) != grid.box_masks[i] &&
        ray_box(ray, grid.boxes + 6 * i, ray.tmin, ray.tmax))
    {
      mask |= grid.box_masks[i];
    }
  }
  if ((mask & grid.others) == grid.others) {
    return mask;
  }
  return route_grid(grid, ray, mask);
}

__global__ void emit_queries(rafi::DeviceInterface<Msg> queue,
                             const RayView *rays,
                             const int num_rays,
                             const int kind,
                             const int self,
                             const int num_ranks,
                             const bool use_grid,
                             const Grid grid,
                             unsigned long long *num_messages)
{
  const int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= num_rays) {
    return;
  }
  const RayView ray = rays[i];
  if (kind == MSG_SHADOW && (ray.flags & RAY_BLOCKED)) {
    /* Already blocked by the local part of the scene. */
    return;
  }

  const unsigned long long all = (num_ranks >= 64) ? ~0ull : ((1ull << num_ranks) - 1ull);
  unsigned long long mask = use_grid ? route_ray(grid, ray) : all;
  mask &= all & ~(1ull << self);
  if (mask == 0) {
    return;
  }

  Msg msg;
  msg.kind = kind;
  msg.src = self;
  msg.idx = i;
  msg.dbg = 0;
  copy_words(msg.payload, reinterpret_cast<const int *>(&ray), sizeof(RayView));
  int num = 0;
  while (mask) {
    const int dest = __ffsll((long long)mask) - 1;
    mask &= mask - 1;
    queue.emitOutgoing(msg, dest);
    num++;
  }
  atomicAdd(num_messages, (unsigned long long)num);
}

__global__ void gather_queries(const Msg *incoming,
                               const int num,
                               RayView *closest_rays,
                               int *closest_map,
                               RayView *shadow_rays,
                               int *shadow_map,
                               int *counters)
{
  const int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= num) {
    return;
  }
  const Msg &msg = incoming[i];
  if (msg.kind == MSG_CLOSEST) {
    const int k = atomicAdd(&counters[0], 1);
    copy_words(reinterpret_cast<int *>(&closest_rays[k]), msg.payload, sizeof(RayView));
    closest_map[k] = i;
  }
  else if (msg.kind == MSG_SHADOW) {
    const int k = atomicAdd(&counters[1], 1);
    copy_words(reinterpret_cast<int *>(&shadow_rays[k]), msg.payload, sizeof(RayView));
    shadow_map[k] = i;
  }
}

__global__ void emit_results(rafi::DeviceInterface<Msg> queue,
                             const Msg *incoming,
                             const int *map,
                             const char *results,
                             const int result_size,
                             const int num,
                             const int kind,
                             const int self)
{
  const int k = threadIdx.x + blockIdx.x * blockDim.x;
  if (k >= num) {
    return;
  }
  const Msg &query = incoming[map[k]];
  Msg msg;
  msg.kind = kind;
  msg.src = self;
  msg.idx = query.idx;
  msg.dbg = 0;
  copy_words(msg.payload,
             reinterpret_cast<const int *>(results + size_t(k) * result_size),
             result_size);
  queue.emitOutgoing(msg, query.src);
}

/* The result arrays of the requests of one round: [0] closest, [1] shadow. */
struct Delivery {
  char *results[2];
  int result_size[2];
  int *head[2];
  int *next[2];
};

__global__ void deliver_results(const Msg *incoming,
                                const int num,
                                const Delivery delivery,
                                int *counters)
{
  const int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= num) {
    return;
  }
  const Msg &msg = incoming[i];
  const int k = (msg.kind == MSG_SHADOW_RESULT) ? 1 : 0;
  if (delivery.results[k] == nullptr) {
    return;
  }
  const int j = atomicAdd(&counters[k], 1);
  const int result_size = delivery.result_size[k];
  copy_words(reinterpret_cast<int *>(delivery.results[k] + size_t(j) * result_size),
             msg.payload,
             result_size);
  delivery.next[k][j] = atomicExch(&delivery.head[k][msg.idx], j + 1);
}

static inline int num_blocks(const int num, const int block)
{
  return (num + block - 1) / block;
}

/* --------------------------------------------------------------------
 * Communicator.
 */

/* Node-local rank as the launcher reports it, before MPI is initialized (-1: unknown). */
static int launcher_local_rank()
{
  const char *names[] = {"OMPI_COMM_WORLD_LOCAL_RANK",
                         "MPI_LOCALRANKID",
                         "PMI_LOCAL_RANK",
                         "PMIX_LOCAL_RANK",
                         "MV2_COMM_WORLD_LOCAL_RANK",
                         "PALS_LOCAL_RANKID",
                         "SLURM_LOCALID"};
  for (const char *name : names) {
    const char *value = getenv(name);
    if (value && value[0]) {
      return atoi(value);
    }
  }
  return -1;
}

class CommMPI : public Comm {
 public:
  explicit CommMPI(const PayloadSizes &sizes) : sizes_(sizes) {}

  bool init()
  {
    if (sizes_.ray != int(sizeof(RayView)) || sizes_.closest_result > MSG_PAYLOAD_SIZE ||
        sizes_.shadow_result > MSG_PAYLOAD_SIZE || sizes_.closest_result % 4 ||
        sizes_.shadow_result % 4)
    {
      fprintf(stderr,
              "rafi: unexpected payload sizes (ray %d, results %d and %d)\n",
              sizes_.ray,
              sizes_.closest_result,
              sizes_.shadow_result);
      return false;
    }

    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) {
      /* A CUDA-aware MPI sets up its CUDA IPC (OpenMPI smcuda: ipc stream, IPC handles) during
       * MPI_Init on the current context. Without one it falls back to staging the device buffers
       * through host memory, which made every forwardRays() about 20x slower. So the GPU of this
       * rank (node-local rank modulo the GPUs, the same rule as rafi_select_device) is made
       * current first. */
      const int local = launcher_local_rank();
      int num_gpus = 0;
      if (local >= 0 && cudaGetDeviceCount(&num_gpus) == cudaSuccess && num_gpus > 0) {
        cudaSetDevice(local % num_gpus);
        cudaFree(nullptr);
      }
      int provided = 0;
      if (MPI_Init_thread(nullptr, nullptr, MPI_THREAD_MULTIPLE, &provided) != MPI_SUCCESS) {
        fprintf(stderr, "rafi: MPI_Init_thread failed\n");
        return false;
      }
      if (provided < MPI_THREAD_MULTIPLE) {
        fprintf(stderr,
                "rafi: warning: MPI provides thread level %d, not MPI_THREAD_MULTIPLE\n",
                provided);
      }
      owns_mpi_ = true;
    }
    MPI_Comm_dup(MPI_COMM_WORLD, &comm_exchange_);
    MPI_Comm_dup(MPI_COMM_WORLD, &comm_render_);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &size_);

    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank_, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &local_rank_);
    MPI_Comm_size(node, &local_size_);
    MPI_Comm_free(&node);

    if (size_ > 64) {
      fprintf(stderr, "rafi: at most 64 ranks are supported (routing masks), not %d\n", size_);
      return false;
    }

#if defined(MPIX_CUDA_AWARE_SUPPORT)
    if (size_ > 1 && !MPIX_Query_cuda_support()) {
      fprintf(stderr, "rafi: warning: the MPI library is not CUDA-aware, rafi needs it\n");
    }
#endif

    fprintf(stderr,
            "rafi: rank %d of %d (local rank %d of %d)\n",
            rank_,
            size_,
            local_rank_,
            local_size_);

    if (const char *env = getenv("CYCLES_RAFI_PROFILE_ROUNDS")) {
      long long first = -1, last = -1;
      if (sscanf(env, "%lld:%lld", &first, &last) == 2 && first >= 0 && last > first) {
        profile_first_ = first;
        profile_last_ = last;
      }
    }

    thread_ = std::thread([this]() { exchange_loop(); });
    return true;
  }

  ~CommMPI() override = default;

  int rank() const override
  {
    return rank_;
  }
  int size() const override
  {
    return size_;
  }
  int local_rank() const override
  {
    return local_rank_;
  }
  int local_size() const override
  {
    return local_size_;
  }

  void allreduce_sum(float *data, const size_t num) override
  {
    /* In chunks, MPI counts are int. */
    const size_t chunk = size_t(1) << 28;
    for (size_t offset = 0; offset < num; offset += chunk) {
      MPI_Allreduce(MPI_IN_PLACE,
                    data + offset,
                    int(std::min(chunk, num - offset)),
                    MPI_FLOAT,
                    MPI_SUM,
                    comm_render_);
    }
  }

  void broadcast(float *data, const size_t num, const int root) override
  {
    const size_t chunk = size_t(1) << 28;
    for (size_t offset = 0; offset < num; offset += chunk) {
      MPI_Bcast(
          data + offset, int(std::min(chunk, num - offset)), MPI_FLOAT, root, comm_render_);
    }
  }

  void allreduce_min_max(const uint64_t value, uint64_t *min_value, uint64_t *max_value) override
  {
    unsigned long long v = value, mn = 0, mx = 0;
    MPI_Allreduce(&v, &mn, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm_render_);
    MPI_Allreduce(&v, &mx, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm_render_);
    *min_value = mn;
    *max_value = mx;
  }

  void barrier() override
  {
    MPI_Barrier(comm_render_);
  }

  void set_device(const int cuda_ordinal, const int max_num_rays, TraceFunction trace) override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    device_ = cuda_ordinal;
    max_num_rays_ = max_num_rays;
    trace_ = std::move(trace);
  }

  void clear_device() override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    trace_ = nullptr;
    epoch_ready_ = false;
  }

  void begin_epoch() override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    epoch_++;
    epoch_ready_ = true;
    stats_ = Statistics();
  }

  void end_epoch() override
  {
    /* The paths of this rank are done. It keeps serving the other ranks until they are done
     * too: the reduction of the render buffers after this is a barrier, and the next epoch is
     * only active when all ranks have begun it. The statistics of the epoch are printed when the
     * device is unregistered (the ANARI device ends one render per frame). */
  }

  void set_routing(const float bounds_min[3],
                   const float bounds_max[3],
                   const int resolution[3],
                   const std::vector<uint64_t> &cell_masks,
                   const std::vector<float> &boxes,
                   const std::vector<uint64_t> &box_masks) override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (int a = 0; a < 3; a++) {
      grid_host_.lo[a] = bounds_min[a];
      grid_host_.hi[a] = bounds_max[a];
      grid_host_.res[a] = std::max(resolution[a], 1);
      grid_host_.cell[a] = std::max((bounds_max[a] - bounds_min[a]) / grid_host_.res[a],
                                    1e-20f);
    }
    /* The last entry is the mask of the ranks that every ray goes to. */
    grid_masks_host_.assign(cell_masks.begin(), cell_masks.end() - 1);
    grid_host_.always = cell_masks.back();
    grid_boxes_host_ = boxes;
    grid_box_masks_host_ = box_masks;
    grid_host_.num_boxes = int(box_masks.size());
    const unsigned long long all = (size_ >= 64) ? ~0ull : ((1ull << size_) - 1ull);
    grid_host_.others = all & ~(1ull << rank_);
    grid_dirty_ = true;
  }

  bool submit(const int slot,
              const bool shadow,
              void *rays,
              const int num_rays,
              void *results,
              int *head,
              int *next) override
  {
    if (slot < 0 || slot >= MAX_SLOTS) {
      return false;
    }
    if (size_ == 1 || num_rays <= 0) {
      if (num_rays > 0) {
        cudaMemset(head, 0, sizeof(int) * size_t(num_rays));
      }
      std::lock_guard<std::mutex> lock(mutex_);
      requests_[slot] = Request{true, true, shadow, rays, num_rays, results, head, next, true};
      return true;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    requests_[slot] = Request{true, false, shadow, rays, num_rays, results, head, next, true};
    return true;
  }

  int poll(const int slot) override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const Request &request = requests_[slot];
    if (!request.pending) {
      return -1;
    }
    if (!request.done) {
      return 0;
    }
    requests_[slot].pending = false;
    return request.ok ? 1 : -1;
  }

  bool wait(const int slot) override
  {
    std::unique_lock<std::mutex> lock(mutex_);
    Request &request = requests_[slot];
    if (!request.pending) {
      return false;
    }
    cond_.wait(lock, [&request]() { return request.done; });
    request.pending = false;
    return request.ok;
  }

  void print_statistics() override
  {
    const Statistics s = stats_;
    fprintf(stderr,
            "rafi: rank %d: sent %llu closest and %llu shadow rays as %llu queries "
            "(%.2f ranks per ray), traced %llu incoming queries; %llu rounds, %.2f s "
            "forwarding (emit %.2f, queries %.2f, results %.2f), %.2f s tracing incoming "
            "rays, %.2f s in state allreduce\n",
            rank_,
            (unsigned long long)s.num_closest,
            (unsigned long long)s.num_shadow,
            (unsigned long long)s.num_queries,
            (s.num_closest + s.num_shadow) ?
                double(s.num_queries) / double(s.num_closest + s.num_shadow) :
                0.0,
            (unsigned long long)s.num_incoming,
            (unsigned long long)s.num_rounds,
            s.forward_time,
            s.emit_time,
            s.forward_queries_time,
            s.forward_results_time,
            s.trace_time,
            s.wait_time);
  }

  void finalize() override
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      quit_ = true;
    }
    if (thread_.joinable()) {
      thread_.join();
    }
    MPI_Comm_free(&comm_exchange_);
    MPI_Comm_free(&comm_render_);
    if (owns_mpi_) {
      MPI_Finalize();
    }
  }

 private:
  struct Request {
    bool pending = false;
    bool done = false;
    bool shadow = false;
    void *rays = nullptr;
    int num_rays = 0;
    void *results = nullptr;
    int *head = nullptr;
    int *next = nullptr;
    bool ok = true;
  };

  struct Statistics {
    uint64_t num_closest = 0;
    uint64_t num_shadow = 0;
    uint64_t num_queries = 0;
    uint64_t num_incoming = 0;
    uint64_t num_rounds = 0;
    double forward_time = 0.0;
    double trace_time = 0.0;
    double emit_time = 0.0;
    double forward_queries_time = 0.0;
    double forward_results_time = 0.0;
    double wait_time = 0.0;
  };

  static double now()
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  template<typename T> static void reserve(T *&ptr, size_t &capacity, const size_t num)
  {
    if (num <= capacity) {
      return;
    }
    if (ptr) {
      RAFI_CYCLES_CUDA(cudaFree(ptr));
    }
    ptr = nullptr;
    RAFI_CYCLES_CUDA(cudaMalloc((void **)&ptr, sizeof(T) * num));
    capacity = num;
  }

  /* All buffers for `capacity` messages, collectively when a new epoch becomes active. */
  void prepare_epoch()
  {
    int max_rays = max_num_rays_;
    MPI_Allreduce(MPI_IN_PLACE, &max_rays, 1, MPI_INT, MPI_MAX, comm_exchange_);
    const size_t capacity = size_t(std::max(size_ - 1, 1)) * size_t(std::max(max_rays, 1));

    if (ctx_ == nullptr || ctx_device_ != device_) {
      delete ctx_;
      queue_capacity_ = 0;
      ctx_ = rafi::createContext<Msg>(comm_exchange_, device_);
      ctx_device_ = device_;
      /* All exchange work on one non-blocking stream: it never waits for the kernels of the
       * render thread on the same GPU (vendored rafi, extern/rafi). */
      if (stream_ == nullptr) {
        RAFI_CYCLES_CUDA(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        RAFI_CYCLES_CUDA(cudaMallocHost((void **)&host_, sizeof(unsigned long long) * 8));
      }
      ctx_->stream = stream_;
      ctx_->countRaysAcrossAllRanks = false;
    }
    if (capacity > queue_capacity_) {
      ctx_->resizeRayQueues(capacity);
      queue_capacity_ = capacity;
    }
    reserve(closest_rays_, closest_rays_capacity_, capacity);
    reserve(shadow_rays_, shadow_rays_capacity_, capacity);
    reserve(closest_map_, closest_map_capacity_, capacity);
    reserve(shadow_map_, shadow_map_capacity_, capacity);
    reserve(closest_results_, closest_results_capacity_, capacity * sizes_.closest_result);
    reserve(shadow_results_, shadow_results_capacity_, capacity * sizes_.shadow_result);
    reserve(counters_, counters_capacity_, 4);
    reserve(num_messages_, num_messages_capacity_, 1);

    if (grid_dirty_) {
      use_grid_ = !grid_masks_host_.empty();
      if (use_grid_) {
        reserve(grid_masks_, grid_masks_capacity_, grid_masks_host_.size());
        RAFI_CYCLES_CUDA(cudaMemcpy(grid_masks_,
                                    grid_masks_host_.data(),
                                    sizeof(uint64_t) * grid_masks_host_.size(),
                                    cudaMemcpyHostToDevice));
        if (!grid_box_masks_host_.empty()) {
          reserve(grid_boxes_, grid_boxes_capacity_, grid_boxes_host_.size());
          reserve(grid_box_masks_, grid_box_masks_capacity_, grid_box_masks_host_.size());
          RAFI_CYCLES_CUDA(cudaMemcpy(grid_boxes_,
                                      grid_boxes_host_.data(),
                                      sizeof(float) * grid_boxes_host_.size(),
                                      cudaMemcpyHostToDevice));
          RAFI_CYCLES_CUDA(cudaMemcpy(grid_box_masks_,
                                      grid_box_masks_host_.data(),
                                      sizeof(uint64_t) * grid_box_masks_host_.size(),
                                      cudaMemcpyHostToDevice));
        }
        grid_ = grid_host_;
        grid_.masks = grid_masks_;
        grid_.boxes = grid_boxes_;
        grid_.box_masks = grid_box_masks_;
      }
      grid_dirty_ = false;
    }
  }

  void exchange_loop()
  {
    int current_device = -1;
    int prepared_epoch = -1;

    while (true) {
      /* 0. State of all ranks. All requests of this rank that are waiting go into one round. */
      Request requests[MAX_SLOTS];
      int num_requests = 0;
      int state[4];
      {
        std::lock_guard<std::mutex> lock(mutex_);
        const bool ready = epoch_ready_ && trace_ && device_ >= 0;
        const int epoch = ready ? epoch_ : -1;
        bool want = false;
        if (ready) {
          for (int slot = 0; slot < MAX_SLOTS; slot++) {
            if (requests_[slot].pending && !requests_[slot].done) {
              requests[slot] = requests_[slot];
              num_requests++;
              want = true;
            }
          }
        }
        state[0] = epoch;
        state[1] = -epoch;
        state[2] = want ? -1 : 0;
        state[3] = quit_ ? 1 : 0;
      }
      const double t_state = now();
      MPI_Allreduce(MPI_IN_PLACE, state, 4, MPI_INT, MPI_MIN, comm_exchange_);
      stats_.wait_time += now() - t_state;
      if (state[3] == 1) {
        break;
      }
      const int min_epoch = state[0], max_epoch = -state[1];
      const bool active = min_epoch >= 0 && min_epoch == max_epoch;
      const bool any_request = state[2] < 0;
      if (!active || !any_request) {
        std::this_thread::sleep_for(std::chrono::microseconds(active ? 20 : 500));
        continue;
      }

      if (device_ != current_device) {
        RAFI_CYCLES_CUDA(cudaSetDevice(device_));
        current_device = device_;
      }
      if (min_epoch != prepared_epoch) {
        std::lock_guard<std::mutex> lock(mutex_);
        prepare_epoch();
        prepared_epoch = min_epoch;
      }

      if (profile_first_ >= 0 && int64_t(stats_.num_rounds) == profile_first_ && !profiling_) {
        cudaProfilerStart();
        profiling_ = true;
      }
      if (profiling_ && int64_t(stats_.num_rounds) >= profile_last_) {
        cudaProfilerStop();
        profiling_ = false;
        profile_first_ = -1;
      }
      const NvtxRange nvtx_round(num_requests == 0 ? "rafi round serve" :
                                 num_requests == 1 ? "rafi round, 1 request" :
                                                     "rafi round, 2 requests");

      const double t_round = now();
      bool ok = true;
      const int block = 256;

      /* 1. Queries of this rank into rafi's outgoing queue. The kind of a message tells a
       * closest from a shadow ray, so one round carries both requests. */
      if (num_requests > 0) {
        const NvtxRange nvtx("emit");
        RAFI_CYCLES_CUDA(
            cudaMemsetAsync(num_messages_, 0, sizeof(unsigned long long), stream_));
        for (const Request &request : requests) {
          if (!request.pending) {
            continue;
          }
          emit_queries<<<num_blocks(request.num_rays, block), block, 0, stream_>>>(
              ctx_->getDeviceInterface(),
              static_cast<const RayView *>(request.rays),
              request.num_rays,
              request.shadow ? MSG_SHADOW : MSG_CLOSEST,
              rank_,
              size_,
              use_grid_,
              grid_,
              num_messages_);
          (request.shadow ? stats_.num_shadow : stats_.num_closest) += request.num_rays;
        }
        RAFI_CYCLES_CUDA(cudaMemcpyAsync(
            host_, num_messages_, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream_));
        RAFI_CYCLES_CUDA(cudaStreamSynchronize(stream_));
        stats_.num_queries += host_[0];
      }

      /* 2. Queries to their destinations. */
      const double t_emitted = now();
      rafi::ForwardResult forward_queries;
      {
        const NvtxRange nvtx("forward queries");
        forward_queries = ctx_->forwardRays();
      }
      const int num_incoming = forward_queries.numRaysInIncomingQueueThisRank;
      const double t_traced = now();
      stats_.emit_time += t_emitted - t_round;
      stats_.forward_queries_time += t_traced - t_emitted;

      /* 3. Trace the incoming queries, results back into the outgoing queue. */
      if (num_incoming > 0) {
        const rafi::DeviceInterface<Msg> queue = ctx_->getDeviceInterface();
        const Msg *incoming = incoming_queue();
        const NvtxRange nvtx("trace incoming");
        RAFI_CYCLES_CUDA(cudaMemsetAsync(counters_, 0, sizeof(int) * 4, stream_));
        gather_queries<<<num_blocks(num_incoming, block), block, 0, stream_>>>(incoming,
                                                                     num_incoming,
                                                                     closest_rays_,
                                                                     closest_map_,
                                                                     shadow_rays_,
                                                                     shadow_map_,
                                                                     counters_);
        int *counts = reinterpret_cast<int *>(host_);
        RAFI_CYCLES_CUDA(cudaMemcpyAsync(
            counts, counters_, sizeof(int) * 4, cudaMemcpyDeviceToHost, stream_));
        RAFI_CYCLES_CUDA(cudaStreamSynchronize(stream_));
        const int num_closest_in = counts[0], num_shadow_in = counts[1];

        TraceFunction trace;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          trace = trace_;
        }
        if (num_closest_in > 0) {
          ok = ok && trace && trace(false, closest_rays_, closest_results_, num_closest_in);
          RAFI_CYCLES_CUDA(cudaSetDevice(device_));
          emit_results<<<num_blocks(num_closest_in, block), block, 0, stream_>>>(queue,
                                                                incoming,
                                                                closest_map_,
                                                                closest_results_,
                                                                sizes_.closest_result,
                                                                num_closest_in,
                                                                MSG_CLOSEST_RESULT,
                                                                rank_);
        }
        if (num_shadow_in > 0) {
          ok = ok && trace && trace(true, shadow_rays_, shadow_results_, num_shadow_in);
          RAFI_CYCLES_CUDA(cudaSetDevice(device_));
          emit_results<<<num_blocks(num_shadow_in, block), block, 0, stream_>>>(queue,
                                                                incoming,
                                                                shadow_map_,
                                                                shadow_results_,
                                                                sizes_.shadow_result,
                                                                num_shadow_in,
                                                                MSG_SHADOW_RESULT,
                                                                rank_);
        }
        stats_.num_incoming += num_incoming;
      }
      const double t_trace_done = now();

      /* 4. Results to the owners of the rays. */
      rafi::ForwardResult forward_results;
      {
        const NvtxRange nvtx("forward results");
        forward_results = ctx_->forwardRays();
      }
      stats_.forward_results_time += now() - t_trace_done;

      /* 5. Results into the requests of this rank, by their kind. */
      if (num_requests > 0) {
        const int num_results = forward_results.numRaysInIncomingQueueThisRank;
        const NvtxRange nvtx("deliver");
        Delivery delivery = {};
        for (const Request &request : requests) {
          if (!request.pending) {
            continue;
          }
          RAFI_CYCLES_CUDA(
              cudaMemsetAsync(request.head, 0, sizeof(int) * size_t(request.num_rays), stream_));
          const int k = request.shadow ? 1 : 0;
          delivery.results[k] = static_cast<char *>(request.results);
          delivery.result_size[k] = request.shadow ? sizes_.shadow_result : sizes_.closest_result;
          delivery.head[k] = request.head;
          delivery.next[k] = request.next;
        }
        if (num_results > 0) {
          RAFI_CYCLES_CUDA(cudaMemsetAsync(counters_, 0, sizeof(int) * 4, stream_));
          deliver_results<<<num_blocks(num_results, block), block, 0, stream_>>>(
              incoming_queue(), num_results, delivery, counters_);
        }
        RAFI_CYCLES_CUDA(cudaStreamSynchronize(stream_));
        {
          std::lock_guard<std::mutex> lock(mutex_);
          for (int slot = 0; slot < MAX_SLOTS; slot++) {
            if (requests[slot].pending) {
              requests_[slot].ok = ok;
              requests_[slot].done = true;
            }
          }
        }
        cond_.notify_all();
      }

      stats_.num_rounds++;
      stats_.trace_time += t_trace_done - t_traced;
      stats_.forward_time += (now() - t_round) - (t_trace_done - t_traced);
    }

    delete ctx_;
    ctx_ = nullptr;
    if (stream_) {
      cudaStreamDestroy(stream_);
      cudaFreeHost(host_);
      stream_ = nullptr;
      host_ = nullptr;
    }
  }

  /* Incoming queue of the rafi context: rafi::RafiImpl keeps it in pRaysIn (public member). */
  const Msg *incoming_queue() const
  {
    return static_cast<rafi::RafiImpl<Msg> *>(ctx_)->pRaysIn;
  }

  PayloadSizes sizes_;
  bool owns_mpi_ = false;
  MPI_Comm comm_exchange_ = MPI_COMM_NULL;
  MPI_Comm comm_render_ = MPI_COMM_NULL;
  int rank_ = 0, size_ = 1, local_rank_ = 0, local_size_ = 1;

  std::thread thread_;
  std::mutex mutex_;
  std::condition_variable cond_;
  /* Slot 0: the closest rays of this rank, slot 1: its shadow rays. */
  static constexpr int MAX_SLOTS = 2;
  Request requests_[MAX_SLOTS];
  bool quit_ = false;

  int device_ = -1;
  int max_num_rays_ = 0;
  TraceFunction trace_;
  int epoch_ = 0;
  bool epoch_ready_ = false;

  /* Exchange thread only. */
  rafi::HostContext<Msg> *ctx_ = nullptr;
  int ctx_device_ = -1;
  size_t queue_capacity_ = 0;
  RayView *closest_rays_ = nullptr, *shadow_rays_ = nullptr;
  size_t closest_rays_capacity_ = 0, shadow_rays_capacity_ = 0;
  int *closest_map_ = nullptr, *shadow_map_ = nullptr;
  size_t closest_map_capacity_ = 0, shadow_map_capacity_ = 0;
  char *closest_results_ = nullptr, *shadow_results_ = nullptr;
  size_t closest_results_capacity_ = 0, shadow_results_capacity_ = 0;
  int *counters_ = nullptr;
  size_t counters_capacity_ = 0;
  unsigned long long *num_messages_ = nullptr;
  size_t num_messages_capacity_ = 0;

  Grid grid_host_ = {};
  std::vector<uint64_t> grid_masks_host_;
  bool grid_dirty_ = false;
  bool use_grid_ = false;
  Grid grid_ = {};
  unsigned long long *grid_masks_ = nullptr;
  size_t grid_masks_capacity_ = 0;
  std::vector<float> grid_boxes_host_;
  std::vector<uint64_t> grid_box_masks_host_;
  float *grid_boxes_ = nullptr;
  size_t grid_boxes_capacity_ = 0;
  unsigned long long *grid_box_masks_ = nullptr;
  size_t grid_box_masks_capacity_ = 0;

  Statistics stats_;

  /* The stream of all exchange work and pinned host memory for the counters it reads back. */
  cudaStream_t stream_ = nullptr;
  unsigned long long *host_ = nullptr;

  /* CYCLES_RAFI_PROFILE_ROUNDS=first:last: cudaProfilerStart() at round `first` and
   * cudaProfilerStop() at round `last` of the first epoch that gets there, for
   * `nsys profile --capture-range=cudaProfilerApi`. */
  int64_t profile_first_ = -1, profile_last_ = -1;
  bool profiling_ = false;
};

/* --------------------------------------------------------------------
 * Sparse device memory.
 */

struct SparseRange {
  int device = 0;
  size_t size = 0;
  size_t granularity = 0;
  std::vector<CUmemGenericAllocationHandle> pages; /* 0: not mapped. */
  size_t mapped = 0;
};

static std::mutex sparse_mutex;
static std::map<uintptr_t, SparseRange> sparse_ranges;

/* The CUDA driver functions, fetched through the runtime: the Cycles binaries link cuew, which
 * defines the driver API names as function pointer variables, so calling them by name here
 * would call into cuew's data. */
struct DriverAPI {
  decltype(&cuDeviceGet) DeviceGet = nullptr;
  decltype(&cuDeviceGetAttribute) DeviceGetAttribute = nullptr;
  decltype(&cuMemGetAllocationGranularity) MemGetAllocationGranularity = nullptr;
  decltype(&cuMemAddressReserve) MemAddressReserve = nullptr;
  decltype(&cuMemAddressFree) MemAddressFree = nullptr;
  decltype(&cuMemCreate) MemCreate = nullptr;
  decltype(&cuMemRelease) MemRelease = nullptr;
  decltype(&cuMemMap) MemMap = nullptr;
  decltype(&cuMemUnmap) MemUnmap = nullptr;
  decltype(&cuMemSetAccess) MemSetAccess = nullptr;
  bool ok = false;
};

static const DriverAPI &driver_api()
{
  static const DriverAPI api = [] {
    DriverAPI a;
    auto get = [](const char *name, auto &fn) {
      void *ptr = nullptr;
      cudaDriverEntryPointQueryResult status;
      if (cudaGetDriverEntryPointByVersion(name, &ptr, 12000, cudaEnableDefault, &status) !=
              cudaSuccess ||
          status != cudaDriverEntryPointSuccess)
      {
        return false;
      }
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(ptr);
      return ptr != nullptr;
    };
    a.ok = get("cuDeviceGet", a.DeviceGet) && get("cuDeviceGetAttribute", a.DeviceGetAttribute) &&
           get("cuMemGetAllocationGranularity", a.MemGetAllocationGranularity) &&
           get("cuMemAddressReserve", a.MemAddressReserve) &&
           get("cuMemAddressFree", a.MemAddressFree) && get("cuMemCreate", a.MemCreate) &&
           get("cuMemRelease", a.MemRelease) && get("cuMemMap", a.MemMap) &&
           get("cuMemUnmap", a.MemUnmap) && get("cuMemSetAccess", a.MemSetAccess);
    return a;
  }();
  return api;
}

static CUmemAllocationProp sparse_prop(const int device)
{
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  return prop;
}

bool sparse_reserve(const int cuda_ordinal, const size_t size, void **ptr)
{
  *ptr = nullptr;
  const DriverAPI &api = driver_api();
  if (!api.ok) {
    return false;
  }
  CUdevice device;
  int supported = 0;
  if (api.DeviceGet(&device, cuda_ordinal) != CUDA_SUCCESS ||
      api.DeviceGetAttribute(
          &supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device) !=
          CUDA_SUCCESS ||
      !supported)
  {
    return false;
  }
  const CUmemAllocationProp prop = sparse_prop(cuda_ordinal);
  size_t granularity = 0;
  if (api.MemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) !=
          CUDA_SUCCESS ||
      granularity == 0)
  {
    return false;
  }
  SparseRange range;
  range.device = cuda_ordinal;
  range.granularity = granularity;
  range.size = (size + granularity - 1) / granularity * granularity;
  range.pages.assign(range.size / granularity, 0);
  CUdeviceptr address = 0;
  if (api.MemAddressReserve(&address, range.size, 0, 0, 0) != CUDA_SUCCESS) {
    return false;
  }
  const std::lock_guard<std::mutex> lock(sparse_mutex);
  sparse_ranges[uintptr_t(address)] = std::move(range);
  *ptr = reinterpret_cast<void *>(address);
  return true;
}

bool sparse_map(void *ptr, const size_t offset, const size_t size)
{
  const DriverAPI &api = driver_api();
  const std::lock_guard<std::mutex> lock(sparse_mutex);
  auto it = sparse_ranges.find(uintptr_t(ptr));
  if (it == sparse_ranges.end()) {
    return false;
  }
  SparseRange &range = it->second;
  if (size == 0) {
    return true;
  }
  const size_t first = offset / range.granularity;
  const size_t last = std::min((offset + size - 1) / range.granularity, range.pages.size() - 1);
  const CUmemAllocationProp prop = sparse_prop(range.device);
  CUmemAccessDesc access = {};
  access.location = prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  for (size_t page = first; page <= last; page++) {
    if (range.pages[page]) {
      continue;
    }
    const CUdeviceptr address = CUdeviceptr(uintptr_t(ptr)) + page * range.granularity;
    CUmemGenericAllocationHandle handle = 0;
    if (api.MemCreate(&handle, range.granularity, &prop, 0) != CUDA_SUCCESS) {
      return false;
    }
    if (api.MemMap(address, range.granularity, 0, handle, 0) != CUDA_SUCCESS) {
      api.MemRelease(handle);
      return false;
    }
    if (api.MemSetAccess(address, range.granularity, &access, 1) != CUDA_SUCCESS) {
      api.MemUnmap(address, range.granularity);
      api.MemRelease(handle);
      return false;
    }
    range.pages[page] = handle;
    range.mapped += range.granularity;
  }
  return true;
}

size_t sparse_mapped_size(const void *ptr)
{
  const std::lock_guard<std::mutex> lock(sparse_mutex);
  auto it = sparse_ranges.find(uintptr_t(ptr));
  return (it == sparse_ranges.end()) ? 0 : it->second.mapped;
}

void sparse_free(void *ptr)
{
  const DriverAPI &api = driver_api();
  const std::lock_guard<std::mutex> lock(sparse_mutex);
  auto it = sparse_ranges.find(uintptr_t(ptr));
  if (it == sparse_ranges.end()) {
    return;
  }
  SparseRange &range = it->second;
  for (size_t page = 0; page < range.pages.size(); page++) {
    if (range.pages[page]) {
      const CUdeviceptr address = CUdeviceptr(uintptr_t(ptr)) + page * range.granularity;
      api.MemUnmap(address, range.granularity);
      api.MemRelease(range.pages[page]);
    }
  }
  api.MemAddressFree(CUdeviceptr(uintptr_t(ptr)), range.size);
  sparse_ranges.erase(it);
}

Comm *Comm::create(const PayloadSizes &sizes)
{
  CommMPI *comm = new CommMPI(sizes);
  if (!comm->init()) {
    delete comm;
    return nullptr;
  }
  return comm;
}

}  // namespace rafi_cycles

RAFI_INSTANTIATE(rafi_cycles::Msg)
