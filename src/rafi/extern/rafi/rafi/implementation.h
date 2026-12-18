// SPDX-FileCopyrightText: Copyright (c) 2025 Ingo Wald. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cyclesphi: vendored from https://github.com/ingowald/rafi at commit
// 7a7bb9316b4d909f6d728d04e0b1c46bebbb4768 and patched (see docs/RAFI_MULTI_GPU.md, "Vendored
// rafi"). The patches keep the algorithm of forwardRays() (destination sort, counts with
// MPI_Alltoall, payload with MPI_Isend/MPI_Irecv, swap of the queues) and change only how it
// uses the GPU:
//
//   * The sort buffers (sorted keys and values, CUB temporary storage) and the per-rank offsets
//     are allocated once in resizeRayQueues() and reused, instead of cudaMalloc/cudaFree in every
//     forwardRays(). cudaFree synchronizes the whole device, so every call waited for all other
//     work on the GPU (the application's kernels on its own streams).
//   * All work runs on HostContext::stream; the only synchronizations are
//     cudaStreamSynchronize() on that stream (no cudaDeviceSynchronize()).
//   * The radix sort only sorts the bits a rank number needs (log2(size) instead of 32).
//   * The sorted arrays are swapped in instead of being copied back.
//   * Counts are read into pinned host memory.
//   * The MPI_Allreduce of the global ray count is skipped when
//     HostContext::countRaysAcrossAllRanks is false.

#pragma once

#include "rafi/rafi.h"
#include "rafi/cuda_check.h"
#include "rafi/mpi_check.h"
#include <cub/cub.cuh>

#include <cassert>
#include <vector>

namespace rafi {

  /*! helper class to set active GPU for the lifetime of this class,
      and restore it to what it was before upon destruction of this
      class */
  struct SetActiveGPU {
    inline SetActiveGPU(int gpuID)
    {
      RAFI_CUDA_CHECK(cudaGetDevice(&savedActiveDeviceID));
      if (savedActiveDeviceID != gpuID)
        RAFI_CUDA_CHECK(cudaSetDevice(gpuID));
    }
    inline ~SetActiveGPU()
    {
      int current = -1;
      cudaGetDevice(&current);
      if (current != savedActiveDeviceID)
        RAFI_CUDA_CALL_NOTHROW(SetDevice(savedActiveDeviceID));
    }
  private:
    int savedActiveDeviceID = -1;
  };

  inline int divRoundUp(int a, int b) { return (a+b-1)/b; }

  template<typename ray_t>
  struct RafiImpl : public HostContext<ray_t>
  {
    RafiImpl(MPI_Comm comm, int gpuID);
    ~RafiImpl() override;
    void resizeRayQueues(size_t maxRaysOnAnyRankAtAnyTime) override;
    void clearQueue() override {
      SetActiveGPU forDuration(gpuID);
      RAFI_CUDA_CALL(MemsetAsync(pNumOutgoing,0,sizeof(int),this->stream));
    }

    DeviceInterface<ray_t> getDeviceInterface() override;
    ForwardResult forwardRays() override;

    int       numIncoming  = 0;
    int      *pNumOutgoing = 0;
    ray_t    *pRaysIn      = 0;
    ray_t    *pRaysOut     = 0;
    unsigned *pDestRank    = 0;
    unsigned *pDestRayID   = 0;
    int       numReserved  = 0;
    int       const gpuID;
    using HostContext<ray_t>::mpi;

    /* cyclesphi: persistent buffers of forwardRays(). */
    unsigned *pKeysSorted   = 0;
    unsigned *pValuesSorted = 0;
    void     *pSortTemp     = 0;
    size_t    sortTempBytes = 0;
    int      *pBegin        = 0;
    int      *hBegin        = 0; /* pinned: numOutgoing, then mpi.size offsets */
    int       numSortBits   = 1;
  };

  template<typename ray_t>
  HostContext<ray_t> *createContext(MPI_Comm comm, int gpuID)
  {
    return new RafiImpl<ray_t>(comm, gpuID);
  }


  template<typename ray_t>
  RafiImpl<ray_t>::RafiImpl(MPI_Comm comm, int gpuID)
    : gpuID(gpuID)
  {
    mpi.comm = comm;
    MPI_Comm_rank(comm,&mpi.rank);
    MPI_Comm_size(comm,&mpi.size);

    SetActiveGPU forDuration(gpuID);
    RAFI_CUDA_CALL(Malloc((void**)&pNumOutgoing,sizeof(int)));
    RAFI_CUDA_CALL(Memset(pNumOutgoing,0,sizeof(int)));
    RAFI_CUDA_CALL(Malloc((void**)&pBegin,mpi.size*sizeof(int)));
    RAFI_CUDA_CALL(MallocHost((void**)&hBegin,(mpi.size+1)*sizeof(int)));
    numSortBits = 1;
    while ((1 << numSortBits) < mpi.size)
      numSortBits++;
  }

  template<typename ray_t>
  RafiImpl<ray_t>::~RafiImpl()
  {
    SetActiveGPU forDuration(gpuID);
    RAFI_CUDA_CALL_NOTHROW(Free(pNumOutgoing));
    RAFI_CUDA_CALL_NOTHROW(Free(pRaysIn));
    RAFI_CUDA_CALL_NOTHROW(Free(pRaysOut));
    RAFI_CUDA_CALL_NOTHROW(Free(pDestRank));
    RAFI_CUDA_CALL_NOTHROW(Free(pDestRayID));
    RAFI_CUDA_CALL_NOTHROW(Free(pKeysSorted));
    RAFI_CUDA_CALL_NOTHROW(Free(pValuesSorted));
    RAFI_CUDA_CALL_NOTHROW(Free(pSortTemp));
    RAFI_CUDA_CALL_NOTHROW(Free(pBegin));
    RAFI_CUDA_CALL_NOTHROW(FreeHost(hBegin));
  }

  template<typename ray_t>
  void RafiImpl<ray_t>::resizeRayQueues(size_t newSize)
  {
    SetActiveGPU forDuration(gpuID);
    RAFI_CUDA_CALL(StreamSynchronize(this->stream));

    RAFI_CUDA_CALL(Free(pRaysIn));
    pRaysIn = 0;
    RAFI_CUDA_CALL(Free(pRaysOut));
    pRaysOut = 0;
    RAFI_CUDA_CALL(Free(pDestRank));
    pDestRank = 0;
    RAFI_CUDA_CALL(Free(pDestRayID));
    pDestRayID = 0;
    RAFI_CUDA_CALL(Free(pKeysSorted));
    pKeysSorted = 0;
    RAFI_CUDA_CALL(Free(pValuesSorted));
    pValuesSorted = 0;
    RAFI_CUDA_CALL(Free(pSortTemp));
    pSortTemp = 0;

    numReserved = newSize;
    RAFI_CUDA_CALL(Malloc((void **)&pRaysIn,newSize*sizeof(*pRaysIn)));
    RAFI_CUDA_CALL(Malloc((void **)&pRaysOut,newSize*sizeof(*pRaysOut)));
    RAFI_CUDA_CALL(Malloc((void **)&pDestRank,newSize*sizeof(*pDestRank)));
    RAFI_CUDA_CALL(Malloc((void **)&pDestRayID,newSize*sizeof(*pDestRayID)));
    RAFI_CUDA_CALL(Malloc((void **)&pKeysSorted,newSize*sizeof(*pKeysSorted)));
    RAFI_CUDA_CALL(Malloc((void **)&pValuesSorted,newSize*sizeof(*pValuesSorted)));
    /* Temporary storage of the sort for the largest queue (it only grows with the size). */
    sortTempBytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr,
                                    sortTempBytes,
                                    pDestRank,
                                    pKeysSorted,
                                    pDestRayID,
                                    pValuesSorted,
                                    (int)newSize,
                                    0,
                                    numSortBits,
                                    this->stream);
    RAFI_CUDA_CALL(Malloc(&pSortTemp,sortTempBytes > 0 ? sortTempBytes : 16));
  }

  template<typename ray_t>
  DeviceInterface<ray_t> RafiImpl<ray_t>::getDeviceInterface()
  {
    DeviceInterface<ray_t> dd;
    dd.mpi.rank = mpi.rank;
    dd.mpi.size = mpi.size;

    dd.m_numIncoming = numIncoming;

    /*! pointer to atomic int for counting outgoing rays */
    dd.pNumOutgoing = pNumOutgoing;

    /*! max number of rays reserved for outgoing ray. asking for more
      is a error and will return null */
    dd.maxNumOutgoing = numReserved;

    dd.pDestRayID = pDestRayID;
    dd.pDestRank = pDestRank;
    dd.pRaysOut = pRaysOut;
    dd.pRaysIn = pRaysIn;

    return dd;
  }

  template<typename ray_t>
  __global__
  void rearrangeRays(ray_t *pRaysOut,
                     ray_t *pRaysIn,
                     unsigned *pDestRank,
                     unsigned *pDestRayID,
                     int numRays,
                     int rank)
  {
    int tid = threadIdx.x+blockIdx.x*blockDim.x;
    if (tid >= numRays) return;
    int rid = pDestRayID[tid];
    ray_t rayIn = pRaysIn[rid];
    pRaysOut[tid] = rayIn;
  }

  __global__
  inline void findBegin(int  *d_begin,
                        unsigned *pDestRank,
                        unsigned *pDestRayID,
                        int numRays)
  {
    int tid = threadIdx.x+blockIdx.x*blockDim.x;
    if (tid >= numRays) return;

    if (tid == 0 ||
        pDestRank[tid] != pDestRank[tid-1]) {
      d_begin[pDestRank[tid]] = tid;
    }
  }

  template<typename ray_t>
  ForwardResult RafiImpl<ray_t>::forwardRays()
  {
    SetActiveGPU forDuration(gpuID);
    cudaStream_t stream = this->stream;
    RAFI_CUDA_CALL(MemcpyAsync(hBegin+mpi.size,pNumOutgoing,sizeof(int),
                               cudaMemcpyDeviceToHost,stream));
    RAFI_CUDA_CALL(StreamSynchronize(stream));
    const int numOutgoing = hBegin[mpi.size];
    assert(numOutgoing <= numReserved);
    if (numOutgoing > 0) {
      size_t tempBytes = sortTempBytes;
      RAFI_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(pSortTemp,
                                                      tempBytes,
                                                      pDestRank,
                                                      pKeysSorted,
                                                      pDestRayID,
                                                      pValuesSorted,
                                                      numOutgoing,
                                                      0,
                                                      numSortBits,
                                                      stream));
      std::swap(pDestRank,pKeysSorted);
      std::swap(pDestRayID,pValuesSorted);
      // ------------------------------------------------------------------
      // re-arrange rays
      // ------------------------------------------------------------------
      {
        std::swap(pRaysOut,pRaysIn);
        int bs = 1024;
        int nb = divRoundUp(numOutgoing,bs);
        if (nb)
          rearrangeRays<<<nb,bs,0,stream>>>(pRaysOut,pRaysIn,pDestRank,pDestRayID,
                                            numOutgoing,mpi.rank);

      }
    }

    // ------------------------------------------------------------------
    // find where ray's offsets are, and use that to compute the
    // per-rank counts
    // ------------------------------------------------------------------
    std::vector<int> begin(mpi.size);
    {
      RAFI_CUDA_CALL(MemsetAsync((void *)pBegin, -1, mpi.size*sizeof(int), stream));
      int bs = 1024;
      int nb = divRoundUp(numOutgoing,bs);
      if (nb)
        findBegin<<<nb,bs,0,stream>>>(pBegin,pDestRank,pDestRayID,numOutgoing);
      RAFI_CUDA_CALL(MemcpyAsync(hBegin,pBegin,mpi.size*sizeof(int),
                                 cudaMemcpyDeviceToHost,stream));
      /* Also makes the rearranged rays visible to MPI. */
      RAFI_CUDA_CALL(StreamSynchronize(stream));
      for (int i=0;i<mpi.size;i++)
        begin[i] = hBegin[i];
    }
    std::vector<int> end(mpi.size);
    {
      int curEnd = numOutgoing;
      for (int i=mpi.size-1;i>=0;--i) {
        end[i] = curEnd;
        if (begin[i] != -1)
          curEnd = begin[i];
      }
    }
    {
      int curBegin = 0;
      for (int i=0;i<mpi.size;i++) {
        begin[i] = curBegin;
        curBegin = end[i];
      }
    }
    std::vector<int> count(mpi.size);
    for (int i=0;i<mpi.size;i++)
      count[i] = end[i] - begin[i];

    // ------------------------------------------------------------------
    // exchange ray counts
    // ------------------------------------------------------------------
    const std::vector<int> &numRaysWeAreSendingTo = count;
    std::vector<int> numRaysWeAreReceivingFrom(mpi.size);
    RAFI_MPI_CALL(Alltoall(numRaysWeAreSendingTo.data(),1,MPI_INT,
                           numRaysWeAreReceivingFrom.data(),1,MPI_INT,
                           mpi.comm));

    std::vector<MPI_Request> requests;
    ray_t *recvPtr = pRaysIn;
    for (int i=0;i<mpi.size;i++) {
      MPI_Request r;
      int count = numRaysWeAreReceivingFrom[i];
      if (count == 0) continue;
      RAFI_MPI_CALL(Irecv(recvPtr,count*sizeof(ray_t),
                          MPI_BYTE,i,0,mpi.comm,&r));
      requests.push_back(r);
      recvPtr += count;
    }
    numIncoming = recvPtr-pRaysIn;

    ray_t *sendPtr = pRaysOut;
    for (int i=0;i<mpi.size;i++) {
      MPI_Request r;
      int count = numRaysWeAreSendingTo[i];
      if (count == 0) continue;
      RAFI_MPI_CALL(Isend(sendPtr,count*sizeof(ray_t),
                          MPI_BYTE,i,0,mpi.comm,&r));
      requests.push_back(r);
      sendPtr += count;
    }
    assert(numOutgoing == sendPtr - pRaysOut);
    if (!requests.empty())
      RAFI_MPI_CALL(Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE));

    // ------------------------------------------------------------------
    // cleanup
    // ------------------------------------------------------------------
    RAFI_CUDA_CALL(MemsetAsync(pNumOutgoing,0,sizeof(int),stream));

    ForwardResult result;
    result.numRaysInIncomingQueueThisRank = 0;

    for (int i=0;i<mpi.size;i++)
      result.numRaysInIncomingQueueThisRank += numRaysWeAreReceivingFrom[i];
    result.numRaysAliveAcrossAllRanks = -1;
    if (this->countRaysAcrossAllRanks)
      RAFI_MPI_CALL(Allreduce(&result.numRaysInIncomingQueueThisRank,
                              &result.numRaysAliveAcrossAllRanks,
                              1,MPI_INT,MPI_SUM,mpi.comm));
    assert(this->numIncoming == result.numRaysInIncomingQueueThisRank);
    return result;
  }

}

#define RAFI_INSTANTIATE(MyRayT)                                        \
  template rafi::HostContext<MyRayT> *                                  \
  rafi::createContext<MyRayT>(MPI_Comm comm,                            \
                              int gpuID);
