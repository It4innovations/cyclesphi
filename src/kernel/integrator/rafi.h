/* SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* cyclesphi rafi: data-parallel rendering with ray forwarding between MPI ranks (one rank per
 * GPU), through the rafi library (https://github.com/ingowald/rafi).
 *
 * Every rank holds the acceleration structure of only a part of the scene (the shading data,
 * shaders, lights and textures stay complete on every rank, with global object and primitive
 * indices). A path is owned by the rank that renders it. The intersection kernels of the
 * wavefront integrator are split into four steps:
 *
 *   LOCAL   (owner rank)  trace the ray against the local part, keep the closest hit, and write
 *                         the ray (one RafiRay per path) for the other ranks.
 *   REMOTE  (other ranks) trace the incoming rays against their part of the scene, write a
 *                         RafiHit / RafiShadowResult per ray, which is sent back.
 *   MERGE   (owner rank)  merge the results of the other ranks: the closer hit wins, shadow ray
 *                         transparency is multiplied and the transparent hits are merged.
 *   FINISH  (owner rank)  the rest of the original intersection kernel: light intersection and
 *                         scheduling of the next kernel, on the merged result.
 *
 * Between LOCAL and MERGE the rays travel through rafi's queues (integrator/rafi_exchange.h,
 * rafi/rafi_mpi.cu): only to the ranks whose part of the scene the ray can hit. Shading then
 * continues on the owner rank, as in the single GPU integrator. */

#pragma once

#include "kernel/integrator/intersect_closest.h"
#include "kernel/integrator/intersect_shadow.h"
#ifndef __KERNEL_OPTIX__
#  include "kernel/integrator/shade_shadow.h"
#endif

CCL_NAMESPACE_BEGIN

/* --------------------------------------------------------------------
 * Objects split across the ranks (KernelIntegrator::rafi_proxy_base > 0).
 *
 * The KernelObject array holds only the objects resident on this rank: the objects of its part
 * of the scene and the objects resident on every rank (scene/object.cpp,
 * ObjectManager::rafi_update()). A closest hit on another rank's object comes with a
 * RafiObjectRecord; MERGE rebuilds the KernelObject from the template object of its geometry in
 * a proxy slot, two per path (rafi_proxy_base + 2 * path + parity, alternating, so that the
 * previous hit of the path stays valid while the next one is merged), and the path goes on with
 * the proxy object. Rays sent to other ranks carry the global object again. */

ccl_device_inline bool rafi_object_is_resident(KernelGlobals kg, const int object)
{
  return (kernel_data_fetch(object_rafi_resident, object >> 5) >> (object & 31)) & 1;
}

ccl_device_inline void rafi_record_write(KernelGlobals kg,
                                         ccl_global RafiObjectRecord *ccl_restrict record,
                                         const int object)
{
  const ccl_global KernelObject *kobject = &kernel_data_array(objects)[object];
  const float4 rows[3] = {kobject->tfm.x, kobject->tfm.y, kobject->tfm.z};
  for (int i = 0; i < 3; i++) {
    record->tfm[i * 4 + 0] = rows[i].x;
    record->tfm[i * 4 + 1] = rows[i].y;
    record->tfm[i * 4 + 2] = rows[i].z;
    record->tfm[i * 4 + 3] = rows[i].w;
  }
  record->random_number = kobject->random_number;
  record->cryptomatte_object = kobject->cryptomatte_object;
  record->pass_id = kobject->pass_id;
  record->alpha = kobject->alpha;
  record->color[0] = kobject->color[0];
  record->color[1] = kobject->color[1];
  record->color[2] = kobject->color[2];
  record->particle_index = kobject->particle_index;
  record->attribute_map_offset = kobject->attribute_map_offset;
  record->template_object = kernel_data_fetch(object_rafi_template, object);
}

/* Rebuild the KernelObject of a hit on an object that is not resident on this rank in a proxy
 * slot of the path `state`, and return the proxy object. */
ccl_device_inline int rafi_proxy_object_write(KernelGlobals kg,
                                              const int state,
                                              const int previous_object,
                                              const int object,
                                              const ccl_global RafiObjectRecord *ccl_restrict
                                                  record)
{
  const int base = kernel_data.integrator.rafi_proxy_base;
  const int parity = (previous_object == base + 2 * state) ? 1 : 0;
  const int proxy = base + 2 * state + parity;

  KernelObject kobject = kernel_data_fetch(objects, record->template_object);
  kobject.tfm.x = make_float4(record->tfm[0], record->tfm[1], record->tfm[2], record->tfm[3]);
  kobject.tfm.y = make_float4(record->tfm[4], record->tfm[5], record->tfm[6], record->tfm[7]);
  kobject.tfm.z = make_float4(record->tfm[8], record->tfm[9], record->tfm[10], record->tfm[11]);
  kobject.itfm = transform_inverse(kobject.tfm);
  kobject.random_number = record->random_number;
  kobject.cryptomatte_object = record->cryptomatte_object;
  kobject.pass_id = record->pass_id;
  kobject.alpha = record->alpha;
  kobject.color[0] = record->color[0];
  kobject.color[1] = record->color[1];
  kobject.color[2] = record->color[2];
  kobject.particle_index = record->particle_index;
  kobject.attribute_map_offset = record->attribute_map_offset;

  /* The objects and object_flag arrays have room for the proxy slots after the objects.
   * object_prim_offset is only read for emissive objects, which are resident. */
  ((ccl_global KernelObject *)kernel_data_array(objects))[proxy] = kobject;
  ((ccl_global uint *)kernel_data_array(object_flag))[proxy] = kernel_data_fetch(object_flag,
                                                                                  object);
  ((ccl_global int *)kernel_data_array(object_rafi_global))[proxy - base] = object;
  return proxy;
}

ccl_device_inline void rafi_ray_write(KernelGlobals kg,
                                      ccl_global RafiRay *ccl_restrict rafi_ray,
                                      const ccl_private Ray &ray,
                                      const uint visibility,
                                      const int state,
                                      const int max_hits)
{
  rafi_ray->P = ray.P;
  rafi_ray->tmin = ray.tmin;
  rafi_ray->D = ray.D;
  rafi_ray->tmax = ray.tmax;
  rafi_ray->time = ray.time;
  rafi_ray->visibility = visibility;
  rafi_ray->self_prim = ray.self.prim;
  rafi_ray->self_object = ray.self.object;
  rafi_ray->self_light_prim = ray.self.light_prim;
  rafi_ray->self_light_object = ray.self.light_object;
  /* Other ranks know the global objects only. */
  rafi_ray->self_object = object_rafi_global_index(kg, ray.self.object);
  rafi_ray->state = state;
  rafi_ray->max_hits = max_hits;
  rafi_ray->flags = 0;
}

ccl_device_inline void rafi_ray_read(const ccl_global RafiRay *ccl_restrict rafi_ray,
                                     ccl_private Ray *ccl_restrict ray)
{
  ray->P = rafi_ray->P;
  ray->D = rafi_ray->D;
  ray->tmin = rafi_ray->tmin;
  ray->tmax = rafi_ray->tmax;
  ray->time = rafi_ray->time;
#ifdef __RAY_DIFFERENTIALS__
  ray->dP = 0.0f;
  ray->dD = 0.0f;
#endif
  ray->self.prim = rafi_ray->self_prim;
  ray->self.object = rafi_ray->self_object;
  ray->self.light_prim = rafi_ray->self_light_prim;
  ray->self.light_object = rafi_ray->self_light_object;
}

ccl_device_inline void rafi_hit_write(ccl_global RafiHit *ccl_restrict hit,
                                      const ccl_private Intersection &isect,
                                      const bool is_hit,
                                      const float tmax)
{
  if (is_hit) {
    hit->t = isect.t;
    hit->u = isect.u;
    hit->v = isect.v;
    hit->prim = isect.prim;
    hit->object = isect.object;
    hit->type = isect.type;
  }
  else {
    hit->t = tmax;
    hit->u = 0.0f;
    hit->v = 0.0f;
    hit->prim = PRIM_NONE;
    hit->object = OBJECT_NONE;
    hit->type = PRIMITIVE_NONE;
  }
}

/* --------------------------------------------------------------------
 * Closest intersection.
 */

/* LOCAL: trace against the local part of the scene, store the closest hit in `best` and emit
 * the ray, shortened to that hit, for the other GPUs. */
ccl_device void integrator_rafi_intersect_closest_local(KernelGlobals kg,
                                                        IntegratorState state,
                                                        ccl_global RafiRay *ccl_restrict rafi_ray,
                                                        ccl_global RafiHit *ccl_restrict best)
{
  Ray ray ccl_optional_struct_init;
  integrator_intersect_closest_read_ray(kg, state, &ray);
  const uint visibility = path_state_ray_visibility(state);

  Intersection isect ccl_optional_struct_init;
  isect.object = OBJECT_NONE;
  isect.prim = PRIM_NONE;
  const bool hit = scene_intersect(kg, &ray, visibility, &isect);
  rafi_hit_write(best, isect, hit, ray.tmax);

  /* Only a closer hit can change the result on the other GPUs. */
  ray.tmax = best->t;
  rafi_ray_write(kg, rafi_ray, ray, visibility, state, 0);

  /* The path waits for the exchange; the render thread can run other kernels meanwhile. */
  integrator_path_next(
      state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST, DEVICE_KERNEL_INTEGRATOR_RAFI_PENDING_CLOSEST);
}

/* REMOTE: trace an incoming ray against the part of the scene on this GPU. */
ccl_device void integrator_rafi_intersect_closest_remote(
    KernelGlobals kg,
    const ccl_global RafiRay *ccl_restrict rafi_ray,
    ccl_global RafiClosestResult *ccl_restrict result)
{
  Ray ray ccl_optional_struct_init;
  rafi_ray_read(rafi_ray, &ray);

  Intersection isect ccl_optional_struct_init;
  isect.object = OBJECT_NONE;
  isect.prim = PRIM_NONE;
  const bool hit = scene_intersect(kg, &ray, rafi_ray->visibility, &isect);
  rafi_hit_write(&result->hit, isect, hit, ray.tmax);
  if (hit && kernel_data.integrator.rafi_proxy_base > 0) {
    rafi_record_write(kg, &result->record, isect.object);
  }
}

/* MERGE: the closer hit wins. Equal distances are decided by object and primitive, so that the
 * result does not depend on the order in which the results of the other ranks arrive. Returns
 * true when the remote hit is now the best one. */
ccl_device bool integrator_rafi_intersect_closest_merge(const ccl_global RafiHit *ccl_restrict
                                                            remote,
                                                        ccl_global RafiHit *ccl_restrict best)
{
  if (remote->prim == PRIM_NONE) {
    return false;
  }
  const bool closer = remote->t < best->t ||
                      (remote->t == best->t && best->prim != PRIM_NONE &&
                       (remote->object < best->object ||
                        (remote->object == best->object && remote->prim < best->prim)));
  if (closer) {
    *best = *remote;
  }
  return closer;
}

/* After MERGE: a hit on an object that is not resident on this rank continues with a proxy
 * object built from the record that came with it. */
ccl_device void integrator_rafi_intersect_closest_proxy(KernelGlobals kg,
                                                        const int state,
                                                        const ccl_global RafiClosestResult
                                                            *ccl_restrict winner,
                                                        ccl_global RafiHit *ccl_restrict best)
{
  if (winner == nullptr || kernel_data.integrator.rafi_proxy_base == 0 ||
      rafi_object_is_resident(kg, best->object))
  {
    return;
  }
  const int previous_object = INTEGRATOR_STATE(state, isect, object);
  best->object = rafi_proxy_object_write(
      kg, state, previous_object, best->object, &winner->record);
}

/* Back from the exchange: the path is queued for the intersection kernel again, whose FINISH
 * step moves it on. */
ccl_device_inline void integrator_rafi_closest_unpark(IntegratorState state)
{
  integrator_path_next(
      state, DEVICE_KERNEL_INTEGRATOR_RAFI_PENDING_CLOSEST, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);
}

ccl_device_inline void integrator_rafi_shadow_unpark(IntegratorShadowState state)
{
  integrator_shadow_path_next(
      state, DEVICE_KERNEL_INTEGRATOR_RAFI_PENDING_SHADOW, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
}

/* FINISH: is the original kernel, on the merged hit. */
ccl_device void integrator_rafi_intersect_closest_finish(KernelGlobals kg,
                                                         IntegratorState state,
                                                         ccl_global float *ccl_restrict
                                                             render_buffer,
                                                         const ccl_global RafiHit *ccl_restrict
                                                             best)
{
  integrator_intersect_closest<true>(kg, state, render_buffer, best);
}

/* --------------------------------------------------------------------
 * Shadow rays.
 */

/* Trace a shadow ray, recording transparent hits in the shadow state `state` (which is a proxy
 * state for incoming rays on the REMOTE side). Returns true for an opaque hit. */
ccl_device_inline bool rafi_trace_shadow(KernelGlobals kg,
                                         IntegratorShadowState state,
                                         const ccl_private Ray *ray,
                                         const uint visibility,
                                         const uint max_transparent_hits,
                                         ccl_private uint *num_hits,
                                         ccl_private float3 *throughput)
{
  *num_hits = 0;
  *throughput = one_float3();
#ifdef __TRANSPARENT_SHADOWS__
  if (kernel_data.integrator.transparent_shadows) {
    scene_intersect_shadow_all(kg, state, ray, visibility, max_transparent_hits, num_hits, throughput);
    return is_zero(*throughput);
  }
#endif
  (void)state;
  (void)max_transparent_hits;
  constexpr const uint opaque_mask = SHADOW_CATCHER_VISIBILITY_SHIFT(
                                         PATH_RAY_VISIBILITY_SHADOW_OPAQUE) |
                                     PATH_RAY_VISIBILITY_SHADOW_OPAQUE;
  return scene_intersect_shadow(kg, ray, visibility & opaque_mask);
}

/* LOCAL: trace the shadow ray against the local part (results go to the shadow state as in
 * integrator_intersect_shadow(), without sorting) and emit it for the other GPUs. */
ccl_device void integrator_rafi_intersect_shadow_local(KernelGlobals kg,
                                                       IntegratorShadowState state,
                                                       ccl_global RafiRay *ccl_restrict rafi_ray)
{
  Ray ray ccl_optional_struct_init;
  integrator_state_read_shadow_ray(state, &ray);
  integrator_state_read_shadow_ray_self(state, &ray);
  const uint visibility = integrate_intersect_shadow_visibility(state);
  const uint max_transparent_hits = integrate_shadow_max_transparent_hits(kg, state);

  rafi_ray_write(kg, rafi_ray, ray, visibility, state, max_transparent_hits);

  uint num_hits;
  float3 throughput;
  const bool opaque_hit = rafi_trace_shadow(
      kg, state, &ray, visibility, max_transparent_hits, &num_hits, &throughput);

  /* The shadow path waits for the exchange. */
  integrator_shadow_path_next(
      state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_RAFI_PENDING_SHADOW);

  if (opaque_hit) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = 0;
    rafi_ray->flags = RAFI_RAY_BLOCKED;
    return;
  }
  if (!isequal(throughput, one_float3())) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) *= throughput;
  }
  INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = num_hits;
}

/* REMOTE: trace an incoming shadow ray. `proxy_state` is a shadow state slot of this GPU that is
 * not used by its own paths, only its shadow_isect array is written. */
ccl_device void integrator_rafi_intersect_shadow_remote(
    KernelGlobals kg,
    IntegratorShadowState proxy_state,
    const ccl_global RafiRay *ccl_restrict rafi_ray,
    ccl_global RafiShadowResult *ccl_restrict result)
{
  if (rafi_ray->flags & RAFI_RAY_BLOCKED) {
    result->num_hits = -1;
    return;
  }

  Ray ray ccl_optional_struct_init;
  rafi_ray_read(rafi_ray, &ray);

  uint num_hits;
  float3 throughput;
  const bool opaque_hit = rafi_trace_shadow(
      kg, proxy_state, &ray, rafi_ray->visibility, rafi_ray->max_hits, &num_hits, &throughput);

  if (opaque_hit) {
    result->num_hits = -1;
    return;
  }

  result->num_hits = num_hits;
  result->throughput[0] = throughput.x;
  result->throughput[1] = throughput.y;
  result->throughput[2] = throughput.z;

  const uint num_recorded_hits = min(num_hits, (uint)INTEGRATOR_SHADOW_ISECT_SIZE);
  for (uint i = 0; i < num_recorded_hits; i++) {
    Intersection isect ccl_optional_struct_init;
    integrator_state_read_shadow_isect(proxy_state, &isect, i);
    rafi_hit_write(&result->hits[i], isect, true, 0.0f);
  }
}

/* The MERGE and FINISH kernels of shadow rays are regular GPU kernels, they need the hit count
 * packing of the shadow shading kernel. */
#ifndef __KERNEL_OPTIX__

/* MERGE: an opaque hit on any GPU blocks the ray; otherwise the transparency of the hits is
 * multiplied and the transparent hits are merged, keeping the closest
 * INTEGRATOR_SHADOW_ISECT_SIZE of them. The total hit count stays exact, so that the shadow
 * shading kernel traces the ray again past the recorded hits when there are more. */
ccl_device void integrator_rafi_intersect_shadow_merge(KernelGlobals kg,
                                                       ccl_global RafiRay *ccl_restrict rafi_ray,
                                                       const ccl_global RafiShadowResult
                                                           *ccl_restrict result)
{
  if (rafi_ray->flags & RAFI_RAY_BLOCKED) {
    return;
  }
  if (result->num_hits < 0) {
    rafi_ray->flags |= RAFI_RAY_BLOCKED;
    return;
  }

  const IntegratorShadowState state = rafi_ray->state;

  const float3 throughput = make_float3(
      result->throughput[0], result->throughput[1], result->throughput[2]);
  if (!isequal(throughput, one_float3())) {
    INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) *= throughput;
  }

  const uint num_remote_hits = (uint)result->num_hits;
  if (num_remote_hits == 0) {
    return;
  }

  const uint num_local_hits = shadow_num_hits_get(
      INTEGRATOR_STATE(state, shadow_path, packed_num_hits));
  const uint num_local_recorded = min(num_local_hits, (uint)INTEGRATOR_SHADOW_ISECT_SIZE);
  const uint num_remote_recorded = min(num_remote_hits, (uint)INTEGRATOR_SHADOW_ISECT_SIZE);

  Intersection hits[2 * INTEGRATOR_SHADOW_ISECT_SIZE_GPU];
  uint num = 0;
  for (uint i = 0; i < num_local_recorded; i++) {
    integrator_state_read_shadow_isect(state, &hits[num++], i);
  }
  uint num_duplicates = 0;
  for (uint i = 0; i < num_remote_recorded; i++) {
    const ccl_global RafiHit &h = result->hits[i];
    /* An object that is on several GPUs (replicated) is hit on each of them: count it once. */
    bool duplicate = false;
    for (uint j = 0; j < num_local_recorded; j++) {
      if (hits[j].object == h.object && hits[j].prim == h.prim) {
        duplicate = true;
      }
    }
    if (duplicate) {
      num_duplicates++;
      continue;
    }
    Intersection &isect = hits[num++];
    isect.t = h.t;
    isect.u = h.u;
    isect.v = h.v;
    isect.prim = h.prim;
    isect.object = h.object;
    isect.type = h.type;
  }

  const uint num_total_hits = num_local_hits + num_remote_hits - num_duplicates;
  if (num_total_hits > (uint)rafi_ray->max_hits) {
    /* More transparent hits than allowed: all light is blocked, as in the BVH filter. */
    rafi_ray->flags |= RAFI_RAY_BLOCKED;
    return;
  }

  /* Selection sort of the closest hits. */
  const uint num_recorded = min(num, (uint)INTEGRATOR_SHADOW_ISECT_SIZE);
  for (uint i = 0; i < num_recorded; i++) {
    uint closest = i;
    for (uint j = i + 1; j < num; j++) {
      if (hits[j].t < hits[closest].t) {
        closest = j;
      }
    }
    if (closest != i) {
      const Intersection tmp = hits[i];
      hits[i] = hits[closest];
      hits[closest] = tmp;
    }
    integrator_state_write_shadow_isect(state, &hits[i], i);
  }

  INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = shadow_num_hits_pack(
      min(num_total_hits, (uint)SHADOW_HIT_COUNT_MASK_GPU), 0, false);
}

/* FINISH: as integrator_intersect_shadow(), on the merged result. */
ccl_device void integrator_rafi_intersect_shadow_finish(KernelGlobals kg,
                                                        IntegratorShadowState state,
                                                        const ccl_global RafiRay *ccl_restrict
                                                            rafi_ray)
{
  if (rafi_ray->flags & RAFI_RAY_BLOCKED) {
    /* Hit an opaque surface on some GPU, shadow path ends here. */
    integrator_shadow_path_terminate(state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
    return;
  }

#ifdef __TRANSPARENT_SHADOWS__
  if (kernel_data.integrator.transparent_shadows) {
    const uint num_recorded_hits = min(
        shadow_num_hits_get(INTEGRATOR_STATE(state, shadow_path, packed_num_hits)),
        (uint)INTEGRATOR_SHADOW_ISECT_SIZE);
    if (num_recorded_hits > 1) {
      sort_shadow_intersections(state, num_recorded_hits);
    }
  }
#endif

  integrator_shadow_path_next(
      state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
}

#endif /* !__KERNEL_OPTIX__ */

CCL_NAMESPACE_END
