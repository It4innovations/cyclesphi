/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>

#include "bvh/bvh.h"

#include "device/device.h"

#include "integrator/rafi_exchange.h"

#include "scene/attribute.h"
#include "scene/camera.h"
#include "scene/geometry.h"
#include "scene/hair.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/osl.h"
#include "scene/pointcloud.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_nodes.h"
#include "scene/stats.h"
#include "scene/volume.h"

#include "subd/split.h"

#ifdef WITH_OSL
#  include "kernel/osl/globals.h"
#endif

#include "util/log.h"
#include "util/progress.h"
#include "util/task.h"
#include "util/tbb.h"

CCL_NAMESPACE_BEGIN

/* Geometry */

NODE_ABSTRACT_DEFINE(Geometry)
{
  NodeType *type = NodeType::add("geometry_base", nullptr);

  SOCKET_UINT(motion_steps, "Motion Steps", 0);
  SOCKET_BOOLEAN(use_motion_blur, "Use Motion Blur", false);
  SOCKET_NODE_ARRAY(used_shaders, "Shaders", Shader::get_node_type());

  return type;
}

Geometry::Geometry(const NodeType *node_type, const Type type)
    : Node(node_type), geometry_type(type), attributes(this, ATTR_PRIM_GEOMETRY)
{
  need_update_rebuild = false;
  need_update_bvh_for_offset = false;

  transform_applied = false;
  transform_negative_scaled = false;
  transform_normal = transform_identity();
  bounds = BoundBox::empty;

  has_volume = false;
  has_surface_bssrdf = false;

  attr_map_offset = 0;
  prim_offset = 0;
}

Geometry::~Geometry()
{
  dereference_all_used_nodes();
}

void Geometry::clear(bool preserve_shaders)
{
  if (!preserve_shaders) {
    used_shaders.clear();
  }

  transform_applied = false;
  transform_negative_scaled = false;
  transform_normal = transform_identity();
  tag_modified();
}

const packed_float3 *Geometry::get_position() const
{
  const Attribute *attr = attributes.find(ATTR_STD_POSITION);
  return attr ? attr->data<packed_float3>() : nullptr;
}

packed_float3 *Geometry::get_position_for_write()
{
  Attribute *attr = attributes.add(ATTR_STD_POSITION);
  attr->modified = true;
  tag_modified();
  return attr->data_for_write<packed_float3>();
}

void Geometry::tag_position_modified()
{
  Attribute *attr = attributes.add(ATTR_STD_POSITION);
  attr->modified = true;
  tag_modified();
}

bool Geometry::position_is_modified() const
{
  Attribute *attr = attributes.find(ATTR_STD_POSITION);
  return (attr) ? attr->modified : false;
}

const float *Geometry::get_radius() const
{
  const Attribute *attr = attributes.find(ATTR_STD_RADIUS);
  return attr ? attr->data<float>() : nullptr;
}

float *Geometry::get_radius_for_write()
{
  Attribute *attr = attributes.add(ATTR_STD_RADIUS);
  attr->modified = true;
  tag_modified();
  return attr->data_for_write<float>();
}

void Geometry::tag_radius_modified()
{
  Attribute *attr = attributes.add(ATTR_STD_RADIUS);
  attr->modified = true;
  tag_modified();
}

bool Geometry::radius_is_modified() const
{
  Attribute *attr = attributes.find(ATTR_STD_RADIUS);
  return (attr) ? attr->modified : false;
}

float Geometry::motion_time(const int step) const
{
  return (motion_steps > 1) ? 2.0f * step / (motion_steps - 1) - 1.0f : 0.0f;
}

int Geometry::motion_step(const float time) const
{
  if (motion_steps > 1) {
    int attr_step = 0;

    for (int step = 0; step < motion_steps; step++) {
      const float step_time = motion_time(step);
      if (step_time == time) {
        return attr_step;
      }

      /* Center step is stored in a separate attribute. */
      if (step != motion_steps / 2) {
        attr_step++;
      }
    }
  }

  return -1;
}

bool Geometry::need_build_bvh(BVHLayout layout) const
{
  return is_instanced() || layout == BVH_LAYOUT_OPTIX || layout == BVH_LAYOUT_MULTI_OPTIX ||
         layout == BVH_LAYOUT_METAL || layout == BVH_LAYOUT_MULTI_OPTIX_EMBREE ||
         layout == BVH_LAYOUT_MULTI_METAL || layout == BVH_LAYOUT_MULTI_METAL_EMBREE ||
         layout == BVH_LAYOUT_HIPRT || layout == BVH_LAYOUT_MULTI_HIPRT ||
         layout == BVH_LAYOUT_MULTI_HIPRT_EMBREE || layout == BVH_LAYOUT_EMBREEGPU ||
         layout == BVH_LAYOUT_MULTI_EMBREEGPU || layout == BVH_LAYOUT_MULTI_EMBREEGPU_EMBREE;
}

bool Geometry::is_instanced() const
{
  /* Currently we treat subsurface objects as instanced.
   *
   * While it might be not very optimal for ray traversal, it avoids having
   * duplicated BVH in the memory, saving quite some space.
   */
  return !transform_applied || has_surface_bssrdf;
}

bool Geometry::has_true_displacement() const
{
  for (Node *node : used_shaders) {
    Shader *shader = static_cast<Shader *>(node);
    if (shader->has_displacement && shader->get_displacement_method() != DISPLACE_BUMP) {
      return true;
    }
  }

  return false;
}

bool Geometry::has_motion_blur() const
{
  if (!use_motion_blur) {
    return false;
  }
  const Attribute *attr_P = attributes.find(ATTR_STD_POSITION);
  return attr_P && attr_P->has_motion();
}

void Geometry::tag_update(Scene *scene, bool rebuild)
{
  if (rebuild) {
    need_update_rebuild = true;
    scene->light_manager->tag_update(scene, LightManager::MESH_NEED_REBUILD);
  }
  else {
    for (Node *node : used_shaders) {
      Shader *shader = static_cast<Shader *>(node);
      if (shader->emission_sampling != EMISSION_SAMPLING_NONE) {
        scene->light_manager->tag_update(scene, LightManager::EMISSIVE_MESH_MODIFIED);
        break;
      }
    }
  }

  scene->geometry_manager->tag_update(scene, GeometryManager::GEOMETRY_MODIFIED);
}

/* Geometry Manager */

GeometryManager::GeometryManager()
{
  update_flags = UPDATE_ALL;
  need_flags_update = true;
}

GeometryManager::~GeometryManager() = default;

void GeometryManager::update_interactive_motion(Scene *scene)
{
  bool update = false;

  parallel_for(blocked_range<size_t>(0, scene->geometry.size(), 32),
               [&](const blocked_range<size_t> &r) {
                 for (size_t i = r.begin(); i != r.end(); i++) {
                   Geometry *geom = scene->geometry[i];

                   Attribute *attr_P = geom->attributes.find(ATTR_STD_POSITION);
                   if (attr_P == nullptr || !attr_P->has_motion()) {
                     continue;
                   }

                   /* Compares pointers in case center and prev are implicitly shared. */
                   const void *center = attr_P->data();
                   const void *prev = attr_P->data(1);
                   if (center == prev ||
                       std::memcmp(center, prev, attr_P->data_sizeof() * attr_P->size) == 0) {
                     continue;
                   }

                   if (geom->is_mesh()) {
                     static_cast<Mesh *>(geom)->copy_center_to_motion_step(0);
                   }
                   else if (geom->is_hair()) {
                     static_cast<Hair *>(geom)->copy_center_to_motion_step(0);
                   }
                   else if (geom->is_pointcloud()) {
                     static_cast<PointCloud *>(geom)->copy_center_to_motion_step(0);
                   }
                   attr_P->modified = update = true;
                 }
               });

  if (update) {
    tag_update(scene, TRANSFORM_MODIFIED);
  }
}

void GeometryManager::update_osl_globals(Device *device, Scene *scene)
{
#ifdef WITH_OSL
  OSLGlobals *og = device->get_cpu_osl_memory();
  if (og == nullptr) {
    /* Can happen when rendering with multiple GPUs, but no CPU (in which case the name maps filled
     * below are not used anyway) */
    return;
  }

  og->object_name_map.clear();
  og->object_names.clear();

  for (size_t i = 0; i < scene->objects.size(); i++) {
    /* set object name to object index map */
    Object *object = scene->objects[i];
    og->object_name_map[object->name] = i;
    og->object_names.push_back(object->name);
  }
#else
  (void)device;
  (void)scene;
#endif
}

static void update_device_flags_attribute(uint32_t &device_update_flags,
                                          const AttributeSet &attributes)
{
  for (const Attribute &attr : attributes.attributes) {
    if (!attr.modified) {
      continue;
    }

    const AttrKernelDataType kernel_type = Attribute::kernel_type(attr);

    switch (kernel_type) {
      case AttrKernelDataType::FLOAT: {
        device_update_flags |= ATTR_FLOAT_MODIFIED;
        break;
      }
      case AttrKernelDataType::FLOAT2: {
        device_update_flags |= ATTR_FLOAT2_MODIFIED;
        break;
      }
      case AttrKernelDataType::FLOAT3: {
        device_update_flags |= ATTR_FLOAT3_MODIFIED;
        break;
      }
      case AttrKernelDataType::FLOAT4: {
        device_update_flags |= ATTR_FLOAT4_MODIFIED;
        break;
      }
      case AttrKernelDataType::UCHAR4: {
        device_update_flags |= ATTR_UCHAR4_MODIFIED;
        break;
      }
      case AttrKernelDataType::NORMAL: {
        device_update_flags |= ATTR_NORMAL_MODIFIED;
        break;
      }
      case AttrKernelDataType::QUATERNION: {
        device_update_flags |= ATTR_QUATERNION_MODIFIED;
        break;
      }
      case AttrKernelDataType::SPHERICAL_HARMONICS_REST: {
        device_update_flags |= ATTR_SPHERICAL_HARMONICS_REST_MODIFIED;
        break;
      }
      case AttrKernelDataType::NUM: {
        break;
      }
    }
  }
}

static void update_attribute_realloc_flags(uint32_t &device_update_flags,
                                           const AttributeSet &attributes)
{
  if (attributes.modified(AttrKernelDataType::FLOAT)) {
    device_update_flags |= ATTR_FLOAT_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::FLOAT2)) {
    device_update_flags |= ATTR_FLOAT2_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::FLOAT3)) {
    device_update_flags |= ATTR_FLOAT3_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::FLOAT4)) {
    device_update_flags |= ATTR_FLOAT4_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::UCHAR4)) {
    device_update_flags |= ATTR_UCHAR4_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::NORMAL)) {
    device_update_flags |= ATTR_NORMAL_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::QUATERNION)) {
    device_update_flags |= ATTR_QUATERNION_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::SPHERICAL_HARMONICS_REST)) {
    device_update_flags |= ATTR_SPHERICAL_HARMONICS_REST_NEEDS_REALLOC;
  }
}

/* cyclesphi rafi: the scene is split by geometry, so that the bottom level structure of a
 * geometry exists on one rank only, and every object (instance) goes to the rank of its geometry.
 *
 * Every rank builds the same scene and computes the same split on its own, without
 * communication: geometry is grouped by a key computed from its content and instances (not by
 * its position in the scene, which may differ between ranks), the groups are sorted by the key
 * and assigned largest first to the rank with the least load (longest processing time first) on
 * an estimate of the acceleration structure memory. A checksum of the split is compared between
 * all ranks; if it differs, everything is replicated (correct, but nothing is split).
 *
 * Geometry whose shaders need local queries on the rank that shades the path (subsurface
 * scattering, AO/bevel nodes, volumes) and lights are replicated on all ranks. Geometry that was
 * assigned before keeps its rank. */

static uint64_t rafi_hash(uint64_t h, const uint64_t value)
{
  /* splitmix64 step */
  h ^= value + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebull;
  h ^= h >> 31;
  return h;
}

static uint64_t rafi_hash_float(const uint64_t h, const float value)
{
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  return rafi_hash(h, bits);
}

static size_t rafi_num_primitives(const Geometry *geom)
{
  if (geom->is_mesh() || geom->is_volume()) {
    return static_cast<const Mesh *>(geom)->num_triangles();
  }
  if (geom->is_hair()) {
    return static_cast<const Hair *>(geom)->num_segments();
  }
  if (geom->is_pointcloud()) {
    return static_cast<const PointCloud *>(geom)->num_points();
  }
  return 0;
}

/* A few coordinates of the positions of the geometry, for the key. */
static uint64_t rafi_hash_points(uint64_t h, const Geometry *geom)
{
  const Attribute *attr = geom->attributes.find(ATTR_STD_POSITION);
  const float *data = (attr && attr->center.data) ? static_cast<const float *>(attr->center.data) :
                                                    nullptr;
  /* At least three floats per element, whatever the padding. */
  const size_t num = data ? size_t(attr->size) * 3 : 0;
  h = rafi_hash(h, num);
  if (num > 0) {
    for (const size_t i : {size_t(0), num / 3, num / 2, (2 * num) / 3, num - 1}) {
      h = rafi_hash_float(h, data[i]);
    }
  }
  return h;
}

/* Environment settings of the split, read once. */
static double rafi_env_double(const char *name, const double fallback)
{
  const char *value = getenv(name);
  return (value && value[0]) ? atof(value) : fallback;
}

/* The key of an object: its geometry and its transform, so that it does not depend on the
 * position of the object in the scene. */
static uint64_t rafi_object_key(const uint64_t geometry_key, const Object *object)
{
  const Transform &tfm = object->get_tfm();
  uint64_t h = geometry_key;
  for (const float value : {tfm.x.w, tfm.y.w, tfm.z.w, tfm.x.x, tfm.y.y, tfm.z.z, tfm.x.y}) {
    h = rafi_hash_float(h, value);
  }
  return h;
}

namespace {

struct RafiSplitItem {
  float center[3];
  float weight;
  uint64_t key;
  int object;
};

/* Recursive bisection of the object centers: ranks [first_rank, first_rank + num_ranks) get the
 * items [begin, end), split along the longest axis of their centers at the weighted median, in
 * the proportion of the number of ranks on each side. */
void rafi_split_items(RafiSplitItem *begin,
                      RafiSplitItem *end,
                      const int first_rank,
                      const int num_ranks,
                      vector<int> &owners)
{
  if (num_ranks <= 1 || end - begin <= 1) {
    for (RafiSplitItem *it = begin; it != end; ++it) {
      owners[it->object] = first_rank;
    }
    return;
  }
  BoundBox bounds = BoundBox::empty;
  double total = 0.0;
  for (RafiSplitItem *it = begin; it != end; ++it) {
    bounds.grow(make_float3(it->center[0], it->center[1], it->center[2]));
    total += it->weight;
  }
  const float3 size = bounds.size();
  const int axis = (size.x >= size.y && size.x >= size.z) ? 0 : (size.y >= size.z ? 1 : 2);
  std::sort(begin, end, [axis](const RafiSplitItem &a, const RafiSplitItem &b) {
    if (a.center[axis] != b.center[axis]) {
      return a.center[axis] < b.center[axis];
    }
    return a.key < b.key;
  });
  const int num_left = num_ranks / 2;
  const double target = total * double(num_left) / double(num_ranks);
  double sum = 0.0;
  RafiSplitItem *mid = begin;
  while (mid != end - 1 && sum + 0.5 * mid->weight < target) {
    sum += mid->weight;
    ++mid;
  }
  if (mid == begin) {
    ++mid;
  }
  rafi_split_items(begin, mid, first_rank, num_left, owners);
  rafi_split_items(mid, end, first_rank + num_left, num_ranks - num_left, owners);
}

}  // namespace

void GeometryManager::rafi_assign_owners(Device *device, Scene *scene)
{
  RafiExchange *exchange = RafiExchange::get();
  const int num_ranks = device->info.rafi_size;
  if (exchange == nullptr || num_ranks <= 1) {
    return;
  }

  const size_t num_geometry = scene->geometry.size();
  for (size_t i = 0; i < num_geometry; i++) {
    scene->geometry[i]->index = i;
  }
  bool any_new = false, any_old = false;
  for (const Object *object : scene->objects) {
    (object->rafi_owner == -2 ? any_new : any_old) = true;
  }
  for (const Geometry *geom : scene->geometry) {
    if (geom->rafi_owner == -2) {
      any_new = true;
    }
  }
  if (!any_new) {
    return;
  }

  /* Instances per geometry and a key of the instances (sum of their translations). */
  vector<size_t> num_instances(num_geometry, 0);
  vector<double> instance_sum(num_geometry * 3, 0.0);
  for (Object *object : scene->objects) {
    Geometry *geom = object->get_geometry();
    if (geom) {
      num_instances[geom->index]++;
      const Transform &tfm = object->get_tfm();
      instance_sum[geom->index * 3 + 0] += tfm.x.w;
      instance_sum[geom->index * 3 + 1] += tfm.y.w;
      instance_sum[geom->index * 3 + 2] += tfm.z.w;
    }
  }

  /* Rough OptiX acceleration structure sizes: of the geometry, and of one instance. */
  constexpr double instance_cost = 160.0;
  auto blas_cost = [](const Geometry *geom) -> double {
    return double(rafi_num_primitives(geom)) * 64.0;
  };
  auto cost = [&](const Geometry *geom) -> double {
    return blas_cost(geom) + double(num_instances[geom->index]) * instance_cost;
  };
  auto needs_replication = [](const Geometry *geom) -> bool {
    if (geom->is_light()) {
      return true;
    }
    for (const Node *node : geom->get_used_shaders()) {
      const Shader *shader = static_cast<const Shader *>(node);
      if (shader->has_volume || shader->has_surface_bssrdf || shader->has_surface_raytrace) {
        return true;
      }
    }
    return false;
  };
  vector<uint64_t> keys(num_geometry);
  for (Geometry *geom : scene->geometry) {
    uint64_t h = rafi_hash(0, uint64_t(geom->geometry_type));
    h = rafi_hash(h, rafi_num_primitives(geom));
    h = rafi_hash(h, num_instances[geom->index]);
    h = rafi_hash(h, geom->name.hash());
    h = rafi_hash_points(h, geom);
    for (int a = 0; a < 3; a++) {
      h = rafi_hash_float(h, float(instance_sum[geom->index * 3 + a]));
    }
    keys[geom->index] = h;
  }
  const uint64_t all_ranks = (num_ranks >= 64) ? ~uint64_t(0) :
                                                 ((uint64_t(1) << num_ranks) - 1);

  if (any_old) {
    /* Objects added to a scene that was split before: a new object goes to a rank that holds
     * the structure of its geometry already (that structure is not rebuilt), new geometry to
     * the rank of its key. */
    for (Geometry *geom : scene->geometry) {
      if (geom->rafi_owner == -2) {
        if (needs_replication(geom)) {
          geom->rafi_owner = -1;
          geom->rafi_ranks = ~uint64_t(0);
        }
        else {
          geom->rafi_owner = int(keys[geom->index] % uint64_t(num_ranks));
          geom->rafi_ranks = uint64_t(1) << geom->rafi_owner;
        }
      }
    }
    for (Object *object : scene->objects) {
      if (object->rafi_owner == -2) {
        const Geometry *geom = object->get_geometry();
        object->rafi_owner = (geom == nullptr || geom->rafi_owner < 0) ? -1 : geom->rafi_owner;
      }
    }
    return;
  }

  /* CYCLES_RAFI_SPLIT=geometry: the earlier split, every geometry with all its objects on one
   * rank, longest processing time first on the cost. Default (object): a spatial split of the
   * objects (recursive bisection of their centers), so that the part of each rank is a
   * contiguous region of the scene and most rays stay on their rank; the structure of a
   * geometry is built on every rank that owns one of its objects. */
  const char *split_env = getenv("CYCLES_RAFI_SPLIT");
  const bool split_geometry = split_env && string(split_env) == "geometry";

  /* Replication. Geometry whose shading traces rays (and lights) must be on every rank. The
   * cheapest geometry, up to CYCLES_RAFI_REPLICATE (default 1 %) of the total cost, is
   * replicated too: it costs little memory, and a ray that can only hit replicated geometry is
   * never forwarded. */
  double total_cost = 0.0;
  for (const Geometry *geom : scene->geometry) {
    total_cost += cost(geom);
  }
  vector<char> replicated(num_geometry, 0);
  vector<const Geometry *> candidates;
  for (const Geometry *geom : scene->geometry) {
    if (needs_replication(geom)) {
      replicated[geom->index] = 1;
    }
    else {
      candidates.push_back(geom);
    }
  }
  std::sort(candidates.begin(), candidates.end(), [&](const Geometry *a, const Geometry *b) {
    const double ca = cost(a), cb = cost(b);
    return (ca != cb) ? ca < cb : keys[a->index] < keys[b->index];
  });
  const double replicate_budget = rafi_env_double("CYCLES_RAFI_REPLICATE", 0.01) * total_cost;
  double replicated_cost = 0.0;
  size_t num_replicated = 0;
  for (const Geometry *geom : candidates) {
    if (replicated_cost + cost(geom) > replicate_budget) {
      break;
    }
    replicated_cost += cost(geom);
    replicated[geom->index] = 1;
  }
  replicated_cost = 0.0;
  for (const Geometry *geom : scene->geometry) {
    if (replicated[geom->index]) {
      replicated_cost += cost(geom);
      num_replicated++;
    }
  }

  vector<int> owners(scene->objects.size(), -1);
  if (split_geometry) {
    /* Geometry with the same key goes to the same rank. */
    struct Group {
      uint64_t key = 0;
      double cost = 0.0;
      vector<Geometry *> geometry;
    };
    std::map<uint64_t, Group> groups;
    for (Geometry *geom : scene->geometry) {
      if (!replicated[geom->index]) {
        Group &group = groups[keys[geom->index]];
        group.key = keys[geom->index];
        group.cost += cost(geom);
        group.geometry.push_back(geom);
      }
    }
    vector<Group *> sorted;
    for (auto &it : groups) {
      sorted.push_back(&it.second);
    }
    std::sort(sorted.begin(), sorted.end(), [](const Group *a, const Group *b) {
      return (a->cost != b->cost) ? a->cost > b->cost : a->key < b->key;
    });
    vector<double> load(num_ranks, 0.0);
    vector<int> geometry_owner(num_geometry, -1);
    for (Group *group : sorted) {
      const int owner = int(std::min_element(load.begin(), load.end()) - load.begin());
      for (Geometry *geom : group->geometry) {
        geometry_owner[geom->index] = owner;
      }
      load[owner] += group->cost;
    }
    for (size_t i = 0; i < scene->objects.size(); i++) {
      const Geometry *geom = scene->objects[i]->get_geometry();
      owners[i] = geom ? geometry_owner[geom->index] : -1;
    }
  }
  else {
    /* The object bounds are computed after the structures are built; the split needs them
     * now. */
    const bool motion_blur = scene->need_motion() == Scene::MOTION_BLUR;
    parallel_for(size_t(0), num_geometry, [&](const size_t i) {
      Geometry *geom = scene->geometry[i];
      if (!replicated[i]) {
        geom->compute_bounds();
      }
    });
    vector<RafiSplitItem> items;
    items.reserve(scene->objects.size());
    for (size_t i = 0; i < scene->objects.size(); i++) {
      Object *object = scene->objects[i];
      const Geometry *geom = object->get_geometry();
      if (geom == nullptr || replicated[geom->index]) {
        continue;
      }
      object->compute_bounds(motion_blur);
      const BoundBox &b = object->bounds;
      const float3 c = b.valid() ? b.center() :
                                   make_float3(object->get_tfm().x.w,
                                               object->get_tfm().y.w,
                                               object->get_tfm().z.w);
      RafiSplitItem item;
      item.center[0] = c.x;
      item.center[1] = c.y;
      item.center[2] = c.z;
      /* The structure of a geometry shared by its instances. */
      item.weight = float(instance_cost +
                          blas_cost(geom) / double(max(num_instances[geom->index], size_t(1))));
      item.key = rafi_object_key(keys[geom->index], object);
      item.object = int(i);
      items.push_back(item);
    }
    rafi_split_items(items.data(), items.data() + items.size(), 0, num_ranks, owners);
  }

  /* Objects and the ranks of their geometry. */
  for (Geometry *geom : scene->geometry) {
    geom->rafi_ranks = replicated[geom->index] ? ~uint64_t(0) : uint64_t(0);
  }
  for (size_t i = 0; i < scene->objects.size(); i++) {
    Object *object = scene->objects[i];
    Geometry *geom = object->get_geometry();
    if (geom == nullptr || replicated[geom->index]) {
      object->rafi_owner = -1;
      continue;
    }
    object->rafi_owner = owners[i];
    geom->rafi_ranks |= uint64_t(1) << owners[i];
  }
  for (Geometry *geom : scene->geometry) {
    if (replicated[geom->index]) {
      geom->rafi_owner = -1;
    }
    else if (geom->rafi_ranks == 0) {
      /* No objects: nothing to trace. */
      geom->rafi_owner = int(keys[geom->index] % uint64_t(num_ranks));
      geom->rafi_ranks = uint64_t(1) << geom->rafi_owner;
    }
    else {
      int first = 0;
      while (!((geom->rafi_ranks >> first) & 1)) {
        first++;
      }
      geom->rafi_owner = first;
    }
  }

  /* All ranks must have the same split. The checksum does not depend on the order of the
   * objects and geometry. */
  uint64_t checksum = rafi_hash(rafi_hash(0, num_geometry), scene->objects.size());
  for (Geometry *geom : scene->geometry) {
    checksum += rafi_hash(keys[geom->index], geom->rafi_ranks & all_ranks);
  }
  for (Object *object : scene->objects) {
    const Geometry *geom = object->get_geometry();
    if (geom) {
      checksum += rafi_hash(rafi_object_key(keys[geom->index], object),
                            uint64_t(object->rafi_owner + 3));
    }
  }
  uint64_t checksum_min = 0, checksum_max = 0;
  exchange->allreduce_min_max(checksum, &checksum_min, &checksum_max);
  if (checksum_min != checksum_max) {
    fprintf(stderr,
            "rafi: rank %d: the scene or its split differs between the ranks, all geometry is "
            "replicated\n",
            device->info.rafi_rank);
    for (Geometry *geom : scene->geometry) {
      geom->rafi_owner = -1;
      geom->rafi_ranks = ~uint64_t(0);
    }
    for (Object *object : scene->objects) {
      object->rafi_owner = -1;
    }
    return;
  }

  /* Report the split. */
  if (device->info.rafi_rank == 0) {
    vector<size_t> geoms(num_ranks, 0), objects(num_ranks, 0), prims(num_ranks, 0);
    vector<double> load(num_ranks, 0.0);
    double unique_blas = 0.0, all_blas = 0.0;
    for (const Geometry *geom : scene->geometry) {
      if (replicated[geom->index]) {
        continue;
      }
      unique_blas += blas_cost(geom);
      for (int r = 0; r < num_ranks; r++) {
        if ((geom->rafi_ranks >> r) & 1) {
          geoms[r]++;
          prims[r] += rafi_num_primitives(geom);
          load[r] += blas_cost(geom);
          all_blas += blas_cost(geom);
        }
      }
    }
    for (const Object *object : scene->objects) {
      if (object->rafi_owner >= 0) {
        objects[object->rafi_owner]++;
        load[object->rafi_owner] += instance_cost;
      }
    }
    fprintf(stderr,
            "rafi: split by %s: %zu geometries, %zu objects; structures of %.1f %% of the split "
            "geometry are on more than one rank\n",
            split_geometry ? "geometry" : "object (spatial)",
            num_geometry,
            scene->objects.size(),
            unique_blas > 0.0 ? 100.0 * (all_blas - unique_blas) / unique_blas : 0.0);
    for (int i = 0; i < num_ranks; i++) {
      fprintf(stderr,
              "rafi: rank %d: %zu geometries, %zu objects, %zu primitives, est. acceleration "
              "structures %.2f GB\n",
              i,
              geoms[i],
              objects[i],
              prims[i],
              load[i] / (1024.0 * 1024.0 * 1024.0));
    }
    fprintf(stderr,
            "rafi: replicated on all ranks: %zu geometries, est. %.2f GB\n",
            num_replicated,
            replicated_cost / (1024.0 * 1024.0 * 1024.0));
  }
}

/* cyclesphi rafi: the ranks whose part of the scene a ray can hit. A grid over the bounds of the
 * split objects with a bit mask of ranks per cell; a ray is only forwarded to the ranks of the
 * cells it crosses (the destinations of rafi's emitOutgoing()). Objects much larger than the
 * region where most objects are (an ocean plane around an island) would stretch the grid over
 * empty space, so they are kept out of it and tested as a short list of boxes instead.
 * Replicated geometry is not routed, every rank traces it locally. */
void GeometryManager::rafi_build_routing(Scene *scene)
{
  RafiExchange *exchange = RafiExchange::get();
  if (exchange == nullptr || exchange->size() <= 1) {
    return;
  }

  vector<const Object *> split;
  for (const Object *object : scene->objects) {
    if (object->rafi_owner >= 0) {
      split.push_back(object);
    }
  }

  /* The region where most objects are: the 1st to 99th percentile of the object centers along
   * each axis (from a sample of at most 2^20 objects). */
  BoundBox core = BoundBox::empty;
  {
    const size_t stride = max(split.size() >> 20, size_t(1));
    vector<float> c[3];
    for (size_t i = 0; i < split.size(); i += stride) {
      const BoundBox &b = split[i]->bounds;
      if (b.valid()) {
        const float3 center = b.center();
        c[0].push_back(center.x);
        c[1].push_back(center.y);
        c[2].push_back(center.z);
      }
    }
    if (!c[0].empty()) {
      float lo[3], hi[3];
      for (int a = 0; a < 3; a++) {
        const size_t n = c[a].size();
        std::nth_element(c[a].begin(), c[a].begin() + n / 100, c[a].end());
        lo[a] = c[a][n / 100];
        std::nth_element(c[a].begin(), c[a].begin() + (n - 1 - n / 100), c[a].end());
        hi[a] = c[a][n - 1 - n / 100];
      }
      core = BoundBox(make_float3(lo[0], lo[1], lo[2]), make_float3(hi[0], hi[1], hi[2]));
    }
  }

  /* Large objects: larger than the core region along at least two axes. */
  /* CYCLES_RAFI_LARGE=0: no large objects, all in the grid (for comparisons). */
  const int max_large = (rafi_env_double("CYCLES_RAFI_LARGE", 1.0) != 0.0) ? 64 : 0;
  vector<const Object *> large;
  if (core.valid()) {
    const float3 core_size = core.size();
    for (const Object *object : split) {
      const BoundBox &b = object->bounds;
      if (!b.valid()) {
        continue;
      }
      const float3 s = b.size();
      const int num_axes = int(s.x > core_size.x) + int(s.y > core_size.y) +
                           int(s.z > core_size.z);
      if (num_axes >= 2) {
        large.push_back(object);
      }
    }
    if (large.size() > size_t(max(max_large, 0))) {
      /* The largest ones only. */
      std::sort(large.begin(), large.end(), [](const Object *a, const Object *b) {
        const float sa = len(a->bounds.size()), sb = len(b->bounds.size());
        return (sa != sb) ? sa > sb : a->rafi_owner < b->rafi_owner;
      });
      large.resize(max_large);
    }
  }
  std::set<const Object *> large_set(large.begin(), large.end());

  BoundBox all = BoundBox::empty;
  for (const Object *object : split) {
    if (object->bounds.valid() && large_set.count(object) == 0) {
      all.grow(object->bounds);
    }
  }

  int res[3] = {1, 1, 1};
  if (!all.valid()) {
    all = BoundBox(zero_float3(), one_float3());
  }
  const float3 extent = all.size();
  const float pad = 1e-4f * max(max(extent.x, extent.y), max(extent.z, 1e-6f));
  all.min -= make_float3(pad);
  all.max += make_float3(pad);
  const float3 size = all.size();
  /* About CYCLES_RAFI_GRID_CELLS (default 2^21) cubic cells, at most 1024 along an axis. */
  const double num_target = max(rafi_env_double("CYCLES_RAFI_GRID_CELLS", double(1 << 21)), 1.0);
  const double volume = max(double(size.x), 1e-9) * max(double(size.y), 1e-9) *
                        max(double(size.z), 1e-9);
  const double cell = std::cbrt(volume / num_target);
  const float sizes[3] = {size.x, size.y, size.z};
  for (int a = 0; a < 3; a++) {
    res[a] = clamp(int(std::ceil(double(sizes[a]) / cell)), 1, 1024);
  }
  const float3 cell_size = make_float3(size.x / res[0], size.y / res[1], size.z / res[2]);

  const size_t num_cells = size_t(res[0]) * size_t(res[1]) * size_t(res[2]);
  vector<uint64_t> masks(num_cells + 1, 0);
  vector<float> boxes;
  vector<uint64_t> box_masks;
  for (const Object *object : split) {
    const uint64_t bit = uint64_t(1) << object->rafi_owner;
    const BoundBox &b = object->bounds;
    if (!b.valid()) {
      /* Unknown extent: every ray goes to the owner. */
      masks[num_cells] |= bit;
      continue;
    }
    if (large_set.count(object)) {
      for (const float value :
           {b.min.x - pad, b.min.y - pad, b.min.z - pad, b.max.x + pad, b.max.y + pad, b.max.z + pad})
      {
        boxes.push_back(value);
      }
      box_masks.push_back(bit);
      continue;
    }
    const float3 lo = (b.min - make_float3(pad) - all.min) / cell_size;
    const float3 hi = (b.max + make_float3(pad) - all.min) / cell_size;
    const int x0 = clamp(int(lo.x), 0, res[0] - 1), x1 = clamp(int(hi.x), 0, res[0] - 1);
    const int y0 = clamp(int(lo.y), 0, res[1] - 1), y1 = clamp(int(hi.y), 0, res[1] - 1);
    const int z0 = clamp(int(lo.z), 0, res[2] - 1), z1 = clamp(int(hi.z), 0, res[2] - 1);
    for (int z = z0; z <= z1; z++) {
      for (int y = y0; y <= y1; y++) {
        uint64_t *row = masks.data() + (size_t(z) * res[1] + y) * res[0];
        for (int x = x0; x <= x1; x++) {
          row[x] |= bit;
        }
      }
    }
  }

  exchange->set_routing(all.min, all.max, res, masks, boxes, box_masks);

  if (exchange->rank() == 0) {
    const int num_ranks = exchange->size();
    vector<size_t> cells(num_ranks, 0);
    size_t num_occupied = 0, num_shared = 0;
    for (size_t i = 0; i < num_cells; i++) {
      for (int r = 0; r < num_ranks; r++) {
        cells[r] += (masks[i] >> r) & 1;
      }
      num_occupied += masks[i] != 0;
      num_shared += (masks[i] & (masks[i] - 1)) != 0;
    }
    string text;
    for (int r = 0; r < num_ranks; r++) {
      text += string_printf(" %d:%.1f%%", r, 100.0 * double(cells[r]) / double(num_cells));
    }
    fprintf(stderr,
            "rafi: routing grid %dx%dx%d over (%g %g %g) - (%g %g %g), cells occupied per "
            "rank%s, %.1f %% of the occupied cells shared by several ranks; %zu large objects "
            "as boxes\n",
            res[0],
            res[1],
            res[2],
            double(all.min.x),
            double(all.min.y),
            double(all.min.z),
            double(all.max.x),
            double(all.max.y),
            double(all.max.z),
            text.c_str(),
            num_occupied ? 100.0 * double(num_shared) / double(num_occupied) : 0.0,
            large.size());
  }
}

void GeometryManager::geom_calc_offset(Scene *scene, BVHLayout bvh_layout)
{
  size_t tri_size = 0;

  size_t curve_size = 0;
  size_t curve_segment_size = 0;

  size_t point_size = 0;

  size_t face_size = 0;
  size_t corner_size = 0;

  for (Geometry *geom : scene->geometry) {
    bool prim_offset_changed = false;

    if (geom->is_mesh() || geom->is_volume()) {
      Mesh *mesh = static_cast<Mesh *>(geom);

      prim_offset_changed = (mesh->prim_offset != tri_size);

      mesh->prim_offset = tri_size;

      mesh->face_offset = face_size;
      mesh->corner_offset = corner_size;

      tri_size += mesh->num_triangles();

      face_size += mesh->get_num_subd_faces();
      corner_size += mesh->subd_face_corners.size();
    }
    else if (geom->is_hair()) {
      Hair *hair = static_cast<Hair *>(geom);

      prim_offset_changed = (hair->curve_segment_offset != curve_segment_size);
      hair->curve_segment_offset = curve_segment_size;
      hair->prim_offset = curve_size;

      curve_size += hair->num_curves();
      curve_segment_size += hair->num_segments();
    }
    else if (geom->is_pointcloud()) {
      PointCloud *pointcloud = static_cast<PointCloud *>(geom);

      prim_offset_changed = (pointcloud->prim_offset != point_size);

      /* Changing Render As on point cloud is likely to change its underlying BVH type (i.e. Render
       * As Points uses hardware-accelerated point primitives, and Render As GSplats uses custom
       * primitives). */
      if (pointcloud->render_as_is_modified()) {
        geom->need_update_rebuild = true;
      }

      pointcloud->prim_offset = point_size;
      point_size += pointcloud->num_points();
    }

    if (prim_offset_changed) {
      /* Need to rebuild BVH in OptiX, since refit only allows modified mesh data.
       * Metal has optimization for static BVH, that also require a rebuild. */
      const bool need_update_rebuild = (bvh_layout == BVH_LAYOUT_OPTIX ||
                                        bvh_layout == BVH_LAYOUT_MULTI_OPTIX ||
                                        bvh_layout == BVH_LAYOUT_MULTI_OPTIX_EMBREE) ||
                                       ((bvh_layout == BVH_LAYOUT_METAL ||
                                         bvh_layout == BVH_LAYOUT_MULTI_METAL ||
                                         bvh_layout == BVH_LAYOUT_MULTI_METAL_EMBREE) &&
                                        scene->params.bvh_type == BVH_TYPE_STATIC);
      geom->need_update_rebuild |= need_update_rebuild;
      geom->need_update_bvh_for_offset = true;
    }
  }
}

void GeometryManager::device_update_preprocess(Device *device, Scene *scene, Progress &progress)
{
  if (!need_update() && !need_flags_update) {
    return;
  }

  uint32_t device_update_flags = 0;

  const scoped_callback_timer timer([scene](double time) {
    if (scene->update_stats) {
      scene->update_stats->geometry.times.add_entry({"device_update_preprocess", time});
    }
  });

  progress.set_status("Updating Meshes Flags");

  /* Update flags. */
  bool volume_images_updated = false;

  for (Geometry *geom : scene->geometry) {
    const bool prev_has_volume = geom->has_volume;
    geom->has_volume = false;

    update_attribute_realloc_flags(device_update_flags, geom->attributes);

    if (geom->is_mesh()) {
      Mesh *mesh = static_cast<Mesh *>(geom);
      update_attribute_realloc_flags(device_update_flags, mesh->subd_attributes);
    }

    for (Node *node : geom->get_used_shaders()) {
      Shader *shader = static_cast<Shader *>(node);
      if (shader->has_volume) {
        geom->has_volume = true;
      }

      if (shader->has_surface_bssrdf) {
        geom->has_surface_bssrdf = true;
      }

      if (shader->need_update_uvs) {
        device_update_flags |= ATTR_FLOAT2_NEEDS_REALLOC;

        /* Attributes might need to be tessellated if added. */
        if (geom->is_mesh()) {
          Mesh *mesh = static_cast<Mesh *>(geom);
          if (mesh->need_tessellation()) {
            mesh->tag_modified();
          }
        }
      }

      if (shader->need_update_attribute) {
        device_update_flags |= ATTRS_NEED_REALLOC;

        /* Attributes might need to be tessellated if added. */
        if (geom->is_mesh()) {
          Mesh *mesh = static_cast<Mesh *>(geom);
          if (mesh->need_tessellation()) {
            mesh->tag_modified();
          }
        }
      }

      if (shader->need_update_displacement) {
        /* tag displacement related sockets as modified */
        if (geom->is_mesh()) {
          Mesh *mesh = static_cast<Mesh *>(geom);
          mesh->tag_position_modified();
          mesh->tag_subd_dicing_rate_modified();
          mesh->tag_subd_max_level_modified();
          mesh->tag_subd_objecttoworld_modified();

          device_update_flags |= ATTRS_NEED_REALLOC;
        }
      }

      if (geom->is_hair()) {
        if (shader->shadow_transparency_needs_realloc) {
          device_update_flags |= ATTR_FLOAT_NEEDS_REALLOC;
        }
        if (shader->need_update_shadow_transparency) {
          Attribute *attr = geom->attributes.find(ATTR_STD_SHADOW_TRANSPARENCY);
          if (attr) {
            attr->modified = true;
          }
        }
      }
    }

    /* only check for modified attributes if we do not need to reallocate them already */
    if ((device_update_flags & ATTRS_NEED_REALLOC) == 0) {
      update_device_flags_attribute(device_update_flags, geom->attributes);
      /* don't check for subd_attributes, as if they were modified, we would need to reallocate
       * anyway */
    }

    /* Re-create volume mesh if we will rebuild or refit the BVH. Note we
     * should only do it in that case, otherwise the BVH and mesh can go
     * out of sync. */
    if (geom->is_volume() && (geom->is_modified() || (update_flags & VOLUME_MODIFIED))) {
      /* Create volume meshes if there is voxel data. */
      if (!volume_images_updated) {
        progress.set_status("Updating Meshes Volume Bounds");
        device_update_volume_images(device, scene, progress);
        volume_images_updated = true;
      }

      Volume *volume = static_cast<Volume *>(geom);
      if (!volume->get_volume_mesh())
      create_volume_mesh(scene, volume, progress);

      /* always reallocate when we have a volume, as we need to rebuild the BVH */
      device_update_flags |= DEVICE_MESH_DATA_NEEDS_REALLOC;
    }

    if (geom->has_volume) {
      if (geom->is_modified()) {
        scene->volume_manager->tag_update({geom});
      }
      if (!prev_has_volume) {
        scene->volume_manager->tag_update();
      }
    }
    else if (prev_has_volume) {
      scene->volume_manager->tag_update({geom});
    }

    if (geom->has_volume != prev_has_volume) {
      /* Camera inside volume detection depends on which geometry has volumes. */
      scene->camera->need_flags_update = true;
    }

    if (geom->is_hair()) {
      Hair *hair = static_cast<Hair *>(geom);

      if (hair->need_update_rebuild) {
        device_update_flags |= DEVICE_CURVE_DATA_NEEDS_REALLOC;
      }
      else if (hair->is_modified()) {
        device_update_flags |= DEVICE_CURVE_DATA_MODIFIED;
      }
    }

    if (geom->is_mesh()) {
      Mesh *mesh = static_cast<Mesh *>(geom);

      if (mesh->need_update_rebuild) {
        device_update_flags |= DEVICE_MESH_DATA_NEEDS_REALLOC;
      }
      else if (mesh->is_modified()) {
        device_update_flags |= DEVICE_MESH_DATA_MODIFIED;
      }
    }

    if (geom->is_pointcloud()) {
      PointCloud *pointcloud = static_cast<PointCloud *>(geom);

      if (pointcloud->need_update_rebuild) {
        device_update_flags |= DEVICE_POINT_DATA_NEEDS_REALLOC;
      }
      else if (pointcloud->is_modified()) {
        device_update_flags |= DEVICE_POINT_DATA_MODIFIED;
      }
    }
  }

  if (update_flags & (MESH_ADDED | MESH_REMOVED | MOTION_PASS_NEEDED)) {
    device_update_flags |= DEVICE_MESH_DATA_NEEDS_REALLOC;
  }

  if (update_flags & (HAIR_ADDED | HAIR_REMOVED | MOTION_PASS_NEEDED)) {
    device_update_flags |= DEVICE_CURVE_DATA_NEEDS_REALLOC;
  }

  if (update_flags & (POINT_ADDED | POINT_REMOVED | MOTION_PASS_NEEDED)) {
    device_update_flags |= DEVICE_POINT_DATA_NEEDS_REALLOC;
  }

  /* tag the device arrays for reallocation or modification */
  DeviceScene *dscene = &scene->dscene;

  if (device_update_flags & (DEVICE_MESH_DATA_NEEDS_REALLOC | DEVICE_CURVE_DATA_NEEDS_REALLOC |
                             DEVICE_POINT_DATA_NEEDS_REALLOC))
  {
    scene->bvh.reset();

    dscene->bvh_nodes.tag_realloc();
    dscene->bvh_leaf_nodes.tag_realloc();
    dscene->object_node.tag_realloc();
    dscene->prim_type.tag_realloc();
    dscene->prim_visibility.tag_realloc();
    dscene->prim_index.tag_realloc();
    dscene->prim_object.tag_realloc();
    dscene->prim_time.tag_realloc();

    if (device_update_flags & DEVICE_MESH_DATA_NEEDS_REALLOC) {
      dscene->tri_vindex.tag_realloc();
      dscene->tri_shader.tag_realloc();
    }

    if (device_update_flags & DEVICE_CURVE_DATA_NEEDS_REALLOC) {
      dscene->curves.tag_realloc();
      dscene->curve_segments.tag_realloc();
    }

    if (device_update_flags & DEVICE_POINT_DATA_NEEDS_REALLOC) {
      dscene->points_shader.tag_realloc();
    }
  }

  if ((update_flags & VISIBILITY_MODIFIED) != 0) {
    dscene->prim_visibility.tag_modified();
  }

  if (device_update_flags & ATTR_FLOAT_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_float.tag_realloc();
  }
  else if (device_update_flags & ATTR_FLOAT_MODIFIED) {
    dscene->attributes_float.tag_modified();
  }

  if (device_update_flags & ATTR_FLOAT2_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_float2.tag_realloc();
  }
  else if (device_update_flags & ATTR_FLOAT2_MODIFIED) {
    dscene->attributes_float2.tag_modified();
  }

  if (device_update_flags & ATTR_FLOAT3_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_float3.tag_realloc();
    dscene->tri_verts.tag_realloc();
    dscene->curve_keys.tag_realloc();
    dscene->points.tag_realloc();
  }
  else if (device_update_flags & ATTR_FLOAT3_MODIFIED) {
    dscene->attributes_float3.tag_modified();
  }

  if (device_update_flags & ATTR_FLOAT4_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_float4.tag_realloc();
  }
  else if (device_update_flags & ATTR_FLOAT4_MODIFIED) {
    dscene->attributes_float4.tag_modified();
  }

  if (device_update_flags & ATTR_UCHAR4_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_uchar4.tag_realloc();
  }
  else if (device_update_flags & ATTR_UCHAR4_MODIFIED) {
    dscene->attributes_uchar4.tag_modified();
  }

  if (device_update_flags & ATTR_NORMAL_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_normal.tag_realloc();
  }
  else if (device_update_flags & ATTR_NORMAL_MODIFIED) {
    dscene->attributes_normal.tag_modified();
  }

  if (device_update_flags & ATTR_QUATERNION_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_quaternion.tag_realloc();
  }
  else if (device_update_flags & ATTR_QUATERNION_MODIFIED) {
    dscene->attributes_quaternion.tag_modified();
  }

  if (device_update_flags & ATTR_SPHERICAL_HARMONICS_REST_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_spherical_harmonics_rest.tag_realloc();
  }
  else if (device_update_flags & ATTR_SPHERICAL_HARMONICS_REST_MODIFIED) {
    dscene->attributes_spherical_harmonics_rest.tag_modified();
  }

  if (device_update_flags & DEVICE_MESH_DATA_MODIFIED) {
    /* if anything else than vertices or shaders are modified, we would need to reallocate, so
     * these are the only arrays that can be updated */
    dscene->tri_shader.tag_modified();
  }

  if (device_update_flags & DEVICE_CURVE_DATA_MODIFIED) {
    dscene->curves.tag_modified();
    dscene->curve_segments.tag_modified();
  }

  if (device_update_flags & DEVICE_POINT_DATA_MODIFIED) {
    dscene->points_shader.tag_modified();
  }

  need_flags_update = false;
}

void GeometryManager::device_update_displacement_images(Device *device,
                                                        Scene *scene,
                                                        Progress &progress)
{
  progress.set_status("Updating Displacement Images");
  ImageManager *image_manager = scene->image_manager.get();
  set<const ImageSingle *> bump_images;
#ifdef WITH_OSL
  bool has_osl_node = false;
#endif
  for (Geometry *geom : scene->geometry) {
    if (geom->is_modified()) {
      /* Geometry-level check for hair shadow transparency.
       * This matches the logic in the `Hair::update_shadow_transparency()`, avoiding access to
       * possible non-loaded images. */
      bool need_shadow_transparency = false;
      if (geom->is_hair()) {
        Hair *hair = static_cast<Hair *>(geom);
        need_shadow_transparency = hair->need_shadow_transparency();
      }

      for (Node *node : geom->get_used_shaders()) {
        Shader *shader = static_cast<Shader *>(node);
        const bool is_true_displacement = (shader->has_displacement &&
                                           shader->get_displacement_method() != DISPLACE_BUMP);
        if (!is_true_displacement && !need_shadow_transparency) {
          continue;
        }
        for (ShaderNode *node : shader->graph->nodes) {
#ifdef WITH_OSL
          if (node->special_type == SHADER_SPECIAL_TYPE_OSL) {
            has_osl_node = true;
          }
#endif
          if (node->special_type != SHADER_SPECIAL_TYPE_IMAGE_SLOT) {
            continue;
          }

          ImageSlotTextureNode *image_node = static_cast<ImageSlotTextureNode *>(node);
          if (!image_node->handle.empty()) {
            image_node->handle.add_to_set(bump_images);
          }
        }
      }
    }
  }

#ifdef WITH_OSL
  /* If any OSL node is used for displacement, it may reference a texture. But it's
   * unknown which ones, so have to load them all. */
  if (has_osl_node) {
    OSLShaderManager::osl_image_handles(device, image_manager, bump_images);
  }
#endif

  image_manager->device_load_images(device, scene, progress, bump_images);
}

void GeometryManager::device_update_volume_images(Device *device, Scene *scene, Progress &progress)
{
  progress.set_status("Updating Volume Images");
  TaskPool pool;
  ImageManager *image_manager = scene->image_manager.get();
  set<const ImageSingle *> volume_images;

  for (Geometry *geom : scene->geometry) {
    if (!geom->is_modified()) {
      continue;
    }

    for (Attribute &attr : geom->attributes.attributes) {
      if (!(attr.element & ATTR_ELEMENT_VOXEL)) {
        continue;
      }

      const ImageHandle &handle = attr.data_voxel();
      if (!handle.empty()) {
        handle.add_to_set(volume_images);
      }
    }
  }

  image_manager->device_load_images(device, scene, progress, volume_images);
}

void GeometryManager::device_update(Device *device,
                                    DeviceScene *dscene,
                                    Scene *scene,
                                    Progress &progress)
{
  if (!need_update()) {
    return;
  }

  LOG_INFO << "Total " << scene->geometry.size() << " meshes.";

  bool true_displacement_used = false;
  bool curve_need_update_shadow_transparency = false;
  size_t num_tessellation = 0;

  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (normals)", time});
      }
    });

    for (Geometry *geom : scene->geometry) {
      if (geom->is_modified()) {
        if (geom->is_mesh() || geom->is_volume()) {
          Mesh *mesh = static_cast<Mesh *>(geom);

          /* Test if we need tessellation and setup normals if required. */
          if (mesh->need_tessellation()) {
            num_tessellation++;
            /* OPENSUBDIV Catmull-Clark does not make use of input normals and will overwrite them.
             */
#ifdef WITH_OPENSUBDIV
            if (mesh->get_subdivision_type() != Mesh::SUBDIVISION_CATMULL_CLARK)
#endif
            {
              mesh->add_vertex_normals();
            }
          }
          else {
            mesh->add_vertex_normals();
          }

          /* Test if we need displacement. */
          if (mesh->has_true_displacement()) {
            true_displacement_used = true;
          }
        }
        else if (geom->is_pointcloud()) {
          /* Precompute gsplat bounding sphere for faster access to its bounds. */
          PointCloud *pointcloud = static_cast<PointCloud *>(geom);
          pointcloud->update_gsplat_radii();
        }
      }

      if (progress.get_cancel()) {
        return;
      }
    }

    for (Geometry *geom : scene->geometry) {
      if (geom->is_hair()) {
        Hair *hair = static_cast<Hair *>(geom);
        if (hair->need_shadow_transparency() &&
            (geom->is_modified() || hair->need_update_shadow_transparency()))
        {
          curve_need_update_shadow_transparency = true;
          break;
        }
      }

      if (progress.get_cancel()) {
        return;
      }
    }
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Tessellate meshes that are using subdivision */
  const scoped_callback_timer timer([scene, num_tessellation](double time) {
    if (scene->update_stats) {
      scene->update_stats->geometry.times.add_entry(
          {(num_tessellation) ? "device_update (tessellation and tangents)" :
                                "device_update (tangents)",
           time});
    }
  });

  Camera *dicing_camera = scene->dicing_camera;
  if (num_tessellation) {
    dicing_camera->set_screen_size(dicing_camera->get_full_width(),
                                   dicing_camera->get_full_height());
    dicing_camera->update(scene);
  }

  size_t i = 0;
  thread_mutex status_mutex;
  parallel_for_each(scene->geometry.begin(), scene->geometry.end(), [&](Geometry *geom) {
    if (progress.get_cancel()) {
      return;
    }

    if (!(geom->is_modified() && geom->is_mesh())) {
      return;
    }

    Mesh *mesh = static_cast<Mesh *>(geom);
    /* Apply generated attribute if needed or remove if not needed */
    mesh->update_generated(scene);

    if (num_tessellation && mesh->need_tessellation()) {
      {
        const thread_scoped_lock status_lock(status_mutex);
        string msg = "Tessellating ";
        if (mesh->name.empty()) {
          msg += string_printf("%u/%u", (uint)(i + 1), (uint)num_tessellation);
        }
        else {
          msg += string_printf(
              "%s %u/%u", mesh->name.c_str(), (uint)(i + 1), (uint)num_tessellation);
        }

        progress.set_status("Updating Mesh", msg);
        i++;
      }

      SubdParams subd_params(mesh);
      subd_params.dicing_rate = mesh->get_subd_dicing_rate();
      subd_params.max_level = mesh->get_subd_max_level();
      if (mesh->get_subd_adaptive_space() == Mesh::SUBDIVISION_ADAPTIVE_SPACE_PIXEL) {
        subd_params.objecttoworld = mesh->get_subd_objecttoworld();
        subd_params.camera = dicing_camera;
      }

      mesh->tessellate(subd_params);
    }

    /* Apply tangents for generated and UVs (if any need them) or remove if not needed */
    mesh->update_tangents(scene, true);
    if (!mesh->has_true_displacement()) {
      mesh->update_tangents(scene, false);
    }
  });

  if (progress.get_cancel()) {
    return;
  }

  /* Update images needed for true displacement. */
  if (true_displacement_used || curve_need_update_shadow_transparency) {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry(
            {"device_update (displacement: load images)", time});
      }
    });
    device_update_displacement_images(device, scene, progress);
    scene->object_manager->device_update_flags(device, dscene, scene, progress, false);
  }

  /* Device update. */
  device_free(device, dscene, false);

  const BVHLayout bvh_layout = BVHParams::best_bvh_layout(
      scene->params.bvh_layout, device->get_bvh_layout_mask(dscene->data.kernel_features));
  geom_calc_offset(scene, bvh_layout);
  if (true_displacement_used || curve_need_update_shadow_transparency) {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry(
            {"device_update (displacement: copy meshes to device)", time});
      }
    });
    device_update_mesh(device, dscene, scene, progress);
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Apply transforms, to prepare for static BVH building. */
  if (scene->params.bvh_type == BVH_TYPE_STATIC) {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->object.times.add_entry(
            {"device_update (apply static transforms)", time});
      }
    });

    progress.set_status("Updating Objects", "Applying Static Transformations");
    scene->object_manager->apply_static_transforms(dscene, scene, progress);
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Attributes must be uploaded to the device before displacement and hair shadow
   * transparency, which run shader evaluation. Otherwise the upload is deferred
   * until after BVH building. */
  const bool need_attributes_before_bvh = true_displacement_used ||
                                          curve_need_update_shadow_transparency;

  if (need_attributes_before_bvh) {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (attributes)", time});
      }
    });
    device_update_attributes(device, dscene, scene, progress);
    if (progress.get_cancel()) {
      return;
    }
  }

  /* Update displacement. */
  bool displacement_done = false;
  {
    /* Copy constant data needed by shader evaluation. */
    device->const_copy_to("data", &dscene->data, sizeof(dscene->data));

    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (displacement)", time});
      }
    });

    for (Geometry *geom : scene->geometry) {
      if (geom->is_modified()) {
        if (geom->is_mesh()) {
          Mesh *mesh = static_cast<Mesh *>(geom);
          if (displace(device, scene, mesh, progress)) {
            displacement_done = true;
            need_flags_update = true;
          }
        }
      }

      if (progress.get_cancel()) {
        return;
      }
    }
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Update hair shadow transparency. */
  bool curve_shadow_transparency_done = false;
  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry(
            {"device_update (curve shadow transparency)", time});
      }
    });

    for (Geometry *geom : scene->geometry) {
      if (geom->is_hair()) {
        Hair *hair = static_cast<Hair *>(geom);
        if (hair->update_shadow_transparency(device, scene, progress)) {
          curve_shadow_transparency_done = true;
        }
      }

      if (progress.get_cancel()) {
        return;
      }
    }
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Displacement and hair shadow transparency modified the geometry. Free device buffers
   * that need to be reallocated, so the BVH and attributes are rebuilt from the updated
   * data below. Freeing the attribute buffers uploaded earlier also keeps them from
   * overlapping with the temporary BVH building buffers, lowering peak memory usage. */
  if (displacement_done || curve_shadow_transparency_done) {
    device_free(device, dscene, false);
  }

  /* Update the BVH even when there is no geometry so the kernel's BVH data is still valid,
   * especially when removing all of the objects during interactive renders.
   * Also update the BVH if the transformations change, we cannot rely on tagging the Geometry
   * as modified in this case, as we may accumulate displacement if the vertices do not also
   * change. */
  bool need_update_scene_bvh = (scene->bvh == nullptr ||
                                (update_flags & (TRANSFORM_MODIFIED | VISIBILITY_MODIFIED)) != 0);

  /* cyclesphi rafi: split the scene across the ranks before their structures are built. */
  if (device->info.use_rafi) {
    rafi_assign_owners(device, scene);
  }
  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (build object BVHs)", time});
      }
    });

    size_t i = 0;
    size_t num_bvh = 0;
    for (Geometry *geom : scene->geometry) {
      if (geom->is_modified() || geom->need_update_bvh_for_offset) {
        need_update_scene_bvh = true;

        if (geom->need_build_bvh(bvh_layout)) {
          i++;
          num_bvh++;
        }

        /* Note the use of #bvh_task_pool_, see its definition for details. */
        bvh_task_pool_.push([geom, device, dscene, scene, &progress, i, &num_bvh] {
          geom->compute_bvh(device, dscene, &scene->params, &progress, i, num_bvh);
        });
      }
    }

    TaskPool::Summary summary;
    bvh_task_pool_.wait_work(&summary);
    LOG_DEBUG << "Objects BVH build pool statistics:\n" << summary.full_report();
  }

  for (Shader *shader : scene->shaders) {
    shader->need_update_uvs = false;
    shader->need_update_attribute = false;
    shader->need_update_displacement = false;
    shader->need_update_shadow_transparency = false;
    shader->shadow_transparency_needs_realloc = false;
  }

  const Scene::MotionType need_motion = scene->need_motion();
  const bool motion_blur = need_motion == Scene::MOTION_BLUR;

  /* Update objects. */
  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (compute bounds)", time});
      }
    });
    for (Object *object : scene->objects) {
      object->compute_bounds(motion_blur);
    }
  }

  /* cyclesphi rafi: ray routing between the ranks, from the object bounds. */
  if (device->info.use_rafi && device->info.rafi_size > 1) {
    rafi_build_routing(scene);
  }

  if (progress.get_cancel()) {
    return;
  }

  if (need_update_scene_bvh) {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (build scene BVH)", time});
      }
    });
    device_update_bvh(device, dscene, scene, progress);
    if (progress.get_cancel()) {
      return;
    }
  }

  /* Always set BVH layout again after displacement where it was set to none,
   * to avoid ray-tracing at that stage. */
  dscene->data.bvh.bvh_layout = BVHParams::best_bvh_layout(
      scene->params.bvh_layout, device->get_bvh_layout_mask(dscene->data.kernel_features));

  /* Upload attributes to the device.
   *
   * This is deferred until after BVH building so the attribute buffers do not overlap with
   * the temporary buffers allocated during BVH building. */
  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (attributes)", time});
      }
    });
    device_update_attributes(device, dscene, scene, progress);
    if (progress.get_cancel()) {
      return;
    }
  }

  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry(
            {"device_update (copy meshes to device)", time});
      }
    });
    device_update_mesh(device, dscene, scene, progress);
    if (progress.get_cancel()) {
      return;
    }
  }

  /* unset flags */

  for (Geometry *geom : scene->geometry) {
    geom->clear_modified();
    geom->attributes.clear_modified();

    if (geom->is_mesh()) {
      Mesh *mesh = static_cast<Mesh *>(geom);
      mesh->subd_attributes.clear_modified();
    }
  }

  update_flags = UPDATE_NONE;

  dscene->bvh_nodes.clear_modified();
  dscene->bvh_leaf_nodes.clear_modified();
  dscene->object_node.clear_modified();
  dscene->prim_type.clear_modified();
  dscene->prim_visibility.clear_modified();
  dscene->prim_index.clear_modified();
  dscene->prim_object.clear_modified();
  dscene->prim_time.clear_modified();
  dscene->tri_shader.clear_modified();
  dscene->tri_vindex.clear_modified();
  dscene->tri_verts.clear_modified();
  dscene->curves.clear_modified();
  dscene->curve_keys.clear_modified();
  dscene->curve_segments.clear_modified();
  dscene->points.clear_modified();
  dscene->points_shader.clear_modified();
  dscene->attributes_map.clear_modified();
  dscene->attributes_float.clear_modified();
  dscene->attributes_float2.clear_modified();
  dscene->attributes_float3.clear_modified();
  dscene->attributes_float4.clear_modified();
  dscene->attributes_uchar4.clear_modified();
  dscene->attributes_normal.clear_modified();
  dscene->attributes_quaternion.clear_modified();
  dscene->attributes_spherical_harmonics_rest.clear_modified();
}

void GeometryManager::device_free(Device *device, DeviceScene *dscene, bool force_free)
{
  dscene->bvh_nodes.free_if_need_realloc(force_free);
  dscene->bvh_leaf_nodes.free_if_need_realloc(force_free);
  dscene->object_node.free_if_need_realloc(force_free);
  dscene->prim_type.free_if_need_realloc(force_free);
  dscene->prim_visibility.free_if_need_realloc(force_free);
  dscene->prim_index.free_if_need_realloc(force_free);
  dscene->prim_object.free_if_need_realloc(force_free);
  dscene->prim_time.free_if_need_realloc(force_free);
  dscene->tri_shader.free_if_need_realloc(force_free);
  dscene->tri_vindex.free_if_need_realloc(force_free);
  dscene->tri_verts.free_if_need_realloc(force_free);
  dscene->curves.free_if_need_realloc(force_free);
  dscene->curve_keys.free_if_need_realloc(force_free);
  dscene->curve_segments.free_if_need_realloc(force_free);
  dscene->points.free_if_need_realloc(force_free);
  dscene->points_shader.free_if_need_realloc(force_free);
  dscene->attributes_map.free_if_need_realloc(force_free);
  dscene->attributes_float.free_if_need_realloc(force_free);
  dscene->attributes_float2.free_if_need_realloc(force_free);
  dscene->attributes_float3.free_if_need_realloc(force_free);
  dscene->attributes_float4.free_if_need_realloc(force_free);
  dscene->attributes_uchar4.free_if_need_realloc(force_free);
  dscene->attributes_normal.free_if_need_realloc(force_free);
  dscene->attributes_quaternion.free_if_need_realloc(force_free);
  dscene->attributes_spherical_harmonics_rest.free_if_need_realloc(force_free);

  /* Signal for shaders like displacement not to do ray tracing. */
  dscene->data.bvh.bvh_layout = BVH_LAYOUT_NONE;

#ifdef WITH_OSL
  OSLGlobals *og = device->get_cpu_osl_memory();

  if (og) {
    og->object_name_map.clear();
    og->object_names.clear();
  }
#else
  (void)device;
#endif
}

void GeometryManager::tag_update(Scene *scene, const uint32_t flag)
{
  update_flags |= flag;

  /* do not tag the object manager for an update if it is the one who tagged us */
  if ((flag & OBJECT_MANAGER) == 0) {
    scene->object_manager->tag_update(scene, ObjectManager::GEOMETRY_MANAGER);
  }
}

bool GeometryManager::need_update() const
{
  return update_flags != UPDATE_NONE;
}

void GeometryManager::collect_statistics(const Scene *scene, RenderStats *stats)
{
  for (const Geometry *geometry : scene->geometry) {
    stats->mesh.geometry.add_entry(
        NamedSizeEntry(string(geometry->name.c_str()), geometry->get_total_size_in_bytes()));
  }
}

CCL_NAMESPACE_END
