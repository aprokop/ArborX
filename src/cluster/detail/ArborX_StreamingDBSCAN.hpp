/****************************************************************************
 * Copyright (c) 2026, ArborX authors                                       *
 * All rights reserved.                                                     *
 *                                                                          *
 * This file is part of the ArborX library. ArborX is                       *
 * distributed under a BSD 3-clause license. For the licensing terms see    *
 * the LICENSE file in the top-level directory.                             *
 *                                                                          *
 * SPDX-License-Identifier: BSD-3-Clause                                    *
 ****************************************************************************/

#ifndef ARBORX_STREAMINGDBSCAN_HPP
#define ARBORX_STREAMINGDBSCAN_HPP

#include <ArborX_LinearBVH.hpp>
#include <detail/ArborX_DBSCANMerge.hpp>
#include <detail/ArborX_FDBSCAN.hpp>
#include <detail/ArborX_PredicateHelpers.hpp>
#include <detail/ArborX_StreamingDBSCANPartition.hpp>
#include <detail/ArborX_UnionFind.hpp>
#include <kokkos_ext/ArborX_KokkosExtStdAlgorithms.hpp>
#include <misc/ArborX_Exception.hpp>

#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <Kokkos_Timer.hpp>

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif
#ifdef KOKKOS_ENABLE_HIP
#include <hip/hip_runtime_api.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace ArborX::Details::StreamingDBSCAN
{

struct Parameters
{
  // At most two chunks of this many points are staged at a time. The BVH and
  // other device work buffers also scale with this limit.
  std::size_t max_points_per_chunk = 1 << 18;
};

struct Statistics
{
  std::size_t num_chunks = 0;
  std::size_t num_candidate_pairs = 0;
  std::size_t num_staged_points = 0;
  std::size_t max_staged_points = 0;
  double partition_seconds = 0;
  double clustering_seconds = 0;
  double reconciliation_seconds = 0;
};

} // namespace ArborX::Details::StreamingDBSCAN

namespace ArborX::Details
{

template <typename ExecutionSpace>
std::optional<std::size_t> streamingDBSCANFreeMemory(ExecutionSpace const &)
{
  return std::nullopt;
}

#ifdef KOKKOS_ENABLE_CUDA
inline std::optional<std::size_t>
streamingDBSCANFreeMemory(Kokkos::Cuda const &space)
{
  int current;
  auto const device = space.cuda_device();
  if (cudaGetDevice(&current) != cudaSuccess ||
      (current != device && cudaSetDevice(device) != cudaSuccess))
    return std::nullopt;
  std::size_t free, total;
  auto const status = cudaMemGetInfo(&free, &total);
  if (current != device)
    ARBORX_ASSERT(cudaSetDevice(current) == cudaSuccess);
  return status == cudaSuccess ? std::optional{free} : std::nullopt;
}
#endif

#ifdef KOKKOS_ENABLE_HIP
inline std::optional<std::size_t>
streamingDBSCANFreeMemory(Kokkos::HIP const &space)
{
  int current;
  auto const device = space.hip_device();
  if (hipGetDevice(&current) != hipSuccess ||
      (current != device && hipSetDevice(device) != hipSuccess))
    return std::nullopt;
  std::size_t free, total;
  auto const status = hipMemGetInfo(&free, &total);
  if (current != device)
    ARBORX_ASSERT(hipSetDevice(current) == hipSuccess);
  return status == hipSuccess ? std::optional{free} : std::nullopt;
}
#endif

template <typename Point>
std::size_t streamingDBSCANChunkCapacity(std::size_t free_bytes)
{
  // Estimate the combined peak per chunk slot, allowing for two staged point
  // batches, BVH nodes, and the linear-size boundary forest and sort buffers.
  // Use a fraction of the reported free memory because scratch space varies
  // with the backend and free memory can change after the query.
  constexpr std::size_t point_bytes =
      GeometryTraits::dimension_v<Point> *
      sizeof(GeometryTraits::coordinate_type_t<Point>);
  constexpr std::size_t estimated_bytes_per_slot = 4 * point_bytes + 256;
  constexpr std::size_t max_capacity = std::numeric_limits<int>::max() / 4;
  return std::clamp(free_bytes / 4 / estimated_bytes_per_slot, std::size_t{1},
                    max_capacity);
}

using StreamingDBSCANIndex = decltype(MergePair::from);

template <typename Labels>
KOKKOS_FUNCTION int streamingDBSCANLocalRoot(Labels const &labels, int i)
{
  while (i != labels(i))
    i = labels(i);
  return i;
}

// Match the point distance's arithmetic for the box bounds. A strict margin
// is used for host-side decisions about device queries.
template <bool Maximum, typename Box>
auto streamingDBSCANBoxDistance(Box const &a, Box const &b)
{
  using Coordinate = GeometryTraits::coordinate_type_t<Box>;
  Coordinate squared = 0;
  for (int d = 0; d < GeometryTraits::dimension_v<Box>; ++d)
  {
    Coordinate const left = a.minCorner()[d] - b.maxCorner()[d];
    Coordinate const right = a.maxCorner()[d] - b.minCorner()[d];
    Coordinate gap;
    if constexpr (Maximum)
      gap = Kokkos::max(Kokkos::abs(left), Kokkos::abs(right));
    else
      gap = Kokkos::max(Coordinate{0}, Kokkos::max(left, -right));
    squared = Kokkos::fma(gap, gap, squared);
  }
  return Kokkos::sqrt(squared);
}

// Host storage addresses are packed point IDs. A negative entry encodes an
// unassigned point as ~id. Clusters and border attachments have nonnegative
// parents. Only core points are passed to merge() for general DBSCAN.
template <typename ExecutionSpace>
struct StreamingDBSCANParents
{
  using MemorySpace = typename ExecutionSpace::memory_space;
  using Indices = Kokkos::View<StreamingDBSCANIndex *, MemorySpace>;
  using LocalParents = Kokkos::View<int *, MemorySpace>;
  using HostIndices = Kokkos::View<StreamingDBSCANIndex *, Kokkos::HostSpace>;
  using Edges = Kokkos::View<MergePair *, MemorySpace>;

  ExecutionSpace const &space;
  HostIndices parents;

  // Fetch one parent per requested point. The host routes indexed transfers,
  // while the device decides which requests have reached a root.
  auto resolve(Indices const &ids) const
  {
    auto host = Kokkos::create_mirror(Kokkos::WithoutInitializing, ids);
    Indices entries(
        Kokkos::view_alloc(space, Kokkos::WithoutInitializing,
                           "ArborX::StreamingDBSCAN::parent_entries"),
        ids.size());
    int changed;
    do
    {
      Kokkos::deep_copy(space, host, ids);
      space.fence("ArborX::StreamingDBSCAN::parent_requests");
      for (std::size_t i = 0; i < host.size(); ++i)
        host(i) = parents(host(i));
      Kokkos::deep_copy(space, entries, host);
      auto const lookup = KOKKOS_LAMBDA(int i, StreamingDBSCANIndex)
      {
        auto const entry = entries(i);
        return entry < 0 ? ~entry : entry;
      };
      Kokkos::parallel_reduce(
          "ArborX::StreamingDBSCAN::follow_parents",
          Kokkos::RangePolicy(space, 0, static_cast<int>(ids.size())),
          DBSCANRelabel{ids, lookup}, changed);
    } while (changed != 0);
    return entries;
  }

  void merge(Edges const &edges) const
  {
    if (edges.size() == 0)
      return;
    int const n = static_cast<int>(edges.size());
    Indices endpoints(Kokkos::view_alloc(space, Kokkos::WithoutInitializing,
                                         "ArborX::StreamingDBSCAN::endpoints"),
                      2 * n);
    Kokkos::parallel_for(
        "ArborX::StreamingDBSCAN::endpoints", Kokkos::RangePolicy(space, 0, n),
        KOKKOS_LAMBDA(int i) {
          endpoints(2 * i) = edges(i).from;
          endpoints(2 * i + 1) = edges(i).to;
        });
    resolve(endpoints);

    auto const merged = dbscanMergePairStars(
        space, n,
        KOKKOS_LAMBDA(int i) {
          return MergePair{endpoints(2 * i), endpoints(2 * i + 1)};
        },
        true);
    auto const host = Kokkos::create_mirror_view_and_copy(
        Kokkos::view_alloc(space, Kokkos::HostSpace{}), merged);
    space.fence("ArborX::StreamingDBSCAN::store_merged_parents");
    for (std::size_t i = 0; i < host.size(); ++i)
      parents(host(i).from) = host(i).to;
  }
};

template <typename Parents>
struct StreamingDBSCANUnionFind : UnionFind<Parents>
{
  using UnionFind<Parents>::UnionFind;

  KOKKOS_FUNCTION void merge_into(int border, int core) const
  {
    // Border points never enter merge(), so their own ID means unassigned.
    Kokkos::atomic_compare_exchange(&this->_labels(border), border, core);
  }
};

template <typename Parents, typename IsCore>
auto streamingDBSCANConnect(Parents const &parents, IsCore const &is_core)
{
  using Union = StreamingDBSCANUnionFind<Parents>;
  return FDBSCANCallback<Union, IsCore>{Union{parents}, is_core};
}

template <typename ExecutionSpace, typename IsCore, typename Target,
          typename ID>
auto streamingDBSCANPackEdges(ExecutionSpace const &space, int n,
                              IsCore const &is_core, Target const &target,
                              ID const &id, bool core_edges)
{
  using Edges = typename StreamingDBSCANParents<ExecutionSpace>::Edges;
  Edges edges(Kokkos::view_alloc(space, Kokkos::WithoutInitializing,
                                 "ArborX::StreamingDBSCAN::boundary_edges"),
              n);
  int count;
  Kokkos::parallel_scan(
      "ArborX::StreamingDBSCAN::pack_edges", Kokkos::RangePolicy(space, 0, n),
      KOKKOS_LAMBDA(int i, int &update, bool final) {
        if (is_core(i) != core_edges)
          return;
        int const j = target(i);
        if (i != j)
        {
          if (final)
            edges(update) = {id(i), id(j)};
          ++update;
        }
      },
      count);
  return Kokkos::subview(edges, Kokkos::make_pair(0, count));
}

// Cluster host-accessible points using bounded batches on the execution space.
// Results are in original input order. Isolated points are labeled -1, and
// other labels are original IDs of representatives.
template <typename ExecutionSpace, typename Primitives, typename Labels>
void streamingDBSCAN(ExecutionSpace const &space, Primitives const &primitives,
                     double eps, int core_min_size, bool attach_border,
                     Labels &labels,
                     StreamingDBSCAN::Parameters const &parameters,
                     StreamingDBSCAN::Statistics *statistics = nullptr)
{
  namespace FoF = StreamingDBSCAN;
  using Experimental::attach_indices;
  using Experimental::make_intersects;
  using MemorySpace = typename ExecutionSpace::memory_space;
  using Values = AccessValues<Primitives>;
  using Output = typename Labels::value_type;
  static_assert(Kokkos::is_view_v<Labels> && Labels::rank == 1);
  static_assert(std::is_integral_v<Output>);
  static_assert(
      Kokkos::SpaceAccessibility<Kokkos::DefaultHostExecutionSpace,
                                 typename Labels::memory_space>::accessible,
      "Streaming DBSCAN requires host-accessible labels");
  static_assert(
      Kokkos::SpaceAccessibility<Kokkos::DefaultHostExecutionSpace,
                                 typename Values::memory_space>::accessible);
  using Coordinate =
      GeometryTraits::coordinate_type_t<typename Values::value_type>;
  static_assert(std::is_floating_point_v<Coordinate>);
  auto const radius = static_cast<Coordinate>(eps);
  ARBORX_ASSERT(radius > 0 && std::isfinite(radius));
  ARBORX_ASSERT(core_min_size >= 2);
  ARBORX_ASSERT(
      parameters.max_points_per_chunk > 0 &&
      parameters.max_points_per_chunk <=
          static_cast<std::size_t>(std::numeric_limits<int>::max() / 4));
  check_valid_access_traits(primitives);
  auto const size = Values{primitives}.size();
  ARBORX_ASSERT(size <= static_cast<std::uintmax_t>(
                            std::numeric_limits<StreamingDBSCANIndex>::max()));
  constexpr auto max_label =
      static_cast<std::uintmax_t>(std::numeric_limits<Output>::max()) -
      std::is_unsigned_v<Output>;
  ARBORX_ASSERT(size == 0 || size - 1 <= max_label);

  bool const fof = core_min_size == 2;
  Kokkos::Profiling::ScopedRegion region("ArborX::StreamingDBSCAN");
  Kokkos::Timer timer;
  FoF::Statistics result;
  int const capacity = static_cast<int>(parameters.max_points_per_chunk);
  auto const partition =
      makeStreamingDBSCANPartition(space, primitives, capacity);
  auto const &chunks = partition._chunks;
  auto const &points = partition._points;
  auto const &original_ids = partition._ids;
  using Point = typename std::remove_cvref_t<decltype(points)>::value_type;
  using Points = Kokkos::View<Point *, MemorySpace>;
  using State = Details::StreamingDBSCANParents<ExecutionSpace>;
  using Edges = typename State::Edges;
  using HostIndices = typename State::HostIndices;
  using Indices = typename State::Indices;
  using LocalParents = typename State::LocalParents;
  using CoreFlags = Kokkos::View<unsigned char *, MemorySpace>;
  using ArborX::Details::KokkosExt::iota;
  using Tree = decltype(BoundingVolumeHierarchy(
      space, attach_indices(std::declval<Points const &>())));
  using Details::UnionFind;

  result.partition_seconds = timer.seconds();
  result.num_chunks = chunks.size();
  timer.reset();
  auto const allocation = Kokkos::view_alloc(space, Kokkos::WithoutInitializing,
                                             "ArborX::StreamingDBSCAN::batch");
  auto const safe_bounds =
      radius >= Kokkos::sqrt(std::numeric_limits<Coordinate>::min());
  auto const lower_radius = std::nextafter(radius, Coordinate{0});
  auto const upper_radius =
      std::nextafter(radius, std::numeric_limits<Coordinate>::infinity());
  auto stage = [&](auto const &chunk) {
    auto const n = chunk._end - chunk._begin;
    Points device_points(allocation, n);
    Kokkos::deep_copy(
        space, device_points,
        Kokkos::subview(points, Kokkos::make_pair(chunk._begin, chunk._end)));
    result.num_staged_points += n;
    return device_points;
  };
  auto const may_interact = [&](auto const &a, auto const &b) {
    return !safe_bounds || streamingDBSCANBoxDistance<false>(
                               a._bounds, b._bounds) <= upper_radius;
  };
  auto const all_neighbors = [&](auto const &a, auto const &b) {
    return safe_bounds && streamingDBSCANBoxDistance<true>(
                              a._bounds, b._bounds) <= lower_radius;
  };

  Kokkos::View<unsigned char *, Kokkos::HostSpace> core_flags;
  std::vector<int> first_core;
  if (!fof)
  {
    Kokkos::View<int *, Kokkos::HostSpace> counts(
        "ArborX::StreamingDBSCAN::host_neighbor_counts", points.size());
    std::vector<std::size_t> remaining;
    remaining.reserve(chunks.size());
    for (auto const &chunk : chunks)
      remaining.push_back(chunk._end - chunk._begin);

    // Build each reference BVH once and count against nearby owned chunks.
    // The reference chunks are disjoint, so self is counted exactly once.
    for (auto const &reference : chunks)
    {
      Points reference_points;
      Tree tree;
      int const reference_size =
          static_cast<int>(reference._end - reference._begin);
      for (std::size_t b = 0; b < chunks.size(); ++b)
      {
        auto const &owner = chunks[b];
        if (remaining[b] == 0 || !may_interact(reference, owner))
          continue;
        int const n = static_cast<int>(owner._end - owner._begin);
        auto const host_counts = Kokkos::subview(
            counts, Kokkos::make_pair(owner._begin, owner._end));
        LocalParents device_counts(allocation, n);
        Kokkos::deep_copy(space, device_counts, host_counts);
        bool const complete = all_neighbors(reference, owner);
        Points queries;
        if (!complete)
        {
          if (reference_points.size() == 0)
          {
            reference_points = stage(reference);
            if (reference_size > 1)
              tree = Tree(space, attach_indices(reference_points));
          }
          queries = stage(owner);
          result.max_staged_points =
              std::max(result.max_staged_points,
                       reference_points.size() + queries.size());
        }
        int newly_core;
        Kokkos::parallel_reduce(
            "ArborX::StreamingDBSCAN::count_neighbors",
            Kokkos::RangePolicy(space, 0, n),
            KOKKOS_LAMBDA(int i, int &update) {
              int &count = device_counts(i);
              if (count == core_min_size)
                return;
              if (complete)
                count += Kokkos::min(core_min_size - count, reference_size);
              else
              {
                auto const predicate = intersects(Sphere{queries(i), radius});
                if (reference_size == 1)
                  count += predicate(reference_points(0));
                else
                  tree.query(
                      Experimental::PerThread{}, attach(predicate, i),
                      CountUpToN<MemorySpace>{device_counts, core_min_size});
              }
              update += count == core_min_size;
            },
            newly_core);
        remaining[b] -= newly_core;
        Kokkos::deep_copy(space, host_counts, device_counts);
        space.fence("ArborX::StreamingDBSCAN::store_counts");
      }
    }

    core_flags = decltype(core_flags)(
        Kokkos::view_alloc(Kokkos::WithoutInitializing,
                           "ArborX::StreamingDBSCAN::host_core_flags"),
        points.size());
    first_core.reserve(chunks.size());
    for (auto const &chunk : chunks)
    {
      auto const range = Kokkos::make_pair(chunk._begin, chunk._end);
      int const n = static_cast<int>(chunk._end - chunk._begin);
      LocalParents device_counts(allocation, n);
      CoreFlags flags(allocation, n);
      Kokkos::deep_copy(space, device_counts, Kokkos::subview(counts, range));
      int first;
      Kokkos::parallel_reduce(
          "ArborX::StreamingDBSCAN::core_flags",
          Kokkos::RangePolicy(space, 0, n),
          KOKKOS_LAMBDA(int i, int &update) {
            bool const core = device_counts(i) >= core_min_size;
            flags(i) = core;
            if (core)
              update = Kokkos::min(update, i);
          },
          Kokkos::Min<int>(first));
      first_core.push_back(first < n ? first : -1);
      Kokkos::deep_copy(space, Kokkos::subview(core_flags, range), flags);
      space.fence("ArborX::StreamingDBSCAN::store_core_flags");
    }
  }

  auto stage_core_flags = [&](auto const &chunk) {
    CoreFlags flags;
    if (!fof)
    {
      flags = CoreFlags(allocation, chunk._end - chunk._begin);
      Kokkos::deep_copy(
          space, flags,
          Kokkos::subview(core_flags,
                          Kokkos::make_pair(chunk._begin, chunk._end)));
    }
    return flags;
  };

  State state{space, HostIndices(Kokkos::view_alloc(
                                     Kokkos::WithoutInitializing,
                                     "ArborX::StreamingDBSCAN::host_parents"),
                                 points.size())};
  for (std::size_t a = 0; a < chunks.size(); ++a)
  {
    auto const &chunk = chunks[a];
    auto const first = static_cast<StreamingDBSCANIndex>(chunk._begin);
    int const n = static_cast<int>(chunk._end - chunk._begin);
    bool const clique = n == 1 || all_neighbors(chunk, chunk);
    auto const owned_core = stage_core_flags(chunk);
    int const own_anchor = fof ? 0 : first_core[a];
    Points owned;
    Tree tree;
    auto get_tree = [&]() -> Tree const & {
      if (tree.empty())
      {
        owned = stage(chunk);
        tree = Tree(space, attach_indices(owned));
        result.max_staged_points =
            std::max(result.max_staged_points, owned.size());
      }
      return tree;
    };

    Indices local_result(allocation, n);
    auto const policy = Kokkos::RangePolicy(space, 0, n);
    Kokkos::parallel_for(
        "ArborX::StreamingDBSCAN::initialize_local_labels", policy,
        KOKKOS_LAMBDA(int i) {
          bool const core = !fof && owned_core(i);
          bool const in_clique = own_anchor >= 0 && clique &&
                                 (fof ? n > 1 : core || attach_border);
          local_result(i) = in_clique ? first + own_anchor
                            : core    ? first + i
                                      : ~(first + i);
        });
    if (!clique && own_anchor >= 0)
    {
      LocalParents local_parents(allocation, n);
      iota(space, local_parents);
      auto const &index = get_tree();
      if (fof)
        connectFriendsOfFriends(space, index,
                                UnionFind<LocalParents>{local_parents}, radius);
      else
      {
        auto const is_core = KOKKOS_LAMBDA(int i)
        {
          return owned_core(i) != 0;
        };
        auto const connect = streamingDBSCANConnect(local_parents, is_core);
        HalfTraversal(
            space, index,
            KOKKOS_LAMBDA(auto const &a, auto const &b) {
              connect(a.index, b.index, attach_border);
            },
            WithinRadiusGetter<Coordinate>{radius});
      }
      Kokkos::parallel_for(
          "ArborX::StreamingDBSCAN::local_components", policy,
          KOKKOS_LAMBDA(int i) {
            auto const root = streamingDBSCANLocalRoot(local_parents, i);
            if (root != i)
            {
              local_result(i) = first + root;
              // In FoF, a root is active exactly when a member points to it.
              if (fof)
                Kokkos::atomic_store(&local_result(root), first + root);
            }
          });
      space.fence("ArborX::StreamingDBSCAN::finish_local_components");
    }
    Kokkos::deep_copy(
        space,
        Kokkos::subview(state.parents,
                        Kokkos::make_pair(chunk._begin, chunk._end)),
        local_result);
    space.fence("ArborX::StreamingDBSCAN::store_local_components");
    local_result = Indices{};

    for (std::size_t b = 0; b < a; ++b)
    {
      auto const &other = chunks[b];
      if (!may_interact(chunk, other))
        continue;
      int const other_anchor = fof ? 0 : first_core[b];
      if (!fof && ((own_anchor < 0 && other_anchor < 0) ||
                   (!attach_border && (own_anchor < 0 || other_anchor < 0))))
        continue;
      ++result.num_candidate_pairs;
      auto const second = static_cast<StreamingDBSCANIndex>(other._begin);
      int const m = static_cast<int>(other._end - other._begin);
      bool const complete = all_neighbors(chunk, other);

      bool const other_clique =
          complete && fof && (m == 1 || all_neighbors(other, other));
      if (complete && fof && clique && other_clique &&
          state.parents(first) >= 0 &&
          state.parents(first) == state.parents(second))
        continue;

      Edges edges;
      {
        int const left = complete && fof && clique ? 1 : n;
        int const right = other_clique ? 1 : m;
        auto const other_core = stage_core_flags(other);
        auto const is_core = KOKKOS_LAMBDA(int i)
        {
          return fof ||
                 (i < left ? owned_core(i) != 0 : other_core(i - left) != 0);
        };
        LocalParents local_parents;
        Points queries;
        if (!complete)
        {
          local_parents = LocalParents(allocation, n + m);
          iota(space, local_parents);
          auto const connect = streamingDBSCANConnect(local_parents, is_core);
          auto const &index = get_tree();
          queries = stage(other);
          result.max_staged_points =
              std::max(result.max_staged_points, owned.size() + queries.size());
          index.query(
              space, attach_indices(make_intersects(queries, radius)),
              KOKKOS_LAMBDA(auto const &query, auto const &value) {
                connect(value.index, n + getData(query), attach_border);
                return fof && clique
                           ? CallbackTreeTraversalControl::early_exit
                           : CallbackTreeTraversalControl::normal_continuation;
              });
        }
        auto const target = KOKKOS_LAMBDA(int i)
        {
          if (!complete)
            return streamingDBSCANLocalRoot(local_parents, i);
          // For a complete interaction, one opposite core witness per point
          // suffices. The left anchor already emits the edge to the right one.
          if (i < left)
            return other_anchor < 0 ? i : left + other_anchor;
          return own_anchor < 0 || i - left == other_anchor ? i : own_anchor;
        };
        auto const id = KOKKOS_LAMBDA(int i)
        {
          return i < left ? first + i : second + i - left;
        };
        if (!fof && attach_border)
        {
          auto const witnesses = streamingDBSCANPackEdges(
              space, left + right, is_core, target, id, false);
          auto const host_witnesses = Kokkos::create_mirror_view_and_copy(
              Kokkos::view_alloc(space, Kokkos::HostSpace{}), witnesses);
          space.fence("ArborX::StreamingDBSCAN::store_border_witnesses");
          for (std::size_t i = 0; i < host_witnesses.size(); ++i)
            state.parents(host_witnesses(i).from) = host_witnesses(i).to;
        }
        edges = streamingDBSCANPackEdges(space, left + right, is_core, target,
                                         id, true);
      }
      Kokkos::Timer reconciliation;
      state.merge(edges);
      result.reconciliation_seconds += reconciliation.seconds();
    }
  }
  result.clustering_seconds = timer.seconds() - result.reconciliation_seconds;

  timer.reset();
  Kokkos::realloc(Kokkos::WithoutInitializing, labels, points.size());
  for (auto const &chunk : chunks)
  {
    auto const begin = static_cast<StreamingDBSCANIndex>(chunk._begin);
    int const n = static_cast<int>(chunk._end - chunk._begin);
    Indices roots(allocation, n);
    Kokkos::parallel_for(
        "ArborX::StreamingDBSCAN::output_ids", Kokkos::RangePolicy(space, 0, n),
        KOKKOS_LAMBDA(int i) { roots(i) = begin + i; });
    // Positive parents are packed IDs. The host routes each resolved root to
    // its original ID and writes the output at the original point position.
    auto const entries = state.resolve(roots);
    auto const final = Kokkos::create_mirror_view_and_copy(
        Kokkos::view_alloc(space, Kokkos::HostSpace{}), entries);
    space.fence("ArborX::StreamingDBSCAN::write_labels");
    for (int i = 0; i < n; ++i)
      labels(original_ids(begin + i)) =
          final(i) < 0 ? static_cast<Output>(-1)
                       : static_cast<Output>(original_ids(final(i)));
  }
  result.reconciliation_seconds += timer.seconds();
  if (statistics)
    *statistics = result;
}

} // namespace ArborX::Details

#endif
