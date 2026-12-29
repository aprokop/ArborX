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

#ifndef ARBORX_STREAMINGDBSCAN_PARTITION_HPP
#define ARBORX_STREAMINGDBSCAN_PARTITION_HPP

#include <ArborX_Box.hpp>
#include <ArborX_Point.hpp>
#include <algorithms/ArborX_Convert.hpp>
#include <algorithms/ArborX_Equals.hpp>
#include <algorithms/ArborX_Expand.hpp>
#include <algorithms/ArborX_Reducer.hpp>
#include <detail/ArborX_AccessTraits.hpp>
#include <detail/ArborX_SpaceFillingCurves.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace ArborX::Details
{

template <typename Point>
struct StreamingDBSCANChunk
{
  std::size_t _begin;
  std::size_t _end;
  Box<GeometryTraits::dimension_v<Point>,
      GeometryTraits::coordinate_type_t<Point>>
      _bounds;
};

template <typename Point>
struct StreamingDBSCANPartition
{
  Kokkos::View<Point *, Kokkos::HostSpace> _points;
  Kokkos::View<std::int64_t *, Kokkos::HostSpace> _ids;
  std::vector<StreamingDBSCANChunk<Point>> _chunks;
};

template <typename ExecutionSpace, typename Point>
struct StreamingDBSCANPartitioner
{
  using MemorySpace = typename ExecutionSpace::memory_space;
  using Chunk = StreamingDBSCANChunk<Point>;
  using Bounds = decltype(Chunk::_bounds);
  static constexpr int radix_bins = 256;

  ExecutionSpace _space;
  std::size_t _capacity;
  StreamingDBSCANPartition<Point> &_partition;
  Kokkos::View<Point *, MemorySpace> _batch;

  auto stage(std::size_t begin, std::size_t end) const
  {
    auto const count = std::min(_capacity, end - begin);
    auto batch =
        Kokkos::subview(_batch, Kokkos::make_pair(std::size_t{0}, count));
    Kokkos::deep_copy(_space, batch,
                      Kokkos::subview(_partition._points,
                                      Kokkos::make_pair(begin, begin + count)));
    return batch;
  }

  Bounds bounds(std::size_t begin, std::size_t end) const
  {
    Bounds result;
    for (auto offset = begin; offset < end; offset += _capacity)
    {
      auto const batch = stage(offset, end);
      Bounds batch_bounds;
      Kokkos::parallel_reduce(
          "ArborX::StreamingDBSCAN::partition_bounds",
          Kokkos::RangePolicy(_space, 0, batch.extent_int(0)),
          KOKKOS_LAMBDA(int i, Bounds &update) { expand(update, batch(i)); },
          GeometryReducer<Bounds>(batch_bounds));
      expand(result, batch_bounds);
    }
    return result;
  }

  template <typename Classify>
  auto count(std::size_t begin, std::size_t end, int bins,
             Classify const &classify) const
  {
    Kokkos::View<std::uint64_t *, MemorySpace> counts(
        Kokkos::view_alloc(_space, "ArborX::StreamingDBSCAN::histogram"), bins);
    for (auto offset = begin; offset < end; offset += _capacity)
    {
      auto const batch = stage(offset, end);
      Kokkos::parallel_for(
          "ArborX::StreamingDBSCAN::count_bins",
          Kokkos::RangePolicy(_space, 0, batch.extent_int(0)),
          KOKKOS_LAMBDA(int i) { classify(batch(i), counts); });
    }
    _space.fence();
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, counts);
  }

  template <typename GetBin>
  void scatter(std::vector<std::size_t> const &offsets,
               GetBin const &get_bin) const
  {
    auto const first = offsets.front();
    auto const last = offsets.back();
    auto const size = last - first;
    auto const allocate =
        Kokkos::view_alloc(_space, Kokkos::WithoutInitializing,
                           "ArborX::StreamingDBSCAN::partition");
    auto const allocate_host = Kokkos::view_alloc(
        Kokkos::WithoutInitializing, "ArborX::StreamingDBSCAN::partition");
    decltype(_partition._points) points(allocate_host, size);
    decltype(_partition._ids) ids(allocate_host, size);
    Kokkos::View<std::size_t *, MemorySpace> cursor(allocate, offsets.size());
    Kokkos::View<std::size_t const *, Kokkos::HostSpace,
                 Kokkos::MemoryUnmanaged>
        host_offsets(offsets.data(), offsets.size());
    Kokkos::deep_copy(_space, cursor, host_offsets);
    Kokkos::View<std::size_t *, MemorySpace> destinations(allocate, _capacity);
    auto host_destinations = Kokkos::create_mirror_view(destinations);

    // Return only the permutation. The point payloads already live on the host.
    for (auto begin = first; begin < last; begin += _capacity)
    {
      auto const batch = stage(begin, last);
      Kokkos::parallel_for(
          "ArborX::StreamingDBSCAN::partition_destinations",
          Kokkos::RangePolicy(_space, 0, batch.extent_int(0)),
          KOKKOS_LAMBDA(int i) {
            destinations(i) = Kokkos::atomic_fetch_add(
                &cursor(get_bin(batch(i))), std::size_t{1});
          });
      auto const range = Kokkos::make_pair(std::size_t{0}, batch.extent(0));
      Kokkos::deep_copy(_space, Kokkos::subview(host_destinations, range),
                        Kokkos::subview(destinations, range));
      _space.fence();
      for (std::size_t i = 0; i < batch.extent(0); ++i)
      {
        auto const out = host_destinations(i) - first;
        points(out) = _partition._points(begin + i);
        ids(out) = _partition._ids(begin + i);
      }
    }
    if (size == _partition._points.extent(0))
    {
      _partition._points = points;
      _partition._ids = ids;
    }
    else
    {
      std::copy_n(points.data(), size, _partition._points.data() + first);
      std::copy_n(ids.data(), size, _partition._ids.data() + first);
    }
  }

  void finish(std::size_t begin, std::size_t end,
              Bounds const *coincident_bounds = nullptr) const
  {
    while (begin < end)
    {
      auto const next = begin + std::min(_capacity, end - begin);
      _partition._chunks.push_back(
          {begin, next,
           coincident_bounds ? *coincident_bounds : bounds(begin, next)});
      begin = next;
    }
  }

  void morton(std::size_t begin, std::size_t end, Bounds const &scene,
              int shift) const
  {
    // Our output is consumed in fixed-size chunks. Within any one chunk we
    // do not need to order its Morton keys.
    if (begin == end || begin / _capacity == (end - 1) / _capacity || shift < 0)
      return;

    auto const bin = KOKKOS_LAMBDA(Point const &p)
    {
      return (int)((Experimental::Morton64{}(scene, p) >> shift) & 255u);
    };
    auto const histogram = count(
        begin, end, radix_bins, KOKKOS_LAMBDA(Point const &p, auto counts) {
          Kokkos::atomic_inc(&counts(bin(p)));
        });
    std::vector<std::size_t> offsets(radix_bins + 1);
    offsets[0] = begin;
    std::partial_sum(histogram.data(), histogram.data() + radix_bins,
                     offsets.begin() + 1);
    for (int i = 1; i <= radix_bins; ++i)
      offsets[i] += begin;
    if (std::any_of(histogram.data(), histogram.data() + radix_bins,
                    [&](auto n) { return n == end - begin; }))
      return morton(begin, end, scene, shift - 8);

    scatter(offsets, bin);
    for (int i = 0; i < radix_bins; ++i)
      morton(offsets[i], offsets[i + 1], scene, shift - 8);
  }
};

template <typename ExecutionSpace, typename Primitives>
auto makeStreamingDBSCANPartition(ExecutionSpace const &space,
                                  Primitives const &primitives,
                                  int max_chunk_size)
{
  using Access = AccessValues<Primitives>;
  using InputPoint = typename Access::value_type;
  using Point = ArborX::Point<GeometryTraits::dimension_v<InputPoint>,
                              GeometryTraits::coordinate_type_t<InputPoint>>;
  static_assert(
      Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                 typename Access::memory_space>::accessible);
  Access const input{primitives};
  auto const n = input.size();
  auto const host_alloc = Kokkos::view_alloc(
      Kokkos::WithoutInitializing, "ArborX::StreamingDBSCAN::partition");
  StreamingDBSCANPartition<Point> partition{
      Kokkos::View<Point *, Kokkos::HostSpace>(host_alloc, n),
      Kokkos::View<std::int64_t *, Kokkos::HostSpace>(host_alloc, n),
      {}};
  for (std::size_t i = 0; i < n; ++i)
  {
    partition._points(i) = convert<Point>(input(i));
    partition._ids(i) = static_cast<std::int64_t>(i);
  }
  if (n == 0)
    return partition;

  auto const cap = std::min(n, static_cast<std::size_t>(max_chunk_size));
  Kokkos::View<Point *, typename ExecutionSpace::memory_space> batch(
      Kokkos::view_alloc(space, Kokkos::WithoutInitializing,
                         "ArborX::StreamingDBSCAN::partition_batch"),
      cap);
  StreamingDBSCANPartitioner<ExecutionSpace, Point> partitioner{
      space, cap, partition, batch};
  auto const scene = partitioner.bounds(0, n);
  if (n <= cap || equals(scene.minCorner(), scene.maxCorner()))
    partitioner.finish(0, n, &scene);
  else
  {
    partitioner.morton(0, n, scene, 56);
    partitioner.finish(0, n);
  }
  return partition;
}

} // namespace ArborX::Details

#endif
