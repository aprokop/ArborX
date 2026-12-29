/****************************************************************************
 * Copyright (c) 2025-2026, ArborX authors                                   *
 * All rights reserved.                                                     *
 *                                                                          *
 * This file is part of the ArborX library. ArborX is                       *
 * distributed under a BSD 3-clause license. For the licensing terms see    *
 * the LICENSE file in the top-level directory.                             *
 *                                                                          *
 * SPDX-License-Identifier: BSD-3-Clause                                    *
 ****************************************************************************/

#ifndef ARBORX_DBSCAN_MERGE_HPP
#define ARBORX_DBSCAN_MERGE_HPP

#include <detail/ArborX_UnionFind.hpp>
#include <kokkos_ext/ArborX_KokkosExtKernelStdAlgorithms.hpp>
#include <kokkos_ext/ArborX_KokkosExtStdAlgorithms.hpp>

#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <Kokkos_Sort.hpp>

#include <cstddef>
#include <limits>
#include <ostream>

namespace ArborX::Details
{

struct MergePair
{
  long long from;
  long long to;

private:
  friend KOKKOS_FUNCTION constexpr bool operator<(MergePair const &lhs,
                                                  MergePair const &rhs)
  {
    if (lhs.from < rhs.from)
      return true;
    if (lhs.from == rhs.from)
      return lhs.to < rhs.to;
    return false;
  }
  friend KOKKOS_FUNCTION constexpr bool operator==(MergePair const &lhs,
                                                   MergePair const &rhs)
  {
    return lhs.from == rhs.from && lhs.to == rhs.to;
  }
  friend std::ostream &operator<<(std::ostream &os, MergePair const &mp)
  {
    return os << "{" << mp.from << " -> " << mp.to << "}";
  }
};

// The pair reader lets streamed DBSCAN supply endpoints that have already
// been resolved in its host-backed parent array.
template <typename ExecutionSpace, typename PairAt>
auto dbscanMergePairStars(ExecutionSpace const &space, std::size_t n,
                          PairAt const &pair_at, bool keep_roots)
{
  Kokkos::Profiling::ScopedRegion guard("ArborX::DBSCAN::merge_pairs");

  using MemorySpace = typename ExecutionSpace::memory_space;
  using Pairs = Kokkos::View<MergePair *, MemorySpace>;
  using Labels = Kokkos::View<int *, MemorySpace>;
  using Indices = Kokkos::View<long long *, MemorySpace>;
  if (n == 0)
    return Pairs{};
  if (n > static_cast<std::size_t>(std::numeric_limits<int>::max() / 2))
    Kokkos::abort("Too many DBSCAN merge pairs");

  int const num_pairs = static_cast<int>(n);
  auto const allocation = Kokkos::view_alloc(space, Kokkos::WithoutInitializing,
                                             "ArborX::DBSCAN::merge_pairs");
  auto const pair_policy = Kokkos::RangePolicy(space, 0, num_pairs);
  auto const vertex_policy = Kokkos::RangePolicy(space, 0, 2 * num_pairs);
  Indices unique_vertices(allocation, 2 * num_pairs);
  int num_unique_vertices;
  {
    Indices vertices(allocation, 2 * num_pairs);
    Kokkos::parallel_for(
        "ArborX::DBSCAN::collect_vertices", pair_policy, KOKKOS_LAMBDA(int i) {
          auto const pair = pair_at(i);
          vertices(2 * i) = pair.from;
          vertices(2 * i + 1) = pair.to;
        });
    Kokkos::sort(space, vertices);
    Kokkos::parallel_scan(
        "ArborX::DBSCAN::unique_vertices", vertex_policy,
        KOKKOS_LAMBDA(int i, int &update, bool final) {
          if (i == 0 || vertices(i) != vertices(i - 1))
          {
            if (final)
              unique_vertices(update) = vertices(i);
            ++update;
          }
        },
        num_unique_vertices);
  }
  if (!keep_roots)
    Kokkos::resize(space, unique_vertices, num_unique_vertices);

  Labels labels(allocation, num_unique_vertices);
  KokkosExt::iota(space, labels);
  UnionFind<Labels> union_find(labels);
  Kokkos::parallel_for(
      "ArborX::DBSCAN::union_merge_pairs", pair_policy, KOKKOS_LAMBDA(int i) {
        auto const *first = unique_vertices.data();
        auto const *last = first + num_unique_vertices;
        auto const pair = pair_at(i);
        union_find.merge(KokkosExt::lower_bound(first, last, pair.from) - first,
                         KokkosExt::lower_bound(first, last, pair.to) - first);
      });

  // Emit one star per connected component, ordered by unique source label.
  // A streamed FoF root can have been noise before the witnessed edge.
  Pairs stars(allocation, keep_roots ? num_unique_vertices : num_pairs);
  int num_stars;
  Kokkos::parallel_scan(
      "ArborX::DBSCAN::emit_component_stars",
      Kokkos::RangePolicy(space, 0, num_unique_vertices),
      KOKKOS_LAMBDA(int i, int &update, bool final) {
        int const root = union_find.representative(i);
        if (keep_roots || root != i)
        {
          if (final)
            stars(update) = {unique_vertices(i), unique_vertices(root)};
          ++update;
        }
      },
      num_stars);
  Kokkos::resize(space, stars, num_stars);
  return stars;
}

template <typename ExecutionSpace, typename MergePairs>
void sortAndFilterMergePairs(ExecutionSpace const &space,
                             MergePairs &merge_pairs)
{
  auto const input = merge_pairs;
  merge_pairs = dbscanMergePairStars(
      space, input.size(), KOKKOS_LAMBDA(int i) { return input(i); }, false);
}

template <typename Labels, typename Lookup>
struct DBSCANRelabel
{
  using Label = typename Labels::value_type;

  Labels labels;
  Lookup lookup;

  KOKKOS_FUNCTION void operator()(int i) const
  {
    auto const label = static_cast<Label>(labels(i));
    if (auto const next = lookup(i, label); next != label)
      labels(i) = next;
  }

  KOKKOS_FUNCTION void operator()(int i, int &changed) const
  {
    auto const old = static_cast<Label>(labels(i));
    (*this)(i);
    changed += labels(i) != old;
  }
};

template <typename ExecutionSpace, typename MergePairs, typename Labels>
void relabel(ExecutionSpace const &space, MergePairs const &merge_pairs,
             Labels &labels)
{
  if (merge_pairs.size() == 0)
    return;
  auto const lookup = KOKKOS_LAMBDA(int, long long label)
  {
    auto const *first = merge_pairs.data();
    auto const *last = first + merge_pairs.size();
    while (true)
    {
      auto const *pair = KokkosExt::lower_bound(
          first, last,
          MergePair{label, std::numeric_limits<long long>::lowest()});
      if (pair == last || pair->from != label || pair->to == label)
        return label;
      label = pair->to;
    }
  };
  Kokkos::parallel_for("ArborX::DBSCAN::relabel",
                       Kokkos::RangePolicy(space, 0, labels.size()),
                       DBSCANRelabel{labels, lookup});
}

} // namespace ArborX::Details

#endif
