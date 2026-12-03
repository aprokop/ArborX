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
#ifndef ARBORX_GEOMETRY_CONVEX_HULL_HPP
#define ARBORX_GEOMETRY_CONVEX_HULL_HPP

#include <ArborX_Box.hpp>
#include <ArborX_GeometryTraits.hpp>
#include <ArborX_Point.hpp>
#include <algorithms/ArborX_Distance.hpp>
#include <algorithms/ArborX_Expand.hpp>
#include <algorithms/ArborX_Reducer.hpp>

#include <Kokkos_Core.hpp>

#include <climits>

namespace ArborX::Experimental
{

template <typename Coordinate>
KOKKOS_INLINE_FUNCTION Coordinate cross2d(Point<2, Coordinate> const &o,
                                          Point<2, Coordinate> const &a,
                                          Point<2, Coordinate> const &b)
{
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

template <class Points>
struct LeftmostReducer
{
  using reducer = LeftmostReducer;
  using value_type = int;
  using result_view_type =
      Kokkos::View<value_type, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  value_type *value;
  Points pts;
  KOKKOS_INLINE_FUNCTION LeftmostReducer(value_type &val, Points const &pts_)
      : value(&val)
      , pts(pts_)
  {}

  KOKKOS_INLINE_FUNCTION static bool better(Points const &pts, int candidate,
                                            int current)
  {
    auto const a = pts(candidate);
    auto const b = pts(current);
    return a[0] < b[0] ||
           (a[0] == b[0] &&
            (a[1] < b[1] || (a[1] == b[1] && candidate < current)));
  }

  KOKKOS_INLINE_FUNCTION void join(value_type &dst, value_type const &src) const
  {
    if (src != -1 && (dst == -1 || better(pts, src, dst)))
    {
      dst = src;
    }
  }

  KOKKOS_INLINE_FUNCTION void init(value_type &val) const { val = -1; }

  KOKKOS_INLINE_FUNCTION value_type &reference() const { return *value; }
  KOKKOS_INLINE_FUNCTION bool references_scalar() const { return true; }
};

template <class PtsView, typename Coordinate>
struct NextVertexReducer
{
  using reducer = NextVertexReducer;
  using value_type = int;
  using result_view_type =
      Kokkos::View<value_type, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  value_type *value;
  PtsView pts;
  int p;

  KOKKOS_INLINE_FUNCTION NextVertexReducer(value_type &val, PtsView const &pts_,
                                           int p_)
      : value(&val)
      , pts(pts_)
      , p(p_)
  {}

  KOKKOS_INLINE_FUNCTION static bool better(PtsView const &pts, int p,
                                            int candidate, int current)
  {
    auto const origin = pts(p);
    Coordinate const c = cross2d(origin, pts(current), pts(candidate));
    if (c != Coordinate(0))
      return c < Coordinate(0);
    Coordinate const candidate_dist = ArborX::distance(origin, pts(candidate));
    Coordinate const current_dist = ArborX::distance(origin, pts(current));
    return candidate_dist > current_dist ||
           (candidate_dist == current_dist && candidate < current);
  }

  KOKKOS_INLINE_FUNCTION void join(value_type &dst, value_type const &src) const
  {
    if (src != -1 && (dst == -1 || better(pts, p, src, dst)))
    {
      dst = src;
    }
  }

  KOKKOS_INLINE_FUNCTION void init(value_type &val) const { val = -1; }
  KOKKOS_INLINE_FUNCTION value_type &reference() const { return *value; }
  KOKKOS_INLINE_FUNCTION bool references_scalar() const { return true; }
};

struct TeamVectorConvexHull
{
  template <typename MemberType, typename Points, typename Index>
  KOKKOS_FUNCTION static void invoke(MemberType const &member,
                                     Points const &points, int n,
                                     Index const &hull_indices, int &n_hull)
  {
    using Point = typename Points::value_type;

    static_assert(GeometryTraits::is_point_v<Point>);
    static_assert(GeometryTraits::dimension_v<Point> == 2);

    using Coordinate = typename GeometryTraits::coordinate_type_t<Point>;
    using Box = Box<2, Coordinate>;

    n_hull = 0;
    if (n <= 0)
      return;

    Box bbox;
    Kokkos::parallel_reduce(
        Kokkos::TeamVectorRange(member, n),
        [&](int i, Box &upd) { Details::expand(upd, points(i)); },
        Details::GeometryReducer<Box>(bbox));

    auto const diag = ArborX::distance(bbox.minCorner(), bbox.maxCorner());

    if (diag <= 0)
    {
      Kokkos::single(Kokkos::PerTeam(member), [&]() { hull_indices(0) = 0; });
      n_hull = 1;
      member.team_barrier();
      return;
    }

    // 2. Find leftmost starting vertex across TeamVectorRange
    int leftmost = -1;
    Kokkos::parallel_reduce(
        Kokkos::TeamVectorRange(member, n),
        [&](int i, int &upd) {
          if (upd == -1 || LeftmostReducer<Points>::better(points, i, upd))
            upd = i;
        },
        LeftmostReducer<Points>(leftmost, points));

    // 3. Wrap counter-clockwise and record both coordinates and original index
    int p = leftmost;
    do
    {
      Kokkos::single(Kokkos::PerTeam(member),
                     [&]() { hull_indices(n_hull) = p; });
      n_hull++;

      auto point = points(p);
      int next_q = -1;

      Kokkos::parallel_reduce(
          Kokkos::TeamVectorRange(member, n),
          [&](int i, int &best_q) {
            if (i == p || is_equal(point, points(i)))
              return;
            if (best_q == -1 || NextVertexReducer<Points, Coordinate>::better(
                                    points, p, i, best_q))
            {
              best_q = i;
            }
          },
          NextVertexReducer<Points, Coordinate>(next_q, points, p));

      if (next_q == -1)
        break;
      p = next_q;
    } while (p != leftmost && n_hull < n);

    member.team_barrier();
  }
};

} // namespace ArborX::Experimental

#endif
