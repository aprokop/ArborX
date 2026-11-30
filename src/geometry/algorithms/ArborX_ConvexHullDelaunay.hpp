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

#pragma once

#include <ArborX_Box.hpp>
#include <ArborX_GeometryTraits.hpp>
#include <ArborX_Point.hpp>
#include <algorithms/ArborX_Distance.hpp>
#include <algorithms/ArborX_Expand.hpp>
#include <algorithms/ArborX_Reducer.hpp>
#include <Kokkos_Core.hpp>
#include <climits>

namespace ArborX::Experimental {

template <typename Real>
KOKKOS_INLINE_FUNCTION Real cross2d(Point<2, Real> const &o,
                                    Point<2, Real> const &a,
                                    Point<2, Real> const &b) {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

template <typename Real>
KOKKOS_INLINE_FUNCTION Real in_circle(Point<2, Real> const &a,
                                      Point<2, Real> const &b,
                                      Point<2, Real> const &c,
                                      Point<2, Real> const &d) {
  Real ax = a[0] - d[0], ay = a[1] - d[1];
  Real bx = b[0] - d[0], by = b[1] - d[1];
  Real cx = c[0] - d[0], cy = c[1] - d[1];
  return (ax * ax + ay * ay) * (bx * cy - cx * by) -
         (bx * bx + by * by) * (ax * cy - cx * ay) +
         (cx * cx + cy * cy) * (ax * by - bx * ay);
}

template <class PtsView>
struct LeftmostReducer {
  using reducer = LeftmostReducer;
  using value_type = int;
  using result_view_type =
      Kokkos::View<value_type, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  value_type *value;
  PtsView pts;
  KOKKOS_INLINE_FUNCTION LeftmostReducer(value_type &val, PtsView const &pts_)
      : value(&val), pts(pts_) {}

  KOKKOS_INLINE_FUNCTION static bool better(PtsView const &pts, int candidate,
                                            int current) {
    auto const a = pts(candidate);
    auto const b = pts(current);
    return a[0] < b[0] ||
           (a[0] == b[0] &&
            (a[1] < b[1] || (a[1] == b[1] && candidate < current)));
  }

  KOKKOS_INLINE_FUNCTION void join(value_type &dst,
                                   value_type const &src) const {
    if (src != -1 && (dst == -1 || better(pts, src, dst))) {
      dst = src;
    }
  }

  KOKKOS_INLINE_FUNCTION void init(value_type &val) const { val = -1; }

  KOKKOS_INLINE_FUNCTION value_type &reference() const { return *value; }
  KOKKOS_INLINE_FUNCTION bool references_scalar() const { return true; }
};

template <class PtsView, typename Real>
struct NextVertexReducer {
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
      : value(&val), pts(pts_), p(p_) {}

  KOKKOS_INLINE_FUNCTION static bool better(PtsView const &pts, int p,
                                            int candidate, int current) {
    auto const origin = pts(p);
    Real const c = cross2d(origin, pts(current), pts(candidate));
    if (c != Real(0)) return c < Real(0);
    Real const candidate_dist = ArborX::distance(origin, pts(candidate));
    Real const current_dist = ArborX::distance(origin, pts(current));
    return candidate_dist > current_dist ||
           (candidate_dist == current_dist && candidate < current);
  }

  KOKKOS_INLINE_FUNCTION void join(value_type &dst,
                                   value_type const &src) const {
    if (src != -1 &&
        (dst == -1 || better(pts, p, src, dst))) {
      dst = src;
    }
  }

  KOKKOS_INLINE_FUNCTION void init(value_type &val) const { val = -1; }
  KOKKOS_INLINE_FUNCTION value_type &reference() const { return *value; }
  KOKKOS_INLINE_FUNCTION bool references_scalar() const { return true; }
};

// =============================================================================
// Kernel 1: TeamVector 2D Convex Hull with Original Index Mapping
// =============================================================================
struct TeamVectorConvexHull {
  template <class MemberType, class PtsView, class HullView, class IndexView,
            typename Real = GeometryTraits::coordinate_type_t<
                typename PtsView::value_type>>
  KOKKOS_INLINE_FUNCTION static void invoke(MemberType const &member,
                                            PtsView const &pts, int n,
                                            HullView const &hull,
                                            IndexView const &hull_indices,
                                            int &h_count,
                                            Real rel_tol = Real(1e-12)) {
    h_count = 0;
    if (n <= 0) return;

    // 1. Compute bounding box using ArborX::Box<2, Real> across TeamVectorRange
    Box<2, Real> bbox;
    Kokkos::parallel_reduce(
        Kokkos::TeamVectorRange(member, n),
        [&](int i, Box<2, Real> &upd) { Details::expand(upd, pts(i)); },
        Details::GeometryReducer<Box<2, Real>>(bbox));

    Real const diag = ArborX::distance(bbox.minCorner(), bbox.maxCorner());

    if (diag <= Real(0)) {
      Kokkos::single(Kokkos::PerTeam(member), [&]() {
        hull(0) = pts(0);
        hull_indices(0) = 0;
      });
      h_count = 1;
      member.team_barrier();
      return;
    }

    Real const eps_dist = rel_tol * diag;
    // 2. Find leftmost starting vertex across TeamVectorRange
    int leftmost = -1;
    Kokkos::parallel_reduce(
        Kokkos::TeamVectorRange(member, n),
        [&](int i, int &upd) {
          if (upd == -1 || LeftmostReducer<PtsView>::better(pts, i, upd))
            upd = i;
        },
        LeftmostReducer<PtsView>(leftmost, pts));

    int p = leftmost;

    // 3. Wrap counter-clockwise and record both coordinates and original index
    do {
      Kokkos::single(Kokkos::PerTeam(member), [&]() {
        hull(h_count) = pts(p);
        hull_indices(h_count) = p;
      });
      h_count++;

      auto pt_p = pts(p);
      int next_q = -1;

      Kokkos::parallel_reduce(
          Kokkos::TeamVectorRange(member, n),
          [&](int i, int &best_q) {
            if (i == p || ArborX::distance(pt_p, pts(i)) <= eps_dist) return;
            if (best_q == -1 ||
                NextVertexReducer<PtsView, Real>::better(pts, p, i, best_q)) {
              best_q = i;
            }
          },
          NextVertexReducer<PtsView, Real>(next_q, pts, p));

      if (next_q == -1) break;
      p = next_q;
    } while (p != leftmost && h_count < n);

    member.team_barrier();
  }
};

// =============================================================================
// Kernel 2: TeamVector 2D Delaunay Triangulation of a CCW Convex Hull
// =============================================================================
struct TeamVectorDelaunay {
  KOKKOS_INLINE_FUNCTION static int workspace_int_size(int max_h) {
    return 2 * max_h; // prev, next
  }

  template <class MemberType, class HullView, class TriView, class WorkIntView,
            typename Real = GeometryTraits::coordinate_type_t<
                typename HullView::value_type>>
  KOKKOS_INLINE_FUNCTION static void invoke(MemberType const &member,
                                            HullView const &hull, int h_count,
                                            TriView const &tris, int &tri_count,
                                            WorkIntView const &work_int,
                                            Real rel_tol = Real(1e-12)) {
    tri_count = 0;
    if (h_count < 3) return;

    Box<2, Real> bbox;
    Kokkos::parallel_reduce(
        Kokkos::TeamVectorRange(member, h_count),
        [&](int i, Box<2, Real> &upd) { Details::expand(upd, hull(i)); },
        Details::GeometryReducer<Box<2, Real>>(bbox));

    Real dx = bbox.maxCorner()[0] - bbox.minCorner()[0];
    Real dy = bbox.maxCorner()[1] - bbox.minCorner()[1];
    Real diag_sq = dx * dx + dy * dy;
    Real eps_incircle = rel_tol * diag_sq * diag_sq;

    auto prev = Kokkos::subview(work_int, Kokkos::make_pair(0, h_count));
    auto next =
        Kokkos::subview(work_int, Kokkos::make_pair(h_count, 2 * h_count));

    Kokkos::parallel_for(Kokkos::TeamVectorRange(member, h_count), [&](int i) {
      prev(i) = (i - 1 + h_count) % h_count;
      next(i) = (i + 1) % h_count;
    });
    member.team_barrier();

    int remaining = h_count;
    while (remaining > 3) {
      int ear_idx = INT_MAX;

      Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(member, h_count),
          [&](int i, int &min_ear) {
            if (prev(i) == -1) return;
            int vp = prev(i);
            int vn = next(i);
            auto pt_vp = hull(vp);
            auto pt_i = hull(i);
            auto pt_vn = hull(vn);

            int violations = 0;
            Kokkos::parallel_reduce(
                Kokkos::ThreadVectorRange(member, h_count),
                [&](int k, int &v_sum) {
                  if (k != vp && k != i && k != vn) {
                    if (in_circle(pt_vp, pt_i, pt_vn, hull(k)) > eps_incircle) {
                      v_sum += 1;
                    }
                  }
                },
                violations);

            if (violations == 0 && i < min_ear) {
              min_ear = i;
            }
          },
          Kokkos::Min<int>(ear_idx));

      if (ear_idx == INT_MAX) {
        Kokkos::parallel_reduce(
            Kokkos::TeamVectorRange(member, h_count),
            [&](int i, int &min_act) {
              if (prev(i) != -1 && i < min_act) min_act = i;
            },
            Kokkos::Min<int>(ear_idx));
      }

      Kokkos::single(Kokkos::PerTeam(member), [&]() {
        int vp = prev(ear_idx);
        int vn = next(ear_idx);
        tris(tri_count) = Kokkos::Array<int, 3>{vp, ear_idx, vn};
        next(vp) = vn;
        prev(vn) = vp;
        prev(ear_idx) = -1;
      });

      tri_count++;
      remaining--;
      member.team_barrier();
    }

    int last_v = INT_MAX;
    Kokkos::parallel_reduce(
        Kokkos::TeamVectorRange(member, h_count),
        [&](int i, int &min_act) {
          if (prev(i) != -1 && i < min_act) min_act = i;
        },
        Kokkos::Min<int>(last_v));

    Kokkos::single(Kokkos::PerTeam(member), [&]() {
      tris(tri_count) =
          Kokkos::Array<int, 3>{prev(last_v), last_v, next(last_v)};
    });
    tri_count++;
    member.team_barrier();
  }
};

} // namespace ArborX::Experimental
