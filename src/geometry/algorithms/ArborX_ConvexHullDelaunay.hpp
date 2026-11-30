#pragma once

#include <ArborX_Box.hpp>
#include <ArborX_Point.hpp>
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
KOKKOS_INLINE_FUNCTION Real dist_sq(Point<2, Real> const &a,
                                    Point<2, Real> const &b) {
  Real dx = a[0] - b[0];
  Real dy = a[1] - b[1];
  return dx * dx + dy * dy;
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

// Custom reducer wrapping ArborX::Box<2, Real>
template <typename Real>
struct Box2DReducer {
  using reducer = Box2DReducer;
  using value_type = Box<2, Real>;
  using result_view_type =
      Kokkos::View<value_type, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  value_type *value;
  KOKKOS_INLINE_FUNCTION Box2DReducer(value_type &val) : value(&val) {}

  KOKKOS_INLINE_FUNCTION void join(value_type &dst,
                                   value_type const &src) const {
    Details::expand(dst, src);
  }

  KOKKOS_INLINE_FUNCTION void init(value_type &val) const {
    val = Box<2, Real>{};
  }

  KOKKOS_INLINE_FUNCTION value_type &reference() const { return *value; }
  KOKKOS_INLINE_FUNCTION bool references_scalar() const { return true; }
};

template <typename Real>
struct LeftmostVal {
  Point<2, Real> pt;
  int idx;
};

template <typename Real>
struct LeftmostReducer {
  using reducer = LeftmostReducer;
  using value_type = LeftmostVal<Real>;
  using result_view_type =
      Kokkos::View<value_type, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  value_type *value;
  Real tol_x;
  KOKKOS_INLINE_FUNCTION LeftmostReducer(value_type &val, Real tx)
      : value(&val), tol_x(tx) {}

  KOKKOS_INLINE_FUNCTION void join(value_type &dst,
                                   value_type const &src) const {
    if (src.idx == -1) return;
    if (dst.idx == -1 || src.pt[0] < dst.pt[0] - tol_x ||
        (Kokkos::abs(src.pt[0] - dst.pt[0]) <= tol_x &&
         src.pt[1] < dst.pt[1])) {
      dst = src;
    }
  }

  KOKKOS_INLINE_FUNCTION void init(value_type &val) const {
    val.pt = Point<2, Real>{Kokkos::Experimental::finite_max_v<Real>,
                            Kokkos::Experimental::finite_max_v<Real>};
    val.idx = -1;
  }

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
  Real eps_cross;

  KOKKOS_INLINE_FUNCTION NextVertexReducer(value_type &val, PtsView const &pts_,
                                           int p_, Real eps_c)
      : value(&val), pts(pts_), p(p_), eps_cross(eps_c) {}

  KOKKOS_INLINE_FUNCTION void join(value_type &dst,
                                   value_type const &src) const {
    if (src == -1) return;
    if (dst == -1) {
      dst = src;
      return;
    }
    auto pt_p = pts(p);
    auto pt_dst = pts(dst);
    auto pt_src = pts(src);
    Real c = cross2d(pt_p, pt_dst, pt_src);
    if (c < -eps_cross ||
        (Kokkos::abs(c) <= eps_cross &&
         dist_sq(pt_p, pt_src) > dist_sq(pt_p, pt_dst))) {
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
            typename Real = typename PtsView::value_type::value_type>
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
        Box2DReducer<Real>(bbox));

    Real dx = bbox.maxCorner()[0] - bbox.minCorner()[0];
    Real dy = bbox.maxCorner()[1] - bbox.minCorner()[1];
    Real diag_sq = dx * dx + dy * dy;

    if (diag_sq <= Real(0)) {
      Kokkos::single(Kokkos::PerTeam(member), [&]() {
        hull(0) = pts(0);
        hull_indices(0) = 0;
      });
      h_count = 1;
      member.team_barrier();
      return;
    }

    Real diag = Kokkos::sqrt(diag_sq);
    Real eps_x = rel_tol * diag;
    Real eps_dist_sq = rel_tol * rel_tol * diag_sq;
    Real eps_cross = rel_tol * diag_sq;

    // 2. Find leftmost starting vertex across TeamVectorRange
    LeftmostVal<Real> start_val;
    Kokkos::parallel_reduce(
        Kokkos::TeamVectorRange(member, n),
        [&](int i, LeftmostVal<Real> &upd) {
          auto pt = pts(i);
          if (upd.idx == -1 || pt[0] < upd.pt[0] - eps_x ||
              (Kokkos::abs(pt[0] - upd.pt[0]) <= eps_x &&
               pt[1] < upd.pt[1])) {
            upd = LeftmostVal<Real>{pt, i};
          }
        },
        LeftmostReducer<Real>(start_val, eps_x));

    int leftmost = start_val.idx;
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
            if (i == p || dist_sq(pt_p, pts(i)) <= eps_dist_sq) return;
            if (best_q == -1) {
              best_q = i;
              return;
            }
            Real c = cross2d(pt_p, pts(best_q), pts(i));
            if (c < -eps_cross ||
                (Kokkos::abs(c) <= eps_cross &&
                 dist_sq(pt_p, pts(i)) > dist_sq(pt_p, pts(best_q)))) {
              best_q = i;
            }
          },
          NextVertexReducer<PtsView, Real>(next_q, pts, p, eps_cross));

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
    return 3 * max_h; // prev, next, active
  }

  template <class MemberType, class HullView, class TriView, class WorkIntView,
            typename Real = typename HullView::value_type::value_type>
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
        Box2DReducer<Real>(bbox));

    Real dx = bbox.maxCorner()[0] - bbox.minCorner()[0];
    Real dy = bbox.maxCorner()[1] - bbox.minCorner()[1];
    Real diag_sq = dx * dx + dy * dy;
    Real eps_incircle = rel_tol * diag_sq * diag_sq;

    auto prev = Kokkos::subview(work_int, Kokkos::make_pair(0, h_count));
    auto next =
        Kokkos::subview(work_int, Kokkos::make_pair(h_count, 2 * h_count));
    auto active =
        Kokkos::subview(work_int, Kokkos::make_pair(2 * h_count, 3 * h_count));

    Kokkos::parallel_for(Kokkos::TeamVectorRange(member, h_count), [&](int i) {
      prev(i) = (i - 1 + h_count) % h_count;
      next(i) = (i + 1) % h_count;
      active(i) = 1;
    });
    member.team_barrier();

    int remaining = h_count;
    while (remaining > 3) {
      int ear_idx = INT_MAX;

      Kokkos::parallel_reduce(
          Kokkos::TeamThreadRange(member, h_count),
          [&](int i, int &min_ear) {
            if (!active(i)) return;
            int vp = prev(i);
            int vn = next(i);
            auto pt_vp = hull(vp);
            auto pt_i = hull(i);
            auto pt_vn = hull(vn);

            int violations = 0;
            Kokkos::parallel_reduce(
                Kokkos::ThreadVectorRange(member, h_count),
                [&](int k, int &v_sum) {
                  if (active(k) && k != vp && k != i && k != vn) {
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
              if (active(i) && i < min_act) min_act = i;
            },
            Kokkos::Min<int>(ear_idx));
      }

      Kokkos::single(Kokkos::PerTeam(member), [&]() {
        int vp = prev(ear_idx);
        int vn = next(ear_idx);
        tris(tri_count) = Kokkos::Array<int, 3>{vp, ear_idx, vn};
        active(ear_idx) = 0;
        next(vp) = vn;
        prev(vn) = vp;
      });

      tri_count++;
      remaining--;
      member.team_barrier();
    }

    int last_v = INT_MAX;
    Kokkos::parallel_reduce(
        Kokkos::TeamVectorRange(member, h_count),
        [&](int i, int &min_act) {
          if (active(i) && i < min_act) min_act = i;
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
