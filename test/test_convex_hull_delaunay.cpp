#include "ArborX_ConvexHullDelaunay.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using ArborX::Point;
using ArborX::Experimental::cross2d;
using ArborX::Experimental::in_circle;
using ArborX::Experimental::TeamVectorConvexHull;
using ArborX::Experimental::TeamVectorDelaunay;

double polygon_area(std::vector<Point<2, double>> const &poly) {
  double area = 0.0;
  int n = static_cast<int>(poly.size());
  for (int i = 0; i < n; ++i) {
    int j = (i + 1) % n;
    area += poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1];
  }
  return 0.5 * std::abs(area);
}

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);

  using ExecSpace = Kokkos::DefaultExecutionSpace;
  using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
  using MemberType = TeamPolicy::member_type;
  using ScratchPts =
      Kokkos::View<Point<2, double> *, ExecSpace::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using ScratchInt = Kokkos::View<int *, ExecSpace::scratch_memory_space,
                                  Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  constexpr int num_cases = 4;
  constexpr int max_pts = 16;

  Kokkos::View<Point<2, double> **, ExecSpace> d_pts("pts", num_cases, max_pts);
  Kokkos::View<int *, ExecSpace> d_counts("counts", num_cases);
  Kokkos::View<Point<2, double> **, ExecSpace> d_hulls("hulls", num_cases,
                                                       max_pts);
  Kokkos::View<int **, ExecSpace> d_hull_indices("hull_indices", num_cases,
                                                 max_pts);
  Kokkos::View<int *, ExecSpace> d_hull_counts("hull_counts", num_cases);
  Kokkos::View<Kokkos::Array<int, 3> **, ExecSpace> d_tris("tris", num_cases,
                                                           max_pts);
  Kokkos::View<int *, ExecSpace> d_tri_counts("tri_counts", num_cases);

  auto h_pts = Kokkos::create_mirror_view(d_pts);
  auto h_counts = Kokkos::create_mirror_view(d_counts);

  // Case 0: Unit square + collinear midpoints + interior points -> 4 hull pts, 2 tris
  std::vector<Point<2, double>> c0 = {
      {0.0, 0.0}, {0.5, 0.0}, {1.0, 0.0}, {1.0, 0.5},
      {1.0, 1.0}, {0.5, 1.0}, {0.0, 1.0}, {0.0, 0.5},
      {0.25, 0.25}, {0.5, 0.5}, {0.75, 0.3}
  };
  h_counts(0) = c0.size();
  for (size_t i = 0; i < c0.size(); ++i) h_pts(0, i) = c0[i];

  // Case 1: Regular hexagon (all 6 vertices cocyclic) -> 6 hull pts, 4 tris
  h_counts(1) = 6;
  for (int i = 0; i < 6; ++i) {
    double angle = i * M_PI / 3.0;
    h_pts(1, i) = Point<2, double>{std::cos(angle), std::sin(angle)};
  }

  // Case 2: Triangle with duplicate vertices -> 3 hull pts, 1 tri
  std::vector<Point<2, double>> c2 = {
      {0.0, 0.0}, {0.0, 0.0}, {2.0, 0.0}, {1.0, 2.0}, {2.0, 0.0}
  };
  h_counts(2) = c2.size();
  for (size_t i = 0; i < c2.size(); ++i) h_pts(2, i) = c2[i];

  // Case 3: Purely collinear segment -> 2 hull pts, 0 tris
  std::vector<Point<2, double>> c3 = {{0.0, 0.0}, {1.0, 1.0}, {2.0, 2.0}};
  h_counts(3) = c3.size();
  for (size_t i = 0; i < c3.size(); ++i) h_pts(3, i) = c3[i];

  Kokkos::deep_copy(d_pts, h_pts);
  Kokkos::deep_copy(d_counts, h_counts);

  size_t scratch_bytes =
      2 * ScratchPts::shmem_size(max_pts) +
      ScratchInt::shmem_size(max_pts +
                             TeamVectorDelaunay::workspace_int_size(max_pts));

  TeamPolicy policy(num_cases, Kokkos::AUTO, 4);
  policy.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes));

  Kokkos::parallel_for(
      "TestConvexHullAndDelaunay", policy,
      KOKKOS_LAMBDA(MemberType const &member) {
        int id = member.league_rank();
        int n = d_counts(id);

        ScratchPts s_pts(member.team_scratch(0), max_pts);
        ScratchPts s_hull(member.team_scratch(0), max_pts);
        ScratchInt s_hull_idx(member.team_scratch(0), max_pts);
        ScratchInt s_work(member.team_scratch(0),
                          TeamVectorDelaunay::workspace_int_size(max_pts));

        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n),
                             [&](int i) { s_pts(i) = d_pts(id, i); });
        member.team_barrier();

        // Step 1: Separate Convex Hull Kernel with index mapping
        int h_count = 0;
        TeamVectorConvexHull::invoke(member, s_pts, n, s_hull, s_hull_idx,
                                     h_count);

        // Step 2: Separate Delaunay Triangulation Kernel
        int tri_count = 0;
        auto out_tris = Kokkos::subview(d_tris, id, Kokkos::ALL);
        TeamVectorDelaunay::invoke(member, s_hull, h_count, out_tris, tri_count,
                                   s_work);

        // Step 3: Remap triangles to original input indices
        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, tri_count),
                             [&](int t) {
                               auto tri = out_tris(t);
                               out_tris(t) = Kokkos::Array<int, 3>{
                                   s_hull_idx(tri[0]), s_hull_idx(tri[1]),
                                   s_hull_idx(tri[2])};
                             });

        // Copy hull and index mapping to global memory for host verification
        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, h_count),
                             [&](int i) {
                               d_hulls(id, i) = s_hull(i);
                               d_hull_indices(id, i) = s_hull_idx(i);
                             });

        Kokkos::single(Kokkos::PerTeam(member), [&]() {
          d_hull_counts(id) = h_count;
          d_tri_counts(id) = tri_count;
        });
      });

  Kokkos::fence();

  auto h_hulls =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_hulls);
  auto h_hull_indices =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_hull_indices);
  auto h_hull_counts =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_hull_counts);
  auto h_tris = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_tris);
  auto h_tri_counts =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_tri_counts);

  // Verify index mapping invariant across all cases
  for (int c = 0; c < num_cases; ++c) {
    for (int j = 0; j < h_hull_counts(c); ++j) {
      int orig_idx = h_hull_indices(c, j);
      assert(orig_idx >= 0 && orig_idx < h_counts(c));
      assert(h_hulls(c, j)[0] == h_pts(c, orig_idx)[0]);
      assert(h_hulls(c, j)[1] == h_pts(c, orig_idx)[1]);
    }
  }

  // Verify Case 0 (Unit Square)
  assert(h_hull_counts(0) == 4);
  assert(h_tri_counts(0) == 2);
  for (int t = 0; t < h_tri_counts(0); ++t) {
    auto tri = h_tris(0, t);
    double area2 = cross2d(h_pts(0, tri[0]), h_pts(0, tri[1]), h_pts(0, tri[2]));
    assert(area2 > 0.0);
  }

  // Verify Case 1 (Hexagon: area conservation + Delaunay empty circumcircle)
  assert(h_hull_counts(1) == 6);
  assert(h_tri_counts(1) == 4);
  std::vector<Point<2, double>> hex_hull(6);
  for (int i = 0; i < 6; ++i) hex_hull[i] = h_hulls(1, i);
  double tri_area_sum = 0.0;
  for (int t = 0; t < h_tri_counts(1); ++t) {
    auto tri = h_tris(1, t);
    tri_area_sum += 0.5 * cross2d(h_pts(1, tri[0]), h_pts(1, tri[1]),
                                  h_pts(1, tri[2]));
    for (int k = 0; k < 6; ++k) {
      if (k == tri[0] || k == tri[1] || k == tri[2]) continue;
      assert(in_circle(h_pts(1, tri[0]), h_pts(1, tri[1]), h_pts(1, tri[2]),
                       h_pts(1, k)) <= 1e-10);
    }
  }
  assert(std::abs(tri_area_sum - polygon_area(hex_hull)) < 1e-12);

  // Verify Case 2 (Duplicates) & Case 3 (Collinear line)
  assert(h_hull_counts(2) == 3 && h_tri_counts(2) == 1);
  assert(h_hull_counts(3) == 2 && h_tri_counts(3) == 0);

  std::cout << "All ArborX convex hull & Delaunay tests passed!\n";
  return 0;
}
