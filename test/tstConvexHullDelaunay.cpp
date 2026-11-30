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

#include "ArborX_EnableDeviceTypes.hpp" // ARBORX_DEVICE_TYPES
#include "ArborX_BoostGeometryAdapters.hpp"
#include <algorithms/ArborX_ConvexHullDelaunay.hpp>

#include "BoostTest_CUDA_clang_workarounds.hpp"
#include <boost/test/unit_test.hpp>

#include <cmath>
#include <numbers>
#include <vector>

template <typename DeviceType>
void test_convex_hull_and_delaunay()
{
  using ExecutionSpace = typename DeviceType::execution_space;
  using MemorySpace = typename DeviceType::memory_space;
  using Point = ArborX::Point<2, double>;
  using TeamPolicy = Kokkos::TeamPolicy<ExecutionSpace>;
  using MemberType = typename TeamPolicy::member_type;
  using ScratchPoint = Kokkos::View<
      Point *, typename ExecutionSpace::scratch_memory_space,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using ScratchInt = Kokkos::View<
      int *, typename ExecutionSpace::scratch_memory_space,
      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  constexpr int num_cases = 4;
  constexpr int max_points = 16;
  Kokkos::View<Point **, MemorySpace> points("points", num_cases, max_points);
  Kokkos::View<int *, MemorySpace> point_counts("point_counts", num_cases);
  Kokkos::View<Point **, MemorySpace> hulls("hulls", num_cases, max_points);
  Kokkos::View<int **, MemorySpace> hull_indices("hull_indices", num_cases,
                                                max_points);
  Kokkos::View<int *, MemorySpace> hull_counts("hull_counts", num_cases);
  Kokkos::View<Kokkos::Array<int, 3> **, MemorySpace> triangles(
      "triangles", num_cases, max_points);
  Kokkos::View<int *, MemorySpace> triangle_counts("triangle_counts",
                                                   num_cases);

  std::vector<std::vector<Point>> cases{
      {{0., 0.}, {0.5, 0.}, {1., 0.}, {1., 0.5}, {1., 1.}, {0.5, 1.},
       {0., 1.}, {0., 0.5}, {0.25, 0.25}, {0.5, 0.5}, {0.75, 0.3}},
      {},
      {{0., 0.}, {0., 0.}, {2., 0.}, {1., 2.}, {2., 0.}},
      {{0., 0.}, {1., 1.}, {2., 2.}}};
  for (int i = 0; i < 6; ++i)
  {
    double const angle = i * std::numbers::pi_v<double> / 3.;
    cases[1].push_back({std::cos(angle), std::sin(angle)});
  }

  auto host_points = Kokkos::create_mirror_view(points);
  auto host_point_counts = Kokkos::create_mirror_view(point_counts);
  for (int c = 0; c < num_cases; ++c)
  {
    host_point_counts(c) = cases[c].size();
    for (int i = 0; i < host_point_counts(c); ++i)
      host_points(c, i) = cases[c][i];
  }
  Kokkos::deep_copy(points, host_points);
  Kokkos::deep_copy(point_counts, host_point_counts);

  std::size_t const scratch_size =
      2 * ScratchPoint::shmem_size(max_points) +
      ScratchInt::shmem_size(
          max_points + ArborX::Experimental::TeamVectorDelaunay::
                           workspace_int_size(max_points));
  TeamPolicy policy(num_cases, Kokkos::AUTO, 4);
  policy.set_scratch_size(0, Kokkos::PerTeam(scratch_size));

  Kokkos::parallel_for(
      "ArborX::Test::convex_hull_and_delaunay", policy,
      KOKKOS_LAMBDA(MemberType const &member) {
        int const case_id = member.league_rank();
        int const num_points = point_counts(case_id);
        ScratchPoint input(member.team_scratch(0), max_points);
        ScratchPoint hull(member.team_scratch(0), max_points);
        ScratchInt hull_index(member.team_scratch(0), max_points);
        ScratchInt workspace(
            member.team_scratch(0),
            ArborX::Experimental::TeamVectorDelaunay::workspace_int_size(
                max_points));
        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, num_points),
                             [&](int i) { input(i) = points(case_id, i); });
        member.team_barrier();

        int num_hull_points = 0;
        ArborX::Experimental::TeamVectorConvexHull::invoke(
            member, input, num_points, hull, hull_index, num_hull_points);

        auto case_triangles = Kokkos::subview(triangles, case_id, Kokkos::ALL);
        int num_triangles = 0;
        ArborX::Experimental::TeamVectorDelaunay::invoke(
            member, hull, num_hull_points, case_triangles, num_triangles,
            workspace);
        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, num_triangles),
                             [&](int i) {
                               auto triangle = case_triangles(i);
                               case_triangles(i) = {
                                   hull_index(triangle[0]),
                                   hull_index(triangle[1]),
                                   hull_index(triangle[2])};
                             });
        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, num_hull_points),
                             [&](int i) {
                               hulls(case_id, i) = hull(i);
                               hull_indices(case_id, i) = hull_index(i);
                             });
        Kokkos::single(Kokkos::PerTeam(member), [&]() {
          hull_counts(case_id) = num_hull_points;
          triangle_counts(case_id) = num_triangles;
        });
      });
  ExecutionSpace{}.fence();

  auto host_hulls = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), hulls);
  auto host_hull_indices =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), hull_indices);
  auto host_hull_counts =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), hull_counts);
  auto host_triangles =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), triangles);
  auto host_triangle_counts =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), triangle_counts);

  for (int c = 0; c < num_cases; ++c)
  {
    boost::geometry::model::multi_point<Point> boost_points;
    for (Point const &point : cases[c])
      boost_points.push_back(point);
    boost::geometry::model::ring<Point> expected_hull;
    boost::geometry::convex_hull(boost_points, expected_hull);

    boost::geometry::model::ring<Point> actual_hull;
    for (int i = 0; i < host_hull_counts(c); ++i)
    {
      int const original_index = host_hull_indices(c, i);
      BOOST_TEST(original_index >= 0);
      BOOST_TEST(original_index < host_point_counts(c));
      BOOST_TEST(host_hulls(c, i)[0] == cases[c][original_index][0]);
      BOOST_TEST(host_hulls(c, i)[1] == cases[c][original_index][1]);
      actual_hull.push_back(host_hulls(c, i));
    }
    if (host_hull_counts(c) > 0)
      actual_hull.push_back(host_hulls(c, 0));
    BOOST_TEST(std::abs(std::abs(boost::geometry::area(expected_hull)) -
                        std::abs(boost::geometry::area(actual_hull))) < 1e-12);
  }

  BOOST_TEST(host_hull_counts(0) == 4);
  BOOST_TEST(host_triangle_counts(0) == 2);
  BOOST_TEST(host_hull_counts(1) == 6);
  BOOST_TEST(host_triangle_counts(1) == 4);
  BOOST_TEST(host_hull_counts(2) == 3);
  BOOST_TEST(host_triangle_counts(2) == 1);
  BOOST_TEST(host_hull_counts(3) == 2);
  BOOST_TEST(host_triangle_counts(3) == 0);

  double area_sum = 0.;
  auto const cross = [](Point const &o, Point const &a, Point const &b) {
    return (a[0] - o[0]) * (b[1] - o[1]) -
           (a[1] - o[1]) * (b[0] - o[0]);
  };
  for (int t = 0; t < host_triangle_counts(1); ++t)
  {
    auto const triangle = host_triangles(1, t);
    Point const &a = cases[1][triangle[0]];
    Point const &b = cases[1][triangle[1]];
    Point const &c = cases[1][triangle[2]];
    double const area2 = cross(a, b, c);
    BOOST_TEST(area2 > 0.);
    area_sum += 0.5 * area2;
    for (int i = 0; i < host_point_counts(1); ++i)
    {
      if (i == triangle[0] || i == triangle[1] || i == triangle[2])
        continue;
      BOOST_TEST(ArborX::Experimental::in_circle(a, b, c, cases[1][i]) <=
                 1e-10);
    }
  }
  BOOST_TEST(std::abs(area_sum - 3. * std::sqrt(3.) / 2.) < 1e-12);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(convex_hull_and_delaunay, DeviceType,
                              ARBORX_DEVICE_TYPES)
{
  test_convex_hull_and_delaunay<DeviceType>();
}
