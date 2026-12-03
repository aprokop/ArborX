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
#include <algorithms/ArborX_ConvexHull.hpp>

#include "BoostTest_CUDA_clang_workarounds.hpp"
#include <boost/test/unit_test.hpp>

#include <cmath>
#include <numbers>
#include <vector>

namespace tt = boost::test_tools;

using Point = ArborX::Point<2, double>;

std::vector<int> convex_hull_indices(std::vector<Point> const &points_host)
{
  if (points_host.empty())
    return {};

  using ExecutionSpace = Kokkos::DefaultExecutionSpace;
  using MemorySpace = typename ExecutionSpace::memory_space;

  ExecutionSpace space;

  int const n = points_host.size();

  Kokkos::View<Point *, MemorySpace> points("Testing::points", n);
  Kokkos::deep_copy(
      space, points,
      Kokkos::View<Point *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
          points_host.data(), n));

  using MemberType = typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;
  Kokkos::TeamPolicy policy(space, 1, Kokkos::AUTO, 4);

  Kokkos::View<int *, MemorySpace> hull_indices("Testing::hull_indices", n);
  Kokkos::View<int, MemorySpace> hull_count("Testing::hull_count");
  Kokkos::parallel_for(
      "ArborX::Testing::convex_hull_indices", policy,
      KOKKOS_LAMBDA(MemberType const &member) {
        int n_hull;
        ArborX::Experimental::TeamVectorConvexHull::invoke(
            member, points, n, hull_indices, n_hull);
        Kokkos::single(Kokkos::PerTeam(member),
                       [&]() { hull_count() = n_hull; });
      });

  std::vector<int> hull_indices_host(count());
  Kokkos::deep_copy(space, hull_indices_host,
                    Kokkos::subview(hull_indices, std::make_pair(0, count())));
  space.fence();
}

BOOST_AUTO_TEST_CASE_TEMPLATE(convex_hull, DeviceType, ARBORX_DEVICE_TYPES)
{
  std::vector<Point> points_ref;
  std::vector<int> indices_ref;

  points_ref = {};
  indices_ref = {};
  BOOST_TEST(convex_hull_indices(points) == indices_ref, tt::per_element());

  points_ref = {{0, 0}, {1, 1}, {2, 2}};
  indices_ref = {0, 2};
  BOOST_TEST(convex_hull_indices(points) == indices_ref, tt::per_element());

  points.clear();
  for (int i = 0; i < 6; ++i)
  {
    double const angle = i * std::numbers::pi_v<float> / 3;
    points.emplace_back(std::cos(angle), std::sin(angle));
  }
  indices_ref = {0, 1, 2, 3, 4, 5};
  BOOST_TEST(convex_hull_indices(points) == indices_ref, tt::per_element());

  points_ref = {{0, 0},       {0.5, 0},   {1, 0},     {1, 0.5},
                {1, 1},       {0.5, 1},   {0, 1},     {0, 0.5},
                {0.25, 0.25}, {0.5, 0.5}, {0.75, 0.3}};
  indices_ref = {0, 2, 4, 6};
  BOOST_TEST(convex_hull_indices(points) == indices_ref, tt::per_element());

  points_ref = {{0, 0}, {0, 0}, {2, 0}, {1, 2}, {2, 0}},
  indices_ref = {0, 1, 2, 3, 4, 5};
  BOOST_TEST(convex_hull_indices(points) == indices_ref, tt::per_element());
}
