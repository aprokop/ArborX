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

#include "ArborXTest_StdVectorToKokkosView.hpp"
#include "ArborX_EnableDeviceTypes.hpp"
#include <ArborX_DBSCAN.hpp>
#include <ArborX_DBSCANVerification.hpp>
#include <ArborX_Point.hpp>
#include <detail/ArborX_StreamingDBSCAN.hpp>

#include <Kokkos_Core.hpp>

#include "BoostTest_CUDA_clang_workarounds.hpp"
#include <boost/test/unit_test.hpp>

#include <cmath>
#include <random>
#include <vector>

namespace
{
using Point = ArborX::Point<3, double>;

template <typename ExecutionSpace>
void check_dbscan(ExecutionSpace const &space, std::vector<Point> const &input,
                  double eps, int min_pts)
{
  namespace FoF = ArborX::Details::StreamingDBSCAN;
  using Algorithm = ArborX::DBSCAN::Algorithm;
  Kokkos::View<Point *, Kokkos::HostSpace> points("points", input.size());
  for (std::size_t i = 0; i < input.size(); ++i)
    points(i) = input[i];

  Kokkos::View<int *, Kokkos::HostSpace> labels("labels", 1);
  for (std::size_t cap : {1, 2, 5, 64})
    for (bool attach_border : {false, true})
    {
      BOOST_TEST_CONTEXT("capacity=" << cap
                                     << ", attach_border=" << attach_border)
      {
        FoF::Statistics stats;
        ArborX::Details::streamingDBSCAN(space, points, eps, min_pts,
                                         attach_border, labels,
                                         FoF::Parameters{cap}, &stats);
        space.fence();
        BOOST_REQUIRE_EQUAL(labels.extent(0), points.extent(0));
        BOOST_TEST(stats.num_chunks == (points.extent(0) + cap - 1) / cap);
        BOOST_TEST(stats.max_staged_points <= 2 * cap);
        BOOST_TEST(ArborX::Details::verifyDBSCAN(
            Kokkos::DefaultHostExecutionSpace{}, points, eps, min_pts, labels,
            attach_border ? Algorithm::DBSCAN : Algorithm::DBSCAN_STAR));
      }
    }
}
} // namespace

BOOST_AUTO_TEST_SUITE(StreamingDBSCAN)

BOOST_AUTO_TEST_CASE_TEMPLATE(merge_and_relabel_retaining_roots, DeviceType,
                              ARBORX_DEVICE_TYPES)
{
  using ArborX::Details::MergePair;
  using ArborXTest::toView;
  typename DeviceType::execution_space space;
  constexpr long long base = 1LL << 33;
  auto const pairs = toView<DeviceType, MergePair>(
      {{base + 2, base + 1}, {base + 1, base}, {base + 3, base + 3}});
  auto const merged = ArborX::Details::dbscanMergePairStars(
      space, pairs.size(), KOKKOS_LAMBDA(int i) { return pairs(i); }, true);
  space.fence();
  auto const host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, merged);
  BOOST_REQUIRE_EQUAL(host.size(), 4);
  BOOST_TEST(host(0).from == base);
  BOOST_TEST(host(0).to == base);

  auto labels = toView<DeviceType, long long>({base + 2, base + 3, -1, base});
  ArborX::Details::relabel(space, merged, labels);
  space.fence();
  auto const result =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, labels);
  BOOST_TEST(result(0) == base);
  BOOST_TEST(result(1) == base + 3);
  BOOST_TEST(result(2) == -1);
  BOOST_TEST(result(3) == base);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(dbscan_with_host_points, DeviceType,
                              ARBORX_DEVICE_TYPES)
{
  typename DeviceType::execution_space space;
  Kokkos::View<Point *, Kokkos::HostSpace> points("points", 4);
  points(0) = {2, 0, 0};
  points(1) = {0, 0, 0};
  points(2) = {1, 0, 0};
  points(3) = {9, 0, 0};
  Kokkos::View<int *, Kokkos::HostSpace> labels;

  ArborX::dbscan(space, points, 1., 2, labels);
  space.fence();
  BOOST_REQUIRE_EQUAL(labels.extent(0), 4);
  BOOST_TEST(labels(0) >= 0);
  BOOST_TEST(labels(0) == labels(1));
  BOOST_TEST(labels(0) == labels(2));
  BOOST_TEST(labels(3) == -1);

  ArborX::dbscan(space, points, 1., 3, labels);
  space.fence();
  BOOST_TEST(labels(2) >= 0);
  BOOST_TEST(labels(0) == labels(2));
  BOOST_TEST(labels(1) == labels(2));
  BOOST_TEST(labels(3) == -1);

  ArborX::DBSCAN::Parameters parameters;
  parameters.setAlgorithm(ArborX::DBSCAN::Algorithm::DBSCAN_STAR);
  ArborX::dbscan(space, points, 1., 3, labels, parameters);
  space.fence();
  BOOST_TEST(labels(2) >= 0);
  BOOST_TEST(labels(0) == -1);
  BOOST_TEST(labels(1) == -1);
  BOOST_TEST(labels(3) == -1);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(dbscan_core_counts_across_chunks, DeviceType,
                              ARBORX_DEVICE_TYPES)
{
  typename DeviceType::execution_space space;
  // With capacity one, each interior point needs both adjacent chunks to
  // become core. The endpoints are border points and the outlier is noise.
  check_dbscan(
      space, {{4, 0, 0}, {0, 0, 0}, {2, 0, 0}, {9, 0, 0}, {1, 0, 0}, {3, 0, 0}},
      1, 3);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(dbscan_ambiguous_border, DeviceType,
                              ARBORX_DEVICE_TYPES)
{
  typename DeviceType::execution_space space;
  // The two core points at x = +/-1 can each own the central border point,
  // but must remain separate clusters. They are singleton cores in DBSCAN*.
  check_dbscan(space,
               {{0, 0, 0},
                {-1, 0.5, 0},
                {1, 0.5, 0},
                {-1, 0, 0},
                {1, 0, 0},
                {-1, -0.5, 0},
                {1, -0.5, 0},
                {9, 0, 0}},
               1, 4);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(empty_and_singleton, DeviceType,
                              ARBORX_DEVICE_TYPES)
{
  typename DeviceType::execution_space space;
  check_dbscan(space, {}, 1, 2);
  check_dbscan(space, {{0, 0, 0}}, 1, 2);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(transitive_and_exact_boundary, DeviceType,
                              ARBORX_DEVICE_TYPES)
{
  typename DeviceType::execution_space space;
  // A shuffled chain with spacing exactly eps, two unrelated points at
  // exactly eps from each other, and isolated points just beyond eps.
  check_dbscan(space,
               {{5, 0, 0},
                {1, 0, 0},
                {100, 2, 0},
                {0, 0, 0},
                {3, 0, 0},
                {0, std::nextafter(1., 2.), 0},
                {4, 0, 0},
                {100, 1, 0},
                {2, 0, 0},
                {100, 1, 2}},
               1, 2);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(coincident_points_across_chunks, DeviceType,
                              ARBORX_DEVICE_TYPES)
{
  typename DeviceType::execution_space space;
  std::vector<Point> points;
  for (int i = 0; i < 17; ++i)
  {
    points.push_back({-1, 0, 0});
    points.push_back({1, 0, 0});
  }
  check_dbscan(space, points, .1, 2);
  check_dbscan(space, std::vector<Point>(17, {-1, 0, 0}), .1, 2);

  std::vector<Point> const clique(5, {-1, 0, 0});
  check_dbscan(space, clique, .1, 5);
  check_dbscan(space, clique, .1, 6);
}

BOOST_AUTO_TEST_CASE_TEMPLATE(randomized_input, DeviceType, ARBORX_DEVICE_TYPES)
{
  typename DeviceType::execution_space space;
  std::mt19937 gen(42);
  std::uniform_real_distribution<double> coordinate(0, 1);
  constexpr int n = 40;
  constexpr double eps = .15;
  std::vector<Point> points(n);
  for (auto &p : points)
    p = {coordinate(gen), coordinate(gen), .1 * coordinate(gen)};

  check_dbscan(space, points, eps, 2);
  check_dbscan(space, points, eps, 4);
}

BOOST_AUTO_TEST_SUITE_END()
