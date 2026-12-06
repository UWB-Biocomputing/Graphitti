/**
 * @file Layout911Tests.cpp
 *
 * @brief This file contains unit tests for Layout911 using GTest.
 *
 * @ingroup Testing/UnitTesting
 *
 * We test that Layout911::getDistance() returns miles, so that a degree of
 * longitude counts for less than a degree of latitude away from the equator.
 */

#include "Layout911.h"
#include "gtest/gtest.h"

namespace {
   // A call location at about Seattle's latitude, where a degree of longitude
   // is about 0.67 of a degree of latitude.
   constexpr BGFLOAT callX = -122.300;
   constexpr BGFLOAT callY = 47.600;

   // Two responders: east is 0.010 degrees of longitude away, north is
   // 0.008 degrees of latitude away. North is closer in degrees, but east is
   // closer in miles.
   void setUpResponders(Layout911 &layout)
   {
      layout.xloc_.assign(2, 0);
      layout.yloc_.assign(2, 0);
      layout.xloc_[0] = callX + 0.010;   // east
      layout.yloc_[0] = callY;
      layout.xloc_[1] = callX;   // north
      layout.yloc_[1] = callY + 0.008;
   }
}   // namespace

TEST(Layout911, GetDistanceReturnsMiles)
{
   Layout911 layout;
   setUpResponders(layout);

   // 0.010 * cos(47.6 degrees) * 69.172 miles
   EXPECT_NEAR(0.4664, layout.getDistance(0, callX, callY), 0.002);
   // 0.008 * 69.0 miles
   EXPECT_NEAR(0.552, layout.getDistance(1, callX, callY), 0.002);
}

TEST(Layout911, GetDistanceRanksByMilesNotDegrees)
{
   Layout911 layout;
   setUpResponders(layout);

   EXPECT_LT(layout.getDistance(0, callX, callY), layout.getDistance(1, callX, callY));
}

TEST(Layout911, GetDistanceIsZeroAtTheVertex)
{
   Layout911 layout;
   setUpResponders(layout);

   EXPECT_DOUBLE_EQ(0.0, layout.getDistance(1, layout.xloc_[1], layout.yloc_[1]));
}
