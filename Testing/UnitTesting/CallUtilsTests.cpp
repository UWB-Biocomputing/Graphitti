/**
 * @file CallUtilsTests.cpp
 *
 * @brief Unit tests for the NG911 clock tick helpers in CallUtils.h
 *
 * @ingroup Testing/UnitTesting
 */

#include "CallUtils.h"
#include "gtest/gtest.h"

TEST(CallUtils, ClockTickToSecondsConvertsSeconds)
{
   std::optional<double> seconds = clockTickToSeconds(1, "sec");
   ASSERT_TRUE(seconds);
   EXPECT_DOUBLE_EQ(*seconds, 1.0);
}

TEST(CallUtils, ClockTickToSecondsConvertsMilliseconds)
{
   std::optional<double> seconds = clockTickToSeconds(250, "msec");
   ASSERT_TRUE(seconds);
   EXPECT_DOUBLE_EQ(*seconds, 0.25);
}

TEST(CallUtils, ClockTickToSecondsConvertsMicroseconds)
{
   std::optional<double> seconds = clockTickToSeconds(100, "usec");
   ASSERT_TRUE(seconds);
   EXPECT_DOUBLE_EQ(*seconds, 1.0e-4);
}

TEST(CallUtils, ClockTickToSecondsRejectsUnknownUnit)
{
   EXPECT_FALSE(clockTickToSeconds(1, "minutes"));
   EXPECT_FALSE(clockTickToSeconds(1, ""));
   EXPECT_FALSE(clockTickToSeconds(1, "Sec"));
}

TEST(CallUtils, ClockTickMatchesEqualDeltaT)
{
   EXPECT_TRUE(clockTickMatchesDeltaT(1.0, 1.0));
   // deltaT is stored as a BGFLOAT, so allow for float rounding
   EXPECT_TRUE(clockTickMatchesDeltaT(1.0e-4, static_cast<double>(static_cast<float>(1.0e-4))));
}

TEST(CallUtils, ClockTickDoesNotMatchDifferentDeltaT)
{
   EXPECT_FALSE(clockTickMatchesDeltaT(1.0, 1.0e-4));
   EXPECT_FALSE(clockTickMatchesDeltaT(1.0e-4, 1.0));
   EXPECT_FALSE(clockTickMatchesDeltaT(1.0, 2.0));
}
