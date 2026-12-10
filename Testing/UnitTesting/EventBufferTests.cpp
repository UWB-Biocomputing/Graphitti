/**
 * @file EventBufferTests.cpp
 *
 * @brief This file contains the unit tests for EventBuffer using GTest.
 *
 * @ingroup Testing/UnitTesting
 */

#include "EventBuffer.h"
#include "gtest/gtest.h"

// A buffer which can hold 5 elements
EventBuffer<uint64_t> buffer(5);

//GetElement when buffer is empty
TEST(EventBufferTest, GetElementFromEmptyBufferUint64)
{
   EXPECT_EQ(std::get<uint64_t>(buffer.getElement(0)), std::numeric_limits<unsigned long>::max());
}

// GetPastEvent when buffer is empty
TEST(EventBufferTest, GetPastEventFromEmptyBufferUint64)
{
   EXPECT_EQ(buffer.getPastEvent(-1), std::numeric_limits<unsigned long>::max());
}

// Insert into empty buffer
TEST(EventBufferTest, InsertEventEmptyBufferUint64)
{
   buffer.insertEvent(10);
   buffer.insertEvent(20);

   EXPECT_EQ(std::get<uint64_t>(buffer.getElement(0)), 10);
   EXPECT_EQ(std::get<uint64_t>(buffer.getElement(1)), 20);
}

// Insert when buffer is full, test wrap around
TEST(EventBufferTest, BufferWrapAroundUint64)
{
   buffer.insertEvent(30);
   buffer.insertEvent(40);
   buffer.insertEvent(50);

   //Insert into A full buffer
   //buffer.insertEvent(60);

   // The buffer should have overwritten 60 inplace of 10
   //EXPECT_EQ(std::get<uint64_t>(buffer.getElement(0)), 60);
   EXPECT_EQ(std::get<uint64_t>(buffer.getElement(1)), 20);
   EXPECT_EQ(std::get<uint64_t>(buffer.getElement(2)), 30);
   EXPECT_EQ(std::get<uint64_t>(buffer.getElement(3)), 40);
   EXPECT_EQ(std::get<uint64_t>(buffer.getElement(4)), 50);
}

// A buffer which can hold 5 elements
EventBuffer<double> bufferDouble(5);

//GetElement when buffer is empty
TEST(EventBufferTest, GetElementFromEmptyBufferDouble)
{
   EXPECT_EQ(std::get<double>(bufferDouble.getElement(0)), std::numeric_limits<double>::max());
}

// GetPastEvent when buffer is empty
TEST(EventBufferTest, GetPastEventFromEmptyBufferDouble)
{
   EXPECT_EQ(bufferDouble.getPastEvent(-1), std::numeric_limits<double>::max());
}

// Insert into empty buffer
TEST(EventBufferTest, InsertEventEmptyBufferDouble)
{
   bufferDouble.insertEvent(10.0);
   bufferDouble.insertEvent(20.0);

   EXPECT_EQ(std::get<double>(bufferDouble.getElement(0)), 10.0);
   EXPECT_EQ(std::get<double>(bufferDouble.getElement(1)), 20.0);
}

// Insert when buffer is full, test wrap around
TEST(EventBufferTest, BufferWrapAroundDouble)
{
   bufferDouble.insertEvent(30.0);
   bufferDouble.insertEvent(40.0);
   bufferDouble.insertEvent(50.0);

   //Insert into A full buffer
   //bufferDouble.insertEvent(60.0);

   // The buffer should have overwritten 60 inplace of 10
   //EXPECT_EQ(std::get<uint64_t>(buffer.getElement(0)), 60);
   EXPECT_EQ(std::get<double>(bufferDouble.getElement(1)), 20.0);
   EXPECT_EQ(std::get<double>(bufferDouble.getElement(2)), 30.0);
   EXPECT_EQ(std::get<double>(bufferDouble.getElement(3)), 40.0);
   EXPECT_EQ(std::get<double>(bufferDouble.getElement(4)), 50.0);
}
// ----------------------------------------------------------------------------
// getPastEvent(): the spike-history lookup used by STDP (issues #717, #993).
// Unlike the tests above, each test uses its own buffer, so they don't depend
// on test order.
// ----------------------------------------------------------------------------

// The most recent events, within one epoch and without wraparound.
TEST(EventBufferPastEvent, ReturnsRecentEventsWithinEpoch)
{
   EventBuffer<uint64_t> b(5);
   b.insertEvent(10);
   b.insertEvent(20);
   b.insertEvent(30);
   EXPECT_EQ(30u, b.getPastEvent(-1));
   EXPECT_EQ(20u, b.getPastEvent(-2));
   EXPECT_EQ(10u, b.getPastEvent(-3));
}

// Asking for an event older than the oldest one returns the "no event" value.
TEST(EventBufferPastEvent, OlderThanOldestEventReturnsMax)
{
   EventBuffer<uint64_t> b(5);
   b.insertEvent(10);
   b.insertEvent(20);
   EXPECT_EQ(std::numeric_limits<uint64_t>::max(), b.getPastEvent(-3));
}

// #993: once the epoch's events wrap past the end of the storage vector,
// getPastEvent() should still find them. Fails today: every lookup returns
// the "no event" value. Enable when #993 is fixed.
TEST(EventBufferPastEvent, DISABLED_ReturnsEventsAfterWraparound)
{
   EventBuffer<uint64_t> b(5);
   b.insertEvent(10);
   b.insertEvent(20);
   b.insertEvent(30);
   b.insertEvent(40);
   b.startNewEpoch();   // bufferFront_ = bufferEnd_ = 4
   b.insertEvent(50);   // stored at index 4; bufferEnd_ wraps to 0
   b.insertEvent(60);   // stored at index 0; bufferEnd_ = 1
   EXPECT_EQ(60u, b.getPastEvent(-1));
   EXPECT_EQ(50u, b.getPastEvent(-2));
}

TEST(EventBufferPastEvent, EventsFromPreviousEpochAreHidden)
{
   // Characterization: after startNewEpoch(), getPastEvent() no longer finds
   // the previous epoch's events (startNewEpoch() sets bufferFront_ =
   // bufferEnd_), so CPU STDP never pairs spikes across an epoch boundary. For
   // example: insert 100, startNewEpoch(), then getPastEvent(-1) is the "no
   // event" value. Decision 3 in #717 may change this; see the next test.
   GTEST_SKIP() << "TODO(#717)";
}

TEST(EventBufferPastEvent, EventsFromPreviousEpochAreVisible)
{
   // Intended behavior if decision 3 says cross-epoch pairs count: insert 100,
   // startNewEpoch(), then getPastEvent(-1) == 100.
   GTEST_SKIP() << "TODO(#717): depends on decision 3 (cross-epoch pairs)";
}
