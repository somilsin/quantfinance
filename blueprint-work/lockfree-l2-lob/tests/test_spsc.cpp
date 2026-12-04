#include "lob/spsc_ring_buffer.hpp"
#include "lob/types.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <thread>

namespace {

using namespace lob;

TEST(SpscRingBuffer, ReportsFullAndEmptyWithoutOverwritingUnreadSlot) {
    SpscRingBuffer<int, 2> queue;
    int received = 0;
    EXPECT_FALSE(queue.try_pop(received));
    ASSERT_TRUE(queue.try_push(1));
    ASSERT_TRUE(queue.try_push(2));
    EXPECT_FALSE(queue.try_push(3));
    EXPECT_TRUE(queue.try_pop(received));
    EXPECT_EQ(received, 1);
    EXPECT_TRUE(queue.try_pop(received));
    EXPECT_EQ(received, 2);
    EXPECT_FALSE(queue.try_pop(received));
}

TEST(SpscRingBuffer, ProducerAndConsumerPreserveTenMillionEvents) {
    constexpr TimestampNs count = 10'000'000;
    auto queue = std::make_unique<SpscRingBuffer<MarketEvent, 4096>>();
    std::uint64_t mismatches = 0;
    std::thread producer([&] {
        for (TimestampNs sequence = 0; sequence < count; ++sequence) {
            const MarketEvent event{sequence, sequence + 1, 100 * scale, 10 * scale,
                                    Side::Bid, Action::Add};
            while (!queue->try_push(event)) {
                std::this_thread::yield();
            }
        }
    });
    std::thread consumer([&] {
        MarketEvent event;
        for (TimestampNs sequence = 0; sequence < count; ++sequence) {
            while (!queue->try_pop(event)) {
                std::this_thread::yield();
            }
            if (event.timestamp != sequence || event.id != sequence + 1 ||
                event.price != 100 * scale || event.quantity != 10 * scale ||
                event.side != Side::Bid || event.action != Action::Add) {
                ++mismatches;
            }
        }
    });
    producer.join();
    consumer.join();
    EXPECT_EQ(mismatches, 0U);
    MarketEvent extra;
    EXPECT_FALSE(queue->try_pop(extra));
}

}  // namespace
