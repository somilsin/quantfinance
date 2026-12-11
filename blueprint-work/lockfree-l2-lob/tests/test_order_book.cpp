#include "lob/replay_engine.hpp"

#include <gtest/gtest.h>

#include <array>

namespace {

using namespace lob;

TEST(OrderBook, AggregatesSortedLevelsAndRejectsCrossedUpdates) {
    OrderBook book(16);
    EXPECT_EQ(book.on_add(1, Side::Bid, 97 * scale, 4 * scale), Status::Accepted);
    EXPECT_EQ(book.on_add(2, Side::Bid, 99 * scale, 5 * scale), Status::Accepted);
    EXPECT_EQ(book.on_add(3, Side::Bid, 99 * scale, 3 * scale), Status::Accepted);
    EXPECT_EQ(book.on_add(4, Side::Ask, 101 * scale, 2 * scale), Status::Accepted);
    EXPECT_EQ(book.best_bid(), (Quote{99 * scale, 8 * scale}));
    EXPECT_EQ(book.best_ask(), (Quote{101 * scale, 2 * scale}));
    EXPECT_EQ(book.on_add(5, Side::Bid, 101 * scale, scale), Status::CrossedBook);
    EXPECT_EQ(book.on_modify(3, 102 * scale, scale), Status::CrossedBook);
    EXPECT_EQ(book.best_bid(), (Quote{99 * scale, 8 * scale}));
    EXPECT_DOUBLE_EQ(book.mid_price().value(), 100.0);
    EXPECT_DOUBLE_EQ(book.microprice().value(), 100.6);
    EXPECT_DOUBLE_EQ(book.order_book_imbalance(1), 0.6);
    EXPECT_DOUBLE_EQ(book.order_book_imbalance(5), 5.0 / 7.0);
}

TEST(OrderBook, SizeIncreaseLosesPriorityWhileReductionRetainsIt) {
    OrderBook book(8);
    EXPECT_EQ(book.on_add(1, Side::Ask, 101, 4), Status::Accepted);
    EXPECT_EQ(book.on_add(2, Side::Ask, 101, 5), Status::Accepted);
    EXPECT_EQ(book.on_modify(1, 101, 6), Status::Accepted);
    EXPECT_EQ(book.on_trade(Side::Bid, 101, 5).matched, 5);
    EXPECT_EQ(book.on_cancel(2), Status::UnknownOrder);
    EXPECT_EQ(book.best_ask(), (Quote{101, 6}));

    EXPECT_EQ(book.on_add(3, Side::Ask, 101, 5), Status::Accepted);
    EXPECT_EQ(book.on_modify(1, 101, 4), Status::Accepted);
    EXPECT_EQ(book.on_trade(Side::Bid, 101, 4).matched, 4);
    EXPECT_EQ(book.on_cancel(1), Status::UnknownOrder);
    EXPECT_EQ(book.best_ask(), (Quote{101, 5}));
}

TEST(OrderBook, TradeRespectsPriceLimitAndReportsPartialFill) {
    OrderBook book(8);
    EXPECT_EQ(book.on_add(1, Side::Ask, 101, 4), Status::Accepted);
    EXPECT_EQ(book.on_add(2, Side::Ask, 102, 5), Status::Accepted);
    EXPECT_EQ(book.on_trade(Side::Bid, 101, 7).matched, 4);
    EXPECT_EQ(book.best_ask(), (Quote{102, 5}));
    EXPECT_EQ(book.on_trade(Side::Bid, 0, 1).matched, 1);
    EXPECT_EQ(book.best_ask(), (Quote{102, 4}));
    EXPECT_EQ(book.on_trade(Side::Ask, 0, 7).matched, 0);
    EXPECT_EQ(book.on_trade(Side::Bid, 0, 7).matched, 4);
    EXPECT_FALSE(book.best_ask());
}

TEST(OrderBook, ReusesCapacityAndRejectsQuantityOverflowWithoutMutation) {
    OrderBook book(2);
    const auto maximum = std::numeric_limits<Quantity>::max();
    EXPECT_EQ(book.on_add(1, Side::Bid, 99, maximum), Status::Accepted);
    EXPECT_EQ(book.on_add(2, Side::Bid, 99, 1), Status::InvalidValue);
    EXPECT_EQ(book.on_add(2, Side::Bid, 98, 1), Status::Accepted);
    EXPECT_EQ(book.on_add(3, Side::Ask, 101, 1), Status::Capacity);
    EXPECT_EQ(book.on_modify(2, 99, 1), Status::InvalidValue);
    EXPECT_EQ(book.on_cancel(1), Status::Accepted);
    EXPECT_EQ(book.best_bid(), (Quote{98, 1}));
    EXPECT_EQ(book.on_add(3, Side::Ask, 101, 1), Status::Accepted);
    EXPECT_EQ(book.on_modify(2, 100, 3), Status::Accepted);
    EXPECT_EQ(book.best_bid(), (Quote{100, 3}));
}

TEST(OrderBook, RepeatedIndexDeletionPreservesLiveOrders) {
    OrderBook book(64);
    for (OrderId id = 1; id <= 32; ++id) {
        ASSERT_EQ(book.on_add(id, Side::Bid, 99, 1), Status::Accepted);
    }
    for (OrderId id = 33; id <= 10'000; ++id) {
        ASSERT_EQ(book.on_add(id, Side::Bid, 99, 1), Status::Accepted);
        ASSERT_EQ(book.on_cancel(id - 32), Status::Accepted);
    }
    for (OrderId id = 9'969; id <= 10'000; ++id) {
        ASSERT_EQ(book.on_cancel(id), Status::Accepted);
    }
    EXPECT_FALSE(book.best_bid());
}

TEST(Replay, VerifiesTimestampOrderAcrossBatchesAndKeepsSameTimeSequence) {
    ReplayEngine engine(4);
    const std::array<MarketEvent, 4> events{{
        {5, 1, 99, 4, Side::Bid, Action::Add},
        {5, 2, 101, 3, Side::Ask, Action::Add},
        {4, 1, 0, 0, Side::Bid, Action::Cancel},
        {6, 1, 0, 0, Side::Bid, Action::Cancel},
    }};
    std::array<Snapshot, 2> output{};
    ASSERT_EQ(engine.run(events, output), 2U);
    EXPECT_EQ(output[1].bid, (Quote{99, 4}));
    EXPECT_EQ(output[1].ask, (Quote{101, 3}));
    ASSERT_EQ(engine.run(std::span{events}.subspan(2), output), 2U);
    EXPECT_EQ(output[0].status, Status::OutOfOrder);
    EXPECT_EQ(output[0].bid, (Quote{99, 4}));
    EXPECT_EQ(output[1].status, Status::Accepted);
    EXPECT_FALSE(output[1].bid);
}

TEST(Replay, DrainsOnlyAvailableSnapshotCapacity) {
    ReplayEngine engine(4);
    SpscRingBuffer<MarketEvent, 4> queue;
    ASSERT_TRUE(queue.try_push({1, 1, 99, 3, Side::Bid, Action::Add}));
    ASSERT_TRUE(queue.try_push({2, 2, 101, 4, Side::Ask, Action::Add}));
    std::array<Snapshot, 1> output{};
    ASSERT_EQ(engine.drain(queue, output), 1U);
    EXPECT_EQ(output[0].bid, (Quote{99, 3}));
    EXPECT_FALSE(output[0].ask);
    ASSERT_EQ(engine.drain(queue, output), 1U);
    EXPECT_EQ(output[0].ask, (Quote{101, 4}));
    EXPECT_EQ(engine.drain(queue, output), 0U);
}

}  // namespace
