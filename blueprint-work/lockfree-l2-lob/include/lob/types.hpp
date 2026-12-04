#pragma once

#include <cstdint>

namespace lob {

using Price = std::int64_t;
using Quantity = std::int64_t;
using TimestampNs = std::uint64_t;
using OrderId = std::uint64_t;

inline constexpr std::int64_t scale = 100'000'000;

enum class Side : std::uint8_t { Bid, Ask };
enum class Action : std::uint8_t { Add, Modify, Cancel, Trade };
enum class Status : std::uint8_t {
    Accepted, UnknownOrder, DuplicateOrder, InvalidValue, CrossedBook, Capacity, OutOfOrder
};

struct alignas(64) MarketEvent {
    TimestampNs timestamp{};
    OrderId id{};
    Price price{};
    Quantity quantity{};
    Side side{};
    Action action{};
};

static_assert(sizeof(MarketEvent) == 64);
static_assert(alignof(MarketEvent) == 64);

struct Quote {
    Price price{};
    Quantity quantity{};
    bool operator==(const Quote&) const = default;
};

struct Update {
    Status status{};
    Quantity matched{};
};

}  // namespace lob
