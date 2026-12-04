#pragma once

#include "lob/order_book.hpp"
#include "lob/spsc_ring_buffer.hpp"

#include <span>

namespace lob {

struct Snapshot {
    TimestampNs timestamp{};
    Status status{};
    Quantity matched{};
    std::optional<Quote> bid;
    std::optional<Quote> ask;
    std::optional<double> mid_price;
    std::optional<double> microprice;
    double imbalance{};
};

class ReplayEngine {
public:
    explicit ReplayEngine(std::size_t max_orders = 8'192) : book_(max_orders) {}

    std::size_t run(std::span<const MarketEvent> events, std::span<Snapshot> output,
                    std::size_t depth = 5) noexcept;

    template <std::size_t Capacity>
    std::size_t drain(SpscRingBuffer<MarketEvent, Capacity>& queue, std::span<Snapshot> output,
                      std::size_t depth = 5) noexcept {
        MarketEvent event;
        std::size_t count = 0;
        while (count < output.size() && queue.try_pop(event)) {
            output[count++] = consume(event, depth);
        }
        return count;
    }

private:
    Snapshot consume(const MarketEvent& event, std::size_t depth) noexcept;
    OrderBook book_;
    std::optional<TimestampNs> last_timestamp_;
};

}  // namespace lob
