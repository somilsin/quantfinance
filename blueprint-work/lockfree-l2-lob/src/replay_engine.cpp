#include "lob/replay_engine.hpp"

#include <algorithm>

namespace lob {

Snapshot ReplayEngine::consume(const MarketEvent& event, std::size_t depth) noexcept {
    Update update{Status::OutOfOrder, 0};
    if (!last_timestamp_ || event.timestamp >= *last_timestamp_) {
        last_timestamp_ = event.timestamp;
        update = book_.apply(event);
    }
    return {event.timestamp, update.status, update.matched, book_.best_bid(), book_.best_ask(),
            book_.mid_price(), book_.microprice(), book_.order_book_imbalance(depth)};
}

std::size_t ReplayEngine::run(std::span<const MarketEvent> events, std::span<Snapshot> output,
                              std::size_t depth) noexcept {
    const auto count = std::min(events.size(), output.size());
    for (std::size_t index = 0; index < count; ++index) {
        output[index] = consume(events[index], depth);
    }
    return count;
}

}  // namespace lob
