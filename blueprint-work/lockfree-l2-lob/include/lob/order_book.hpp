#pragma once

#include "lob/memory_pool.hpp"
#include "lob/types.hpp"

#include <optional>
#include <vector>

namespace lob {

class OrderBook {
public:
    explicit OrderBook(std::size_t max_orders = 8'192);
    OrderBook(const OrderBook&) = delete;
    OrderBook& operator=(const OrderBook&) = delete;

    Status on_add(OrderId id, Side side, Price price, Quantity quantity) noexcept;
    Status on_modify(OrderId id, Price price, Quantity quantity) noexcept;
    Status on_cancel(OrderId id) noexcept;
    Update on_trade(Side aggressor, Price limit, Quantity quantity) noexcept;
    Update apply(const MarketEvent& event) noexcept;

    std::optional<Quote> best_bid() const noexcept;
    std::optional<Quote> best_ask() const noexcept;
    std::optional<double> mid_price() const noexcept;
    std::optional<double> microprice() const noexcept;
    double order_book_imbalance(std::size_t depth) const noexcept;

private:
    struct Order {
        OrderId id{};
        Quantity quantity{};
        Slot level{no_slot};
        Slot previous{no_slot};
        Slot next{no_slot};
    };

    struct Level {
        Side side{};
        Price price{};
        Quantity quantity{};
        Slot first{no_slot};
        Slot last{no_slot};
    };

    struct IdEntry { OrderId id{}; Slot order{}; };
    using Levels = std::vector<Slot>;

    const Levels& side_levels(Side side) const noexcept;
    Levels& side_levels(Side side) noexcept;
    Levels::const_iterator locate_level(const Levels& levels, Side side, Price price) const noexcept;
    std::optional<Quote> best(Side side) const noexcept;
    bool crosses(Side side, Price price) const noexcept;
    std::size_t id_bucket(OrderId id) const noexcept;
    Slot find_order(OrderId id) const noexcept;
    void erase_id(OrderId id) noexcept;
    void append_order(Slot order, Slot level) noexcept;
    void unlink_order(Slot order) noexcept;
    void remove_order(Slot order) noexcept;

    MemoryPool<Order> orders_;
    MemoryPool<Level> levels_;
    std::vector<IdEntry> ids_;
    Levels bids_;
    Levels asks_;
};

}  // namespace lob
