#include "lob/order_book.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace lob {
namespace {

constexpr auto max_quantity = std::numeric_limits<Quantity>::max();

std::size_t checked_capacity(std::size_t capacity) {
    if (capacity == 0 || capacity > std::numeric_limits<std::size_t>::max() / 4) {
        throw std::invalid_argument("Book capacity must be positive and fit the order index");
    }
    return capacity;
}

bool valid_side(Side side) noexcept { return side == Side::Bid || side == Side::Ask; }
Side opposite(Side side) noexcept { return side == Side::Bid ? Side::Ask : Side::Bid; }

std::uint64_t mix(OrderId value) noexcept {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

}  // namespace

OrderBook::OrderBook(std::size_t max_orders)
    : orders_(checked_capacity(max_orders)), levels_(max_orders), ids_(std::bit_ceil(max_orders * 2)) {
    bids_.reserve(max_orders);
    asks_.reserve(max_orders);
}

const OrderBook::Levels& OrderBook::side_levels(Side side) const noexcept {
    return side == Side::Bid ? bids_ : asks_;
}

OrderBook::Levels& OrderBook::side_levels(Side side) noexcept {
    return side == Side::Bid ? bids_ : asks_;
}

OrderBook::Levels::const_iterator OrderBook::locate_level(const Levels& levels, Side side,
                                                         Price price) const noexcept {
    return std::lower_bound(levels.begin(), levels.end(), price, [&](Slot slot, Price target) {
        return side == Side::Bid ? levels_[slot].price > target : levels_[slot].price < target;
    });
}

std::size_t OrderBook::id_bucket(OrderId id) const noexcept {
    const auto mask = ids_.size() - 1;
    auto bucket = static_cast<std::size_t>(mix(id)) & mask;
    while (ids_[bucket].id != 0 && ids_[bucket].id != id) {
        bucket = (bucket + 1) & mask;
    }
    return bucket;
}

Slot OrderBook::find_order(OrderId id) const noexcept {
    const auto entry = ids_[id_bucket(id)];
    return entry.id == 0 ? no_slot : entry.order;
}

void OrderBook::erase_id(OrderId id) noexcept {
    const auto mask = ids_.size() - 1;
    auto hole = id_bucket(id);
    // Move any entry whose probe chain would be broken by clearing the hole.
    for (auto scan = (hole + 1) & mask; ids_[scan].id != 0; scan = (scan + 1) & mask) {
        const auto home = static_cast<std::size_t>(mix(ids_[scan].id)) & mask;
        if (((hole - home) & mask) < ((scan - home) & mask)) {
            ids_[hole] = ids_[scan];
            hole = scan;
        }
    }
    ids_[hole] = {};
}

std::optional<Quote> OrderBook::best(Side side) const noexcept {
    const auto& levels = side_levels(side);
    if (levels.empty()) {
        return std::nullopt;
    }
    const auto& level = levels_[levels.front()];
    return Quote{level.price, level.quantity};
}

bool OrderBook::crosses(Side side, Price price) const noexcept {
    const auto other = best(opposite(side));
    return other && (side == Side::Bid ? price >= other->price : price <= other->price);
}

void OrderBook::append_order(Slot order_slot, Slot level_slot) noexcept {
    auto& order = orders_[order_slot];
    auto& level = levels_[level_slot];
    order.previous = level.last;
    order.next = no_slot;
    if (level.last == no_slot) {
        level.first = order_slot;
    } else {
        orders_[level.last].next = order_slot;
    }
    level.last = order_slot;
    level.quantity += order.quantity;
}

void OrderBook::unlink_order(Slot order_slot) noexcept {
    const auto& order = orders_[order_slot];
    auto& level = levels_[order.level];
    if (order.previous == no_slot) {
        level.first = order.next;
    } else {
        orders_[order.previous].next = order.next;
    }
    if (order.next == no_slot) {
        level.last = order.previous;
    } else {
        orders_[order.next].previous = order.previous;
    }
    level.quantity -= order.quantity;
}

void OrderBook::remove_order(Slot order_slot) noexcept {
    const auto order = orders_[order_slot];
    auto& level = levels_[order.level];
    unlink_order(order_slot);
    if (level.first == no_slot) {
        auto& levels = side_levels(level.side);
        levels.erase(locate_level(levels, level.side, level.price));
        levels_.release(order.level);
    }
    erase_id(order.id);
    orders_.release(order_slot);
}

Status OrderBook::on_add(OrderId id, Side side, Price price, Quantity quantity) noexcept {
    if (id == 0 || !valid_side(side) || price <= 0 || quantity <= 0) {
        return Status::InvalidValue;
    }
    const auto bucket = id_bucket(id);
    if (ids_[bucket].id != 0) {
        return Status::DuplicateOrder;
    }
    if (crosses(side, price)) {
        return Status::CrossedBook;
    }
    if (orders_.full()) {
        return Status::Capacity;
    }

    auto& levels = side_levels(side);
    const auto position = locate_level(levels, side, price);
    Slot level_slot;
    if (position != levels.end() && levels_[*position].price == price) {
        level_slot = *position;
        if (levels_[level_slot].quantity > max_quantity - quantity) {
            return Status::InvalidValue;
        }
    } else {
        level_slot = levels_.acquire(Level{side, price});
        levels.insert(position, level_slot);
    }
    const auto order_slot = orders_.acquire(Order{id, quantity, level_slot});
    ids_[bucket] = {id, order_slot};
    append_order(order_slot, level_slot);
    return Status::Accepted;
}

Status OrderBook::on_modify(OrderId id, Price price, Quantity quantity) noexcept {
    const auto slot = find_order(id);
    if (slot == no_slot) {
        return Status::UnknownOrder;
    }
    if (price <= 0 || quantity <= 0) {
        return Status::InvalidValue;
    }
    auto& order = orders_[slot];
    auto& level = levels_[order.level];
    if (price == level.price) {
        if (level.quantity - order.quantity > max_quantity - quantity) {
            return Status::InvalidValue;
        }
        if (quantity <= order.quantity) {
            level.quantity -= order.quantity - quantity;
            order.quantity = quantity;
        } else {
            unlink_order(slot);
            order.quantity = quantity;
            append_order(slot, order.level);
        }
        return Status::Accepted;
    }

    const auto side = level.side;
    if (crosses(side, price)) {
        return Status::CrossedBook;
    }
    const auto& levels = side_levels(side);
    const auto position = locate_level(levels, side, price);
    if (position != levels.end() && levels_[*position].price == price &&
        levels_[*position].quantity > max_quantity - quantity) {
        return Status::InvalidValue;
    }
    remove_order(slot);
    return on_add(id, side, price, quantity);
}

Status OrderBook::on_cancel(OrderId id) noexcept {
    const auto slot = find_order(id);
    if (slot == no_slot) {
        return Status::UnknownOrder;
    }
    remove_order(slot);
    return Status::Accepted;
}

Update OrderBook::on_trade(Side aggressor, Price limit, Quantity quantity) noexcept {
    if (!valid_side(aggressor) || limit < 0 || quantity <= 0) {
        return {Status::InvalidValue, 0};
    }
    const auto& levels = side_levels(opposite(aggressor));
    auto remaining = quantity;
    while (remaining > 0 && !levels.empty()) {
        auto& level = levels_[levels.front()];
        if (limit != 0 && (aggressor == Side::Bid ? level.price > limit : level.price < limit)) {
            break;
        }
        auto& order = orders_[level.first];
        const auto filled = std::min(remaining, order.quantity);
        remaining -= filled;
        if (filled == order.quantity) {
            remove_order(level.first);
        } else {
            order.quantity -= filled;
            level.quantity -= filled;
        }
    }
    return {Status::Accepted, quantity - remaining};
}

Update OrderBook::apply(const MarketEvent& event) noexcept {
    switch (event.action) {
        case Action::Add: return {on_add(event.id, event.side, event.price, event.quantity), 0};
        case Action::Modify: return {on_modify(event.id, event.price, event.quantity), 0};
        case Action::Cancel: return {on_cancel(event.id), 0};
        case Action::Trade: return on_trade(event.side, event.price, event.quantity);
    }
    return {Status::InvalidValue, 0};
}

std::optional<Quote> OrderBook::best_bid() const noexcept { return best(Side::Bid); }
std::optional<Quote> OrderBook::best_ask() const noexcept { return best(Side::Ask); }

std::optional<double> OrderBook::mid_price() const noexcept {
    const auto bid = best_bid();
    const auto ask = best_ask();
    if (!bid || !ask) {
        return std::nullopt;
    }
    return static_cast<double>((static_cast<long double>(bid->price) + ask->price) / (2 * scale));
}

std::optional<double> OrderBook::microprice() const noexcept {
    const auto bid = best_bid();
    const auto ask = best_ask();
    if (!bid || !ask) {
        return std::nullopt;
    }
    const auto weighted = static_cast<long double>(bid->price) * ask->quantity +
                          static_cast<long double>(ask->price) * bid->quantity;
    const auto combined = static_cast<long double>(bid->quantity) + ask->quantity;
    return static_cast<double>(weighted / (combined * scale));
}

double OrderBook::order_book_imbalance(std::size_t depth) const noexcept {
    const auto sum = [&](const Levels& levels) {
        long double quantity = 0;
        for (std::size_t index = 0; index < std::min(depth, levels.size()); ++index) {
            quantity += levels_[levels[index]].quantity;
        }
        return quantity;
    };
    const auto bid = sum(bids_);
    const auto ask = sum(asks_);
    return bid + ask == 0 ? 0.0 : static_cast<double>(bid - ask) / static_cast<double>(bid + ask);
}

}  // namespace lob
