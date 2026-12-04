#pragma once

#include <cassert>
#include <cstddef>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

namespace lob {

using Slot = std::size_t;
inline constexpr auto no_slot = std::numeric_limits<Slot>::max();

template <class T>
class MemoryPool {
    static_assert(std::is_nothrow_copy_assignable_v<T>);

    struct alignas(64) Entry { T value; };

public:
    explicit MemoryPool(std::size_t capacity) : entries_(capacity), free_(capacity) {
        std::iota(free_.rbegin(), free_.rend(), Slot{0});
    }

    bool full() const noexcept { return free_.empty(); }

    Slot acquire(const T& value) noexcept {
        assert(!full());
        const auto slot = free_.back();
        free_.pop_back();
        entries_[slot].value = value;
        return slot;
    }

    void release(Slot slot) noexcept {
        assert(slot < entries_.size() && free_.size() < entries_.size());
        free_.push_back(slot);
    }

    T& operator[](Slot slot) noexcept { return entries_[slot].value; }
    const T& operator[](Slot slot) const noexcept { return entries_[slot].value; }

private:
    std::vector<Entry> entries_;
    std::vector<Slot> free_;
};

}  // namespace lob
