#include "lob/replay_engine.hpp"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <vector>

namespace {

using namespace lob;
using Clock = std::chrono::steady_clock;
constexpr std::int64_t latency_samples = 100'000;

constexpr std::array<MarketEvent, 6> cycle{{
    {0, 1, 99 * scale, 3 * scale, Side::Bid, Action::Add},
    {0, 2, 101 * scale, 3 * scale, Side::Ask, Action::Add},
    {0, 1, 99 * scale, 2 * scale, Side::Bid, Action::Modify},
    {0, 0, 0, scale, Side::Bid, Action::Trade},
    {0, 1, 0, 0, Side::Bid, Action::Cancel},
    {0, 2, 0, 0, Side::Ask, Action::Cancel},
}};

void update_throughput(benchmark::State& state) {
    constexpr std::size_t batch_size = 6 * 512;
    std::vector<MarketEvent> events(batch_size);
    std::vector<Snapshot> output(batch_size);
    for (std::size_t index = 0; index < events.size(); ++index) {
        events[index] = cycle[index % cycle.size()];
    }
    ReplayEngine engine(128);
    for (auto iteration : state) {
        (void)iteration;
        benchmark::DoNotOptimize(engine.run(events, output));
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(batch_size));
}

double percentile(const std::vector<double>& sorted, double proportion) {
    const auto rank = static_cast<std::size_t>(std::ceil(sorted.size() * proportion));
    return sorted[rank - 1];
}

void update_latency(benchmark::State& state) {
    ReplayEngine engine(128);
    std::array<Snapshot, 1> output{};
    std::vector<double> samples;
    samples.reserve(latency_samples);
    std::size_t index = 0;
    for (auto iteration : state) {
        (void)iteration;
        const auto& event = cycle[index++ % cycle.size()];
        const auto start = Clock::now();
        benchmark::DoNotOptimize(engine.run(std::span{&event, 1}, output));
        const auto stop = Clock::now();
        const std::chrono::duration<double, std::nano> elapsed = stop - start;
        samples.push_back(elapsed.count());
    }
    std::sort(samples.begin(), samples.end());
    state.counters["p50_ns"] = percentile(samples, 0.50);
    state.counters["p99_ns"] = percentile(samples, 0.99);
    state.counters["p99.9_ns"] = percentile(samples, 0.999);
    state.SetItemsProcessed(state.iterations());
}

BENCHMARK(update_throughput);
BENCHMARK(update_latency)->Iterations(latency_samples);

}  // namespace
