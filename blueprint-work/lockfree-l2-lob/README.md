# Lock-free L2 order book and deterministic replay

This project replays synthetic per-order events into best bid and offer, midpoint, microprice and depth imbalance. The replay keeps price and quantity in signed 64-bit integers scaled by `100_000_000`. Derived prices use ordinary price units. It models a single instrument and one shared price-time priority rule.

## Build and run

Use a C++20 compiler, CMake 3.22 or newer, Git and Python 3.12 or newer with development headers. CMake fetches the tagged releases of GoogleTest, Google Benchmark and pybind11. Set `LOB_NATIVE_TUNING=OFF` for a portable GCC or Clang build. Disable `LOB_BUILD_TESTS`, `LOB_BUILD_BENCHMARKS` or `LOB_BUILD_PYTHON` for a core-only build without the corresponding dependencies.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure --timeout 120
python -m pip install pytest
PYTHONPATH="$PWD/build" python -B -m pytest -q
./build/bench_lob --benchmark_out=build/benchmark.json --benchmark_out_format=json
python -B scripts/generate_synthetic_l2.py --count 100000 --seed 42 --output build/events.csv
```

In PowerShell with Ninja set `$env:PYTHONPATH = (Resolve-Path build).Path` before running the parity suite. For LLVM-MinGW place its `bin` directory on `PATH` and add `-DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang -DLOB_NATIVE_TUNING=OFF` when configuring a fresh build. For a multi-configuration generator point `PYTHONPATH` at the configuration directory containing `lob_py`.

## Event and memory contract

- The producer publishes to a bounded SPSC queue. The consumer drains it into a caller-owned span of snapshots. A full queue returns `false` so the producer can choose whether to retry. One producer and one consumer may use the queue at the same time. The order book is owned by the replay consumer.
- Replay preserves input order for equal timestamps and rejects decreasing timestamps without changing the book. The book rejects duplicate IDs, locked or crossed passive orders, nonpositive sizes and aggregate quantity overflow. Within a price level, reducing size keeps queue position. Increasing size or changing price joins the back of the destination queue.
- A trade consumes resting orders from the best price outward, using `Side` for the aggressor. A price of zero specifies no limit. The return reports the executed quantity. Any remaining aggressor quantity expires.
- Constructor-time allocation reserves the order and level pools, sorted level indexes and the open-addressed order index. ID lookup and unlink at a nonempty level are expected constant time. Removing the last order at a level also shifts the sorted level indexes. `run` and `drain` consume only as many events as fit in the output span. The Python wrapper allocates its input and result containers outside the C++ replay loop.

## Verification

| Check | Current evidence |
| --- | --- |
| Python fixture and reference | Determinism and price-time checks passed locally. The reference replayed the 100,000-event fixture and satisfied the uncrossed BBO and imbalance bounds on every event. |
| C++20 build and GoogleTest | Release build passed on Windows with LLVM-MinGW Clang 19.1.6. All nine tests passed, including the two-thread replay of 10 million queue events. |
| C++ and Python parity | All three Python tests passed on Python 3.12. The 100,000-event comparison matched timestamps, statuses, executed quantities, quotes and imbalance exactly. Midpoint and microprice matched within floating-point tolerance. |
| Latency and throughput | One local Release run measured 27.5 million events per second in the batched test. The separate 100,000-sample latency run measured p50/p99/p99.9 of 100/100/200 ns at the local clock resolution. The synthetic six-event cycle includes snapshots and excludes market-data parsing. |

The fixture tests synthetic add, amend, cancel and aggressing trade semantics. External feed parsing, venue-specific priority rules and NautilusTrader parity are outside the verified results. See the exchange spec for a concrete order-event feed and the NautilusTrader documentation for its order-book types and update semantics. [Nasdaq TotalView-ITCH specification](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification.pdf) · [NautilusTrader order book](https://nautilustrader.io/docs/latest/concepts/order_book/)
