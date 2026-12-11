#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

struct Operator {
    double lower, diagonal, upper;
};

Operator log_operator(double volatility, double rate, double discount, double spacing) {
    const double variance = volatility * volatility;
    const double diffusion = variance / (2 * spacing * spacing);
    const double convection = (rate - variance / 2) / (2 * spacing);
    return {diffusion - convection, -2 * diffusion - discount, diffusion + convection};
}

class Tridiagonal {
public:
    Tridiagonal(Operator op, double weight, std::size_t length)
        : lower_(-weight * op.lower), upper_(-weight * op.upper), inverse_pivots_(length) {
        const double diagonal = 1 - weight * op.diagonal;
        inverse_pivots_[0] = 1 / diagonal;
        for (std::size_t i = 1; i < length; ++i) {
            inverse_pivots_[i] = 1 / (diagonal - lower_ * upper_ * inverse_pivots_[i - 1]);
        }
    }

    void solve(std::span<double> rhs, double left, double right) const {
        rhs.front() -= lower_ * left;
        rhs.back() -= upper_ * right;
        rhs.front() *= inverse_pivots_.front();
        for (std::size_t i = 1; i < rhs.size(); ++i) {
            rhs[i] = (rhs[i] - lower_ * rhs[i - 1]) * inverse_pivots_[i];
        }
        for (std::size_t i = rhs.size() - 1; i > 0; --i) {
            rhs[i - 1] -= upper_ * inverse_pivots_[i - 1] * rhs[i];
        }
    }

private:
    double lower_, upper_;
    std::vector<double> inverse_pivots_;
};

void validate(double spot, double strike, double rate, double volatility, double expiry,
              int nodes, int steps) {
    if (!(std::isfinite(spot) && std::isfinite(strike) && std::isfinite(rate)
          && std::isfinite(volatility) && std::isfinite(expiry))
        || std::min({spot, strike, volatility, expiry}) <= 0 || nodes < 5 || steps < 2) {
        throw std::invalid_argument("Use finite parameters, positive spot, strike, volatility and expiry, and a nontrivial grid.");
    }
}

double cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

double boundary_call(double spot, double strike, double rate, double volatility, double tau) {
    if (tau == 0) return std::max(spot - strike, 0.0);
    if (strike <= 0) return spot - strike * std::exp(-rate * tau);
    const double scale = volatility * std::sqrt(tau);
    const double d1 = (std::log(spot / strike) + rate * tau) / scale + scale / 2;
    return spot * cdf(d1) - strike * std::exp(-rate * tau) * cdf(d1 - scale);
}

double crank_nicolson_call(double spot, double strike, double rate, double volatility, double expiry,
                          int nodes, int steps, std::optional<double> upper_barrier) {
    validate(spot, strike, rate, volatility, expiry, nodes, steps);
    if (upper_barrier && (!std::isfinite(*upper_barrier) || *upper_barrier <= 0)) {
        throw std::invalid_argument("The upper barrier must be finite and positive.");
    }
    if (upper_barrier && spot >= *upper_barrier) return 0;
    const double low = std::log(0.08 * std::min(spot, strike));
    const double upper = upper_barrier.value_or(5 * std::max(spot, strike));
    const double dx = (std::log(upper) - low) / (nodes - 1);
    const double dt = expiry / steps;
    const auto op = log_operator(volatility, rate, rate, dx);
    const Tridiagonal implicit(op, dt / 2, nodes - 2);
    std::vector<double> values(nodes), rhs(nodes - 2);
    for (int i = 0; i < nodes; ++i) {
        values[i] = std::max(std::exp(low + i * dx) - strike, 0.0);
    }
    const auto right = [&](double tau) {
        return upper_barrier ? 0.0 : std::max(upper - strike * std::exp(-rate * tau), 0.0);
    };
    values.back() = right(0);
    for (int step = 1; step <= steps; ++step) {
        for (int i = 1; i < nodes - 1; ++i) {
            rhs[i - 1] = values[i] + dt / 2 * (op.lower * values[i - 1]
                + op.diagonal * values[i] + op.upper * values[i + 1]);
        }
        values.back() = right(step * dt);
        implicit.solve(rhs, 0, values.back());
        std::copy(rhs.begin(), rhs.end(), values.begin() + 1);
    }
    const double position = (std::log(spot) - low) / dx;
    const int left = std::min(static_cast<int>(position), nodes - 2);
    return std::lerp(values[left], values[left + 1], position - left);
}

double basket_call(double spot_x, double spot_y, double strike, double rate, double vol_x,
                   double vol_y, double correlation, double expiry, int nodes, int steps) {
    validate(spot_x, strike, rate, vol_x, expiry, nodes, steps);
    validate(spot_y, strike, rate, vol_y, expiry, nodes, steps);
    if (!std::isfinite(correlation) || std::abs(correlation) > 1) {
        throw std::invalid_argument("Correlation must be in [-1, 1].");
    }
    const auto radius = [&](double vol) {
        return std::max(1.5, 7 * vol * std::sqrt(expiry) + std::abs(rate - vol * vol / 2) * expiry);
    };
    const double dx = 2 * radius(vol_x) / (nodes - 1), dy = 2 * radius(vol_y) / (nodes - 1);
    const double dt = expiry / steps, mixed = correlation * vol_x * vol_y / (4 * dx * dy);
    const auto x = log_operator(vol_x, rate, rate / 2, dx);
    const auto y = log_operator(vol_y, rate, rate / 2, dy);
    const Tridiagonal solve_x(x, dt / 2, nodes - 2), solve_y(y, dt / 2, nodes - 2);
    const auto index = [nodes](int i, int j) { return static_cast<std::size_t>(i) * nodes + j; };
    const int end = nodes - 1;
    std::vector<double> px(nodes), py(nodes), values(index(nodes, 0)), stage(values.size()),
        next(values.size()), rhs(nodes - 2);
    for (int i = 0; i < nodes; ++i) {
        px[i] = spot_x * std::exp((i - end / 2.0) * dx);
        py[i] = spot_y * std::exp((i - end / 2.0) * dy);
    }
    for (int i = 0; i < nodes; ++i) {
        for (int j = 0; j < nodes; ++j) {
            values[index(i, j)] = std::max((px[i] + py[j]) / 2 - strike, 0.0);
        }
    }
    const auto apply = [&](Operator op, std::size_t at, std::size_t stride) {
        return op.lower * values[at - stride] + op.diagonal * values[at] + op.upper * values[at + stride];
    };
    for (int step = 1; step <= steps; ++step) {
        const double tau = step * dt, forward_factor = std::exp(rate * tau);
        for (int i = 0; i < nodes; ++i) {
            next[index(0, i)] = boundary_call(py[i] / 2, strike - px[0] * forward_factor / 2, rate, vol_y, tau);
            next[index(end, i)] = boundary_call(py[i] / 2, strike - px[end] * forward_factor / 2, rate, vol_y, tau);
            next[index(i, 0)] = boundary_call(px[i] / 2, strike - py[0] * forward_factor / 2, rate, vol_x, tau);
            next[index(i, end)] = boundary_call(px[i] / 2, strike - py[end] * forward_factor / 2, rate, vol_x, tau);
        }
        // Douglas ADI. The mixed derivative is explicit and each axis is solved implicitly.
        for (int j = 1; j < end; ++j) {
            for (int i = 1; i < end; ++i) {
                const auto at = index(i, j);
                const double cross = mixed * (values[index(i + 1, j + 1)] - values[index(i - 1, j + 1)]
                    - values[index(i + 1, j - 1)] + values[index(i - 1, j - 1)]);
                rhs[i - 1] = values[at] + dt * (cross + apply(x, at, nodes) / 2 + apply(y, at, 1));
            }
            solve_x.solve(rhs, next[index(0, j)], next[index(end, j)]);
            for (int i = 1; i < end; ++i) stage[index(i, j)] = rhs[i - 1];
        }
        for (int i = 1; i < end; ++i) {
            for (int j = 1; j < end; ++j) {
                const auto at = index(i, j);
                rhs[j - 1] = stage[at] - dt / 2 * apply(y, at, 1);
            }
            solve_y.solve(rhs, next[index(i, 0)], next[index(i, end)]);
            std::copy(rhs.begin(), rhs.end(), next.begin() + index(i, 1));
        }
        values.swap(next);
    }
    const int center = end / 2;
    if (nodes % 2) return values[index(center, center)];
    return (values[index(center, center)] + values[index(center, center + 1)]
        + values[index(center + 1, center)] + values[index(center + 1, center + 1)]) / 4;
}

}  // namespace

PYBIND11_MODULE(fd_native, module) {
    namespace py = pybind11;
    module.doc() = "Native finite-difference engines for vanilla, barrier and two-asset basket calls.";
    module.def("crank_nicolson_call", &crank_nicolson_call, py::arg("spot") = 100.0,
               py::arg("strike") = 100.0, py::arg("rate") = 0.04, py::arg("vol") = 0.20,
               py::arg("expiry") = 1.0, py::arg("nodes") = 401, py::arg("steps") = 250,
               py::arg("upper_barrier") = std::nullopt, py::call_guard<py::gil_scoped_release>());
    module.def("basket_call", &basket_call, py::arg("spot_x") = 100.0, py::arg("spot_y") = 100.0,
               py::arg("strike") = 100.0, py::arg("rate") = 0.04, py::arg("vol_x") = 0.20,
               py::arg("vol_y") = 0.20, py::arg("correlation") = 0.25, py::arg("expiry") = 1.0,
               py::arg("nodes") = 161, py::arg("steps") = 240,
               py::call_guard<py::gil_scoped_release>());
}
