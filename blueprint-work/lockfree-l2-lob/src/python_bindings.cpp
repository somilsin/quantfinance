#include "lob/replay_engine.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace lob;

PYBIND11_MODULE(lob_py, module) {
    module.attr("SCALE") = scale;
    py::enum_<Side>(module, "Side")
        .value("BID", Side::Bid)
        .value("ASK", Side::Ask);
    py::enum_<Action>(module, "Action")
        .value("ADD", Action::Add)
        .value("MODIFY", Action::Modify)
        .value("CANCEL", Action::Cancel)
        .value("TRADE", Action::Trade);
    py::enum_<Status>(module, "Status")
        .value("ACCEPTED", Status::Accepted)
        .value("UNKNOWN_ORDER", Status::UnknownOrder)
        .value("DUPLICATE_ORDER", Status::DuplicateOrder)
        .value("INVALID_VALUE", Status::InvalidValue)
        .value("CROSSED_BOOK", Status::CrossedBook)
        .value("CAPACITY", Status::Capacity)
        .value("OUT_OF_ORDER", Status::OutOfOrder);

    py::class_<MarketEvent>(module, "Event")
        .def(py::init([](TimestampNs timestamp, OrderId id, Price price, Quantity quantity,
                         Side side, Action action) {
            return MarketEvent{timestamp, id, price, quantity, side, action};
        }), py::arg("timestamp"), py::arg("id"), py::arg("price"), py::arg("quantity"),
            py::arg("side"), py::arg("action"))
        .def_readonly("timestamp", &MarketEvent::timestamp)
        .def_readonly("id", &MarketEvent::id)
        .def_readonly("price", &MarketEvent::price)
        .def_readonly("quantity", &MarketEvent::quantity)
        .def_readonly("side", &MarketEvent::side)
        .def_readonly("action", &MarketEvent::action);
    py::class_<Quote>(module, "Quote")
        .def_readonly("price", &Quote::price)
        .def_readonly("quantity", &Quote::quantity);
    py::class_<Update>(module, "Update")
        .def_readonly("status", &Update::status)
        .def_readonly("matched", &Update::matched);
    py::class_<Snapshot>(module, "Snapshot")
        .def_readonly("timestamp", &Snapshot::timestamp)
        .def_readonly("status", &Snapshot::status)
        .def_readonly("matched", &Snapshot::matched)
        .def_readonly("bid", &Snapshot::bid)
        .def_readonly("ask", &Snapshot::ask)
        .def_readonly("mid_price", &Snapshot::mid_price)
        .def_readonly("microprice", &Snapshot::microprice)
        .def_readonly("imbalance", &Snapshot::imbalance);

    py::class_<OrderBook>(module, "Book")
        .def(py::init<std::size_t>(), py::arg("max_orders") = 8'192)
        .def("apply", &OrderBook::apply)
        .def("on_add", &OrderBook::on_add)
        .def("on_modify", &OrderBook::on_modify)
        .def("on_cancel", &OrderBook::on_cancel)
        .def("on_trade", &OrderBook::on_trade)
        .def("best_bid", &OrderBook::best_bid)
        .def("best_ask", &OrderBook::best_ask)
        .def("mid_price", &OrderBook::mid_price)
        .def("microprice", &OrderBook::microprice)
        .def("order_book_imbalance", &OrderBook::order_book_imbalance);

    py::class_<ReplayEngine>(module, "ReplayEngine")
        .def(py::init<std::size_t>(), py::arg("max_orders") = 8'192)
        .def("run", [](ReplayEngine& engine, const std::vector<MarketEvent>& events,
                        std::size_t depth) {
            std::vector<Snapshot> output(events.size());
            engine.run(events, output, depth);
            return output;
        }, py::arg("events"), py::arg("depth") = 5);
}
