#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from dataclasses import replace

import xtc.graphs.xtc.op as O
from xtc.itf.graph import Graph
from xtc.schedules.consumer_fusion import (
    FusedConsumer,
    XTCGraphConsumerView,
    consumer_chain,
    consumer_schedule,
)
from xtc.schedules.plain_schedule import PlainNodeSchedule, PlainNodeScheduler

I, J, K, dtype = 4, 32, 64, "float32"


def chain_of(graph: Graph, root: str) -> list[FusedConsumer]:
    return consumer_chain(XTCGraphConsumerView(graph), root)


def test_matmul_add_relu_chain():
    a = O.tensor((I, K), dtype, name="A")
    b = O.tensor((K, J), dtype, name="B")
    bias = O.tensor((J,), dtype, name="bias")
    with O.graph(name="matmul_add_relu") as gb:
        m = O.matmul(a, b, name="matmul")
        # fed through operand 1
        s = O.add(bias, m, name="add")
        O.relu(s, name="relu")

    assert chain_of(gb.graph, "matmul") == [
        FusedConsumer("add", aligned=True, dim_map={0: 0, 1: 1}),
        FusedConsumer("relu", aligned=True, dim_map={0: 0, 1: 1}),
    ]


def test_broadcast_first_consumer_not_aligned():
    a = O.tensor((I, K), dtype, name="A")
    b = O.tensor((K, 1), dtype, name="B")
    t = O.tensor((I, J), dtype, name="T")
    with O.graph(name="matmul_broadcast_add") as gb:
        m = O.matmul(a, b, name="matmul")
        s = O.add(m, t, name="add")
        O.relu(s, name="relu")

    assert chain_of(gb.graph, "matmul") == [FusedConsumer("add", aligned=False)]


def test_chain_stops_at_multiple_uses():
    a = O.tensor((I, K), dtype, name="A")
    b = O.tensor((K, J), dtype, name="B")
    with O.graph(name="matmul_relu_add") as gb:
        m = O.matmul(a, b, name="matmul")
        r = O.relu(m, name="relu")
        O.add(r, r, name="add")

    assert [c.name for c in chain_of(gb.graph, "matmul")] == ["relu"]


def test_chain_stops_at_operand_computed_after_root():
    a = O.tensor((I, K), dtype, name="A")
    b = O.tensor((K, J), dtype, name="B")
    with O.graph(name="two_matmuls_add") as gb:
        m = O.matmul(a, b, name="matmul")
        r = O.relu(m, name="relu")
        m2 = O.matmul(a, b, name="matmul2")
        O.add(r, m2, name="add")

    assert [c.name for c in chain_of(gb.graph, "matmul")] == ["relu"]


def test_no_consumer():
    a = O.tensor((I, K), dtype, name="A")
    b = O.tensor((K, J), dtype, name="B")
    with O.graph(name="matmul") as gb:
        O.matmul(a, b, name="matmul")

    assert chain_of(gb.graph, "matmul") == []


def matmul_schedule(permutation: list[str], fuse_axis: str) -> PlainNodeSchedule:
    sch = PlainNodeScheduler("matmul", "matmul", ["i", "j", "k"])
    sch.tile("i", {"i1": 2})
    sch.tile("j", {"j1": 16, "j2": 4})
    sch.interchange(permutation)
    sch.vectorize(["j2"])
    sch.fuse_consumer_at(fuse_axis)
    return sch.get_plain_schedule()


ADD = FusedConsumer("add", aligned=True, dim_map={0: 0, 1: 1})


def test_consumer_schedule_replicates_loops_below_fuse_axis():
    producer = matmul_schedule(["i", "j", "k", "i1", "j1", "j2"], "j")

    schedule = consumer_schedule(producer, ADD, "./j", "add", "add")

    assert schedule is not None
    assert schedule.dims == ["add_i1", "add_j1"]
    assert schedule.permutation == {".": ["./add_i1", "./add_j1", "./add_j2"]}
    assert schedule.tiles == {"./add_i1": {}, "./add_j1": {"./add_j2": 4}}
    assert schedule.vectorization == ["./add_j2"]


def test_consumer_schedule_inherits_unroll_factors():
    producer = replace(
        matmul_schedule(["i", "j", "k", "i1", "j1", "j2"], "j"),
        unrolling={"./i": 1, "./j": 1, "./k": 4, "./i1": 2, "./j1": 3},
    )

    schedule = consumer_schedule(producer, ADD, "./j", "add", "add")

    assert schedule is not None
    # Skip loops enclosing the consumer, the fusion point, and the reduction.
    assert schedule.unrolling == {"./add_i1": 2, "./add_j1": 3}
    assert schedule.vectorization == ["./add_j2"]


def test_consumer_schedule_without_loops_below_fuse_axis():
    producer = matmul_schedule(["i", "j", "i1", "j1", "j2", "k"], "j2")

    assert consumer_schedule(producer, ADD, "./j2", "add", "add") is None
