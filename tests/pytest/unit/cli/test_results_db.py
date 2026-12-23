#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

import xtc.graphs.xtc.op as O
from xtc.cli.explore import main as explore_main
from xtc.cli.query_results import ResultsDB, main
from xtc.graphs.xtc.graph import XTCGraph
from xtc.itf.graph import Graph
from xtc.itf.search import Strategy
from xtc.search.callback import DBCallback
from xtc.search.explore import CallBacks, Exploration, ExplorationConfig


def _graph() -> XTCGraph:
    x = O.tensor((4, 4), "float32", name="input")
    weights = O.tensor((4, 4), "float32", name="weights")
    with O.graph(name="fused") as gb:
        first = O.matmul(x, weights, name="first")
        second = O.matmul(first, weights, name="second")
        O.relu(second, name="relu")
    return gb.graph


def test_results_key_includes_operator_options(tmp_path: Path) -> None:
    graph = _graph()
    db_file = tmp_path / "results.jsonl"
    callback = DBCallback(str(db_file), "native", 1, "tile_ppwrprp_vr")
    option_sets: list[dict[str, str]] = [{}, {"root": "first"}, {"root": "second"}]
    for i, options in enumerate(option_sets):
        callback.set_graph(graph, operator_options=options)
        callback(([i], 0, 3.0 - i, "tvm"))
    rows = [json.loads(line) for line in db_file.read_text().splitlines()]
    assert all(row["version"] == ["v0.4"] for row in rows)
    assert [row["operator"][3] for row in rows] == option_sets
    assert len({row["operator"][1] for row in rows}) == 3
    assert all(row["operator"][2] == rows[0]["operator"][2] for row in rows)

    # Even a v0.3 row with a matching key and faster time must be ignored.
    legacy = {**rows[0], "version": ["v0.3"], "results": [0, [0.01]]}
    with db_file.open("a") as out:
        out.write(json.dumps(legacy) + "\n")

    db = ResultsDB(str(db_file))
    for row, options in zip(rows, option_sets, strict=True):
        assert db.get_results(graph, operator_options=options) == [row]
        assert db.get_best(graph, operator_options=options) == row
    assert db.get_best(graph) == rows[0]


def test_operator_key_preserves_option_order() -> None:
    graph = _graph()
    opts = {"root": "first", "choice": 1}
    entry = ResultsDB.get_operator(graph, options=opts)
    reversed_entry = ResultsDB.get_operator(
        graph, options=dict(reversed(list(opts.items())))
    )
    assert list(entry[3]) == ["root", "choice"]
    assert list(reversed_entry[3]) == ["choice", "root"]
    assert entry[1] != reversed_entry[1]


@pytest.mark.parametrize("name", ["missing", "input", ""])
def test_operator_rejects_non_compute_root(name: str) -> None:
    with pytest.raises(ValueError, match="expected exactly one graph node"):
        ResultsDB.get_operator(_graph(), options={"root": name})


def test_operator_rejects_ambiguous_root_and_initializer() -> None:
    x = O.tensor((4, 4), "float32", name="input")
    with O.graph() as gb:
        weights = O.tensor((4, 4), "float32", const=True, name="weights")
        y = O.matmul(x, weights, name="duplicate")
        O.relu(y, name="duplicate")
    with pytest.raises(ValueError, match="found 2"):
        ResultsDB.get_operator(gb.graph, options={"root": "duplicate"})
    with pytest.raises(ValueError, match="tensor initializer"):
        ResultsDB.get_operator(gb.graph, options={"root": "weights"})


def test_query_cli_selects_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    graph = _graph()
    graph_file = tmp_path / "graph.yaml"
    graph.dump(graph_file)
    db_file = tmp_path / "results.jsonl"
    callback = DBCallback(str(db_file), "native", 1, "tile_ppwrprp_vr")
    callback.set_graph(graph)
    callback(([11], 0, 0.1, "tvm"))
    callback.set_graph(graph, operator_options={"root": "first"})
    callback(([22], 0, 0.2, "tvm"))

    args = [
        "loop-results",
        "--graph",
        str(graph_file),
        "--db-file",
        str(db_file),
        "--quiet",
    ]
    monkeypatch.setattr(sys, "argv", args)
    main()
    assert "schedule: [11]" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*args, "--node", "first"])
    main()
    assert "schedule: [22]" in capsys.readouterr().out


@pytest.mark.parametrize("node_op", ["matmul", "conv", "conv2d"])
def test_explore_cli_matches_exact_operation_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, node_op: str
) -> None:
    if node_op == "matmul":
        data = O.tensor((4, 4), "float32")
        weights = O.tensor((4, 4), "float32")
    else:
        data = O.tensor((1, 4, 4, 2), "float32")
        weights = O.tensor((3, 3, 2, 4), "float32")
    with O.graph() as gb:
        kernel = (
            O.matmul(data, weights, name="kernel")
            if node_op == "matmul"
            else O.conv2d(data, weights, stride=(1, 1), name="kernel")
        )
        O.relu(kernel, name="output")
    graph_file = tmp_path / "graph.yaml"
    gb.graph.dump(graph_file)
    db_file = tmp_path / "results.jsonl"
    output = tmp_path / "results.csv"

    def evaluate(
        self: Exploration,
        strategy: Strategy,
        sample: list[int],
        graph: Graph,
        callbacks: CallBacks,
    ) -> list[Sequence]:
        assert self.config.node == "kernel"
        result = (sample, 0, 0.1, "mlir")
        for callback in callbacks["result"]:
            callback(result)
        return [result]

    monkeypatch.setattr(Exploration, "evaluate_sample", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loop-explore",
            "--child",
            "--graph-file",
            str(graph_file),
            "--node-op",
            node_op,
            "--opt-level",
            "0",
            "--no-execute",
            "--quiet",
            "--output",
            str(output),
            "--db-file",
            str(db_file),
        ],
    )
    if node_op == "conv":
        with pytest.raises(ValueError, match=r"--node-op 'conv'.*found 0"):
            explore_main()
        return
    explore_main()

    (row,) = map(json.loads, db_file.read_text().splitlines())
    assert row["operator"][3] == {"root": "kernel"}
    manifest = json.loads(output.with_suffix(".csv.meta.json").read_text())
    assert manifest["args"]["node"] == "kernel"
    assert manifest["args"]["node_op"] == node_op


@pytest.mark.parametrize(("node_op", "count"), [("matmul", 2), ("conv2d", 0)])
def test_explore_rejects_non_unique_node_operation(
    tmp_path: Path, node_op: str, count: int
) -> None:
    graph_file = tmp_path / "graph.yaml"
    _graph().dump(graph_file)
    config = ExplorationConfig(
        graph_file=str(graph_file), node_op=node_op, execute=False
    )
    with pytest.raises(ValueError, match=rf"--node-op .*found {count}"):
        Exploration(config).optimize()


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--node", "kernel"], "not allowed with argument --node"),
        ([], "requires --graph-file"),
    ],
)
def test_explore_node_op_argument_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    error: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["loop-explore", *args, "--node-op", "matmul"])
    with pytest.raises(SystemExit) as exc:
        explore_main()
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["resume", "append"])
def test_explore_rejects_reusing_csv_with_different_root(
    tmp_path: Path, mode: str
) -> None:
    output = tmp_path / "results.csv"
    db_file = tmp_path / "results.jsonl"
    graph = _graph()
    first = Exploration(
        ExplorationConfig(
            output=str(output), db_file=str(db_file), node="first", execute=False
        )
    )
    strategy = first.get_strategy(graph)
    first.write_run_manifest(strategy)
    for callback in first.get_result_callbacks(strategy, graph):
        callback(([1, 2, 3], 0, 0.1, "tvm"))
    (row,) = map(json.loads, db_file.read_text().splitlines())
    assert row["operator"][3] == {"root": "first"}

    manifest = output.with_suffix(".csv.meta.json")
    original_manifest = manifest.read_text()
    next_run = Exploration(
        ExplorationConfig(
            output=str(output),
            node="second",
            resume=mode == "resume",
            append=mode == "append",
        )
    )
    with pytest.raises(ValueError, match="schedule root 'second'.*root 'first'"):
        next_run.write_run_manifest(next_run.get_strategy(graph))
    assert manifest.read_text() == original_manifest
