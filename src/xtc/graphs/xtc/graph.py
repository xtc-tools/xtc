#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from typing_extensions import override
from collections.abc import Sequence, Mapping
from typing import TypeAlias, cast, Any
from pathlib import Path

from packaging.version import Version

from xtc import __version__
from xtc.itf.graph import Graph
from xtc.itf.data import TensorType, Tensor

from .node import XTCNode
from .utils import XTCGraphUtils
from .data import XTCTensor, XTCTensorType
from yaml import dump as yaml_dump, safe_dump

__all__ = [
    "XTCGraph",
]


DefLoc: TypeAlias = "XTCNode"
UseLoc: TypeAlias = "XTCNode"
InputsType: TypeAlias = list[UseLoc]
OutputsType: TypeAlias = list[DefLoc]
NodesType: TypeAlias = list["XTCNode"]


class XTCGraph(Graph):
    def __init__(self, name: str | None = None) -> None:
        self._inputs: InputsType = []
        self._outputs: OutputsType = []
        self._nodes: NodesType = []
        self._name = name
        self._inputs_types: list[XTCTensorType] | None = None
        self._outputs_types: list[XTCTensorType] | None = None

    @property
    @override
    def name(self) -> str:
        return "" if self._name is None else self._name

    @property
    @override
    def nodes(self) -> Mapping[str, XTCNode]:
        return {node.uid: node for node in self._nodes}

    @property
    @override
    def inputs(self) -> Sequence[str]:
        return [node.uid for node in self._inputs]

    @property
    @override
    def outputs(self) -> Sequence[str]:
        return [node.uid for node in self._outputs]

    @property
    @override
    def inputs_nodes(self) -> Sequence["XTCNode"]:
        return self._inputs

    @property
    @override
    def outputs_nodes(self) -> Sequence["XTCNode"]:
        return self._outputs

    @property
    @override
    def inputs_types(self) -> Sequence[XTCTensorType] | None:
        return self._inputs_types

    @property
    @override
    def outputs_types(self) -> Sequence[XTCTensorType] | None:
        return self._outputs_types

    def add_nodes(self, nodes: NodesType) -> None:
        self._nodes.extend(nodes)

    def set_inputs(self, inputs: InputsType) -> None:
        self._inputs = inputs

    def set_outputs(self, outputs: OutputsType) -> None:
        self._outputs = outputs

    @override
    def forward_types(
        self, inputs_types: Sequence[TensorType]
    ) -> Sequence[XTCTensorType]:
        assert len(inputs_types) == len(self._inputs), (
            f"forward types inputs size mismatch: {len(inputs_types)} != {len(self._inputs)}"
        )
        nodes = XTCGraphUtils.get_nodes_topological(self._nodes)
        self._inputs_types = [
            cast(XTCTensorType, inp_type) for inp_type in inputs_types
        ]
        outputs_map = {
            node_uid: cast(XTCTensorType, inp_type)
            for node_uid, inp_type in zip(self.inputs, self._inputs_types)
        }
        for node in nodes:
            inp_types = [outputs_map[node_uid] for node_uid in node.inputs]
            out_types = node.forward_types(inp_types)
            outputs_map[node.uid] = out_types[0]
        self._outputs_types = [outputs_map[node_uid] for node_uid in self.outputs]
        return self._outputs_types

    @override
    def forward(self, inputs: Sequence[Tensor]) -> Sequence[XTCTensor]:
        assert len(inputs) == len(self._inputs), (
            f"forward types inputs size mismatch: {len(inputs)} != {len(self._inputs)}"
        )
        nodes = XTCGraphUtils.get_nodes_topological(self._nodes)
        outputs_map = {
            node_uid: cast(XTCTensor, inp) for node_uid, inp in zip(self.inputs, inputs)
        }
        for node in nodes:
            inps = [outputs_map[node_uid] for node_uid in node.inputs]
            outs = node.forward(inps)
            outputs_map[node.uid] = outs[0]
        outputs = [outputs_map[node_uid] for node_uid in self.outputs]
        return outputs

    @override
    def __str__(self) -> str:
        nodes = XTCGraphUtils.get_nodes_topological_from_seed(
            self._nodes, self._outputs
        )
        graph_str = "graph:\n"
        if self.name != "":
            graph_str += f"  name: {self._name}\n"
        if len(self._inputs) > 0:
            graph_str += "  inputs:\n"
            for idx, node_uid in enumerate(self.inputs):
                inp_type = f" : {self._inputs_types[idx]}" if self._inputs_types else ""
                graph_str += f"  - {node_uid}{inp_type}\n"
        else:
            graph_str += "  inputs: []\n"
        if len(self._outputs) > 0:
            graph_str += "  outputs:\n"
            for idx, node_uid in enumerate(self.outputs):
                out_type = (
                    f" : {self._outputs_types[idx]}" if self._outputs_types else ""
                )
                graph_str += f"  - {node_uid}{out_type}\n"
        else:
            graph_str += "  outputs: []\n"
        if len(self._nodes) > 0:
            graph_str += "  nodes:\n"
            for node in nodes:
                graph_str += f"  - {node.uid}: {node}\n"
        else:
            graph_str += "  nodes: {}\n"
        return graph_str

    def _get_topological_ids(self) -> dict[str, int]:
        nodes = XTCGraphUtils.get_nodes_topological(self._nodes)
        idx = 0
        uid_map = {}
        for node_uid in self.inputs:
            uid_map[node_uid] = idx
            idx += 1
        for node in nodes:
            uid_map[node.uid] = idx
            idx += 1
        return uid_map

    def to_dict(self) -> dict[str, Any]:
        graph_dict: dict[str, Any] = {}
        if self._name:
            graph_dict["name"] = self._name
        graph_dict["inputs"] = [i.to_dict() for i in self._inputs]
        graph_dict["outputs"] = [{"uid": o.to_dict()["uid"]} for o in self._outputs]
        graph_dict["nodes"] = [n.to_dict() for n in self._nodes]
        version = Version(__version__)
        graph_dict["ops_version"] = f"{version.major}.{version.minor}.{version.micro}"
        uid_map = self._get_topological_ids()

        def compact_uids(obj: Any) -> Any:
            if isinstance(obj, dict):
                obj = {k: compact_uids(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                obj = [compact_uids(v) for v in obj]
            elif isinstance(obj, str) and obj[0] == "%":
                obj = f"%{uid_map[obj]}"
            return obj

        return compact_uids(graph_dict)

    def dumps(self) -> str:
        return safe_dump(self.to_dict())

    def dump(self, file_name: str | Path) -> None:
        file_name = Path(file_name)
        file_name.parent.mkdir(exist_ok=True, parents=True)
        with open(file_name, "w") as f:
            yaml_dump(self.to_dict(), f, sort_keys=False)

    @override
    def ops_count(self) -> int:
        dtype = self.ops_dtype()
        # Estimated as the sum of ops counts of all nodes
        ops_count = sum(
            [
                node.operation.ops_count
                for node in self._nodes
                if node.operation.ops_dtype == dtype
            ]
        )
        return ops_count

    @override
    def ops_dtype(self) -> str:
        # Estimated as the dtype of the first operation
        return self._nodes[0].operation.ops_dtype if len(self._nodes) > 0 else "float32"
