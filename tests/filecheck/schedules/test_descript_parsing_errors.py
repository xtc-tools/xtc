# RUN: not python %s --unroll 2>&1 | filecheck %s --check-prefix=CHECK-UNROLL
# RUN: not python %s --parallelize 2>&1 | filecheck %s --check-prefix=CHECK-PARALLELIZE
# RUN: not python %s --vectorize 2>&1 | filecheck %s --check-prefix=CHECK-VECTORIZE
# RUN: not python %s --layout-no-pack 2>&1 | filecheck %s --check-prefix=CHECK-LAYOUT-NO-PACK
# RUN: not python %s --layout-output 2>&1 | filecheck %s --check-prefix=CHECK-LAYOUT-OUTPUT
# RUN: not python %s --pack-matrix-index 2>&1 | filecheck %s --check-prefix=CHECK-PACK-MATRIX-INDEX
# RUN: not python %s --pack-loop-no-index 2>&1 | filecheck %s --check-prefix=CHECK-PACK-LOOP-NO-INDEX

import sys
import xtc.graphs.xtc.op as O
from xtc.backends.mlir import Backend
from xtc.schedules.descript import descript_scheduler

I, J, K, dtype = 4, 32, 512, "float32"
a = O.tensor((I, K), dtype, name="A")
b = O.tensor((K, J), dtype, name="B")

with O.graph(name="matmul") as gb:
    O.matmul(a, b, name="C")

graph = gb.graph

impl = Backend(graph)

sch = impl.get_scheduler()

if "--unroll" in sys.argv:
    descript_scheduler(
        scheduler = sch,
        node_name = "C",
        abstract_dims = ["I","J","K"],
        spec = {
            "I": {},
            "K": {"unroll" : ["hello"]},
            "J": {},
        }
    )
elif "--parallelize" in sys.argv:
    descript_scheduler(
        scheduler = sch,
        node_name = "C",
        abstract_dims = ["I","J","K"],
        spec = {
            "I": {"parallelize" : ["hello"]},
            "K": {},
            "J": {},
        }
    )
elif "--vectorize" in sys.argv:
    descript_scheduler(
        scheduler = sch,
        node_name = "C",
        abstract_dims = ["I","J","K"],
        spec = {
            "I": {},
            "K": {},
            "J": {"vectorize" : ["hello"]},
        }
    )
elif "--layout-no-pack" in sys.argv:
    descript_scheduler(
        scheduler = sch,
        node_name = "C",
        abstract_dims = ["I","J","K"],
        abstract_matrix = ["A","B","C"],
        spec = {
            "K": {},
            "B": {"layout" : "(K,J)->(J,K,J#16)"},
            "I": {},
            "J": {},
        }
    )
elif "--layout-output" in sys.argv:
    descript_scheduler(
        scheduler = sch,
        node_name = "C",
        abstract_dims = ["I","J","K"],
        abstract_matrix = ["A","B","C"],
        spec = {
            "I": {},
            "C": {"pack" : None, "layout" : "(I,J)->(J,I,J#16)"},
            "K": {},
            "J": {},
        }
    )
elif "--pack-matrix-index" in sys.argv:
    descript_scheduler(
        scheduler = sch,
        node_name = "C",
        abstract_dims = ["I","J","K"],
        abstract_matrix = ["A","B","C"],
        spec = {
            "K": {},
            "B": {"pack" : (0, None, True)},
            "I": {},
            "J": {},
        }
    )
elif "--pack-loop-no-index" in sys.argv:
    descript_scheduler(
        scheduler = sch,
        node_name = "C",
        abstract_dims = ["I","J","K"],
        abstract_matrix = ["A","B","C"],
        spec = {
            "K": {"pack" : True},
            "I": {},
            "J": {},
        }
    )

# CHECK-UNROLL: `{"unroll" = ['hello']}`: unroll parameter should be True, False, or a string or integer.
# CHECK-PARALLELIZE: `{"parallelize" = ['hello']}`: parallelization parameter should be True, False or a string.
# CHECK-VECTORIZE: `{"vectorize" = ['hello']}`: vectorization parameter should be True, False or a string.
# CHECK-LAYOUT-NO-PACK: `{"layout" = (K,J)->(J,K,J#16)}` on B: layout requires pack.
# CHECK-LAYOUT-OUTPUT: C: the output buffer cannot have a layout.
# CHECK-PACK-MATRIX-INDEX: B: the pack input index should be 1, the index of B, not 0.
# CHECK-PACK-LOOP-NO-INDEX: K: a pack on a loop should be a tuple (input_idx, mtype, pad[, alignment]).
