"""Moving a process's batch onto the mesh."""

from typing import Any

import jax
import jaxtyping as jt


def global_array(rows: jt.PyTree, spec: jax.P = jax.P(("data", "fsdp"))) -> Any:
    """Returns the global arrays of this process's rows, split by spec over the mesh of jax.set_mesh."""
    return jax.tree.map(lambda r: jax.make_array_from_process_local_data(spec, r), rows)
