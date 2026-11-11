"""Prints 8 losses of the test GPT and the hash of its compiled step, under FSDP and TP, with AdamW and Muon."""

import functools
import hashlib
import re

import jax
import test_e2e

import jaxmage as jm

CASES = (("fsdp", jm.FSDP, (2, 2), ("data", "fsdp")), ("tp", jm.TP, (1, 2, 2), ("data", "fsdp", "tp")))


def main() -> None:
    """Prints one line per case: run it at two commits, on 4 host CPU devices, and compare the outputs.

    Equal losses show equal numerics: each loss prints as float.hex. Equal hashes show an equal program: the hash is
    the sha256 of the step's compiled HLO text, without each instruction's metadata and without the tables of files,
    functions, locations and stack frames. A change of a traced name changes the hash too.

        JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 python tests/bit_identity.py
    """
    for name, rules, shape, axes in CASES:
        for optimizer in ("adamw", "muon"):
            with jax.set_mesh(jax.make_mesh(shape, axes)), jm.rules(rules):
                opt, batches = jax.jit(functools.partial(test_e2e.init, optimizer, stack=jm.Stacked))(), test_e2e.tokens(8)
                hlo = str(test_e2e.train_step.lower(opt, batches[0]).compile().as_text())
                losses = test_e2e.train(opt, batches)[0]
            print(name, optimizer, hashlib.sha256(re.sub(r"(?m)^\d+ .*\n|, metadata=\{[^}]*\}", "", hlo).encode()).hexdigest(), *(float(x).hex() for x in losses))


if __name__ == "__main__":
    main()
