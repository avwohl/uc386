"""Protect addresses during both passes of the i386 assembly optimizer."""

from upeep386 import PeepholeOptimizer


class DosPeepholeOptimizer(PeepholeOptimizer):
    """Keep EAX live when a store uses EAX as a base or index.

    upeep386 0.2.2 checks EAX after the stores. Both rewrites load the
    shared value before the first store. Exclude any store that still
    needs the old EAX. Remove these guards once upeep386 checks addresses.
    """

    def _is_zero_imm_store(self, line):
        return (super()._is_zero_imm_store(line)
                and not self._operand_references_reg(line.operands, "eax"))

    def _is_nonzero_imm_store(self, line):
        store = super()._is_nonzero_imm_store(line)
        if store and self._operand_references_reg(line.operands, "eax"):
            return None
        return store
