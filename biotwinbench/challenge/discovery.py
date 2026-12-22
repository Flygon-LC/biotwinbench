"""Independent zero-grid discovery problems across three domains."""

from . import ont_discovery, pol_discovery, telo_discovery


def cases(seed):
    return [case for module in (pol_discovery, telo_discovery, ont_discovery)
            for case in module.cases(seed)]
