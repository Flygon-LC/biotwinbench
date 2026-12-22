"""Censored reconstruction challenges, independent of the earlier pilots."""

from . import ont_blind, paired_blind, pol_blind, telo_blind


def cases(seed):
    return [
        case
        for module in (pol_blind, telo_blind, ont_blind, paired_blind)
        for case in module.cases(seed)
    ]
