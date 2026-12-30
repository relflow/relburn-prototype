"""Warnings of labels that training read too little to learn, before a pass that relies on them."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from relflow.model import Model

ENOUGH = 10
"""How often training has to read a label for it not to be warned about."""

logger = logging.getLogger("relflow")


def warn(address: str, strata: str, few: int, size: int, least: int) -> None:
    """Warn that `few` of the `size` labels the field at `address` learned had fewer than ``ENOUGH``
    training observations, the fewest `least`, before evaluating `strata`. What it knows goes along as the
    record's ``component``, ``address``, ``strata``, ``underobserved``, ``size``, ``threshold`` and
    ``minimum_observations``."""
    context = {
        "component": "vocabulary",
        "address": address,
        "strata": strata,
        "underobserved": few,
        "size": size,
        "threshold": ENOUGH,
        "minimum_observations": least,
    }
    logger.warning(
        f"'{address}' learned {few} of its {size} labels from fewer than {ENOUGH} observations each: cold-start "
        "representations may affect metrics or predictions. Continue training and evaluate low-exposure labels "
        "separately.",
        extra=context,
    )


def sparse(model: Model, strata: str) -> None:
    """Warn of every field whose labels were read too little, in order of address, before `strata`."""
    profile = model.profiled
    if profile is None:
        return
    for field in sorted(profile.parsed["fields"], key=lambda field: field["address"]):
        if field["kind"] not in ("category", "set", "group") or not field["learned"] or not field["learned"]["labels"]:
            continue
        counts = field["learned"]["counts"]
        if few := sum(count < ENOUGH for count in counts):
            warn(field["address"], strata, few, len(counts), min(counts))
