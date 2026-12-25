"""Deterministic covering-array parametrization helpers for tiered test matrices.

Default pytest runs execute a complete covering subset (every value of every
axis, and optionally every 2-way pair across axes) while keeping the full
Cartesian product opt-in via ``--run-slow`` or ``-m slow``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import pytest


def _select_covering_indices(
    lengths: Sequence[int],
    *,
    pairwise: bool = False,
    pair_axes: Sequence[tuple[int, int]] = (),
    always_include: Sequence[tuple[int, ...]] = (),
) -> set[int]:
    """Deterministically select a compact covering subset of Cartesian indices.

    - ``pairwise=False``: selects ``max(lengths)`` rows via balanced cyclic
      rotation so every value of every axis appears at least once and smaller
      axes rotate across distinct peers. Any pairs requested in ``pair_axes``
      are additionally covered greedily.
    - ``pairwise=True``: greedily covers every 2-way pair across all pairs of
      axes (100% 2-way interaction coverage).
    """
    n_axes = len(lengths)
    if n_axes == 0:
        return set()
    all_tuples = list(itertools.product(*(range(n) for n in lengths)))
    if not all_tuples:
        return set()

    index_of = {tup: idx for idx, tup in enumerate(all_tuples)}
    selected: set[int] = set()
    for coord in always_include:
        if coord not in index_of:
            raise ValueError(f"always_include coordinate {coord!r} out of bounds")
        selected.add(index_of[coord])

    if pairwise and n_axes > 1:
        target_pairs = [(i, j) for i in range(n_axes) for j in range(i + 1, n_axes)]
    else:
        max_len = max(lengths)
        primary_axis = lengths.index(max_len)
        for r in range(max_len):
            coords = []
            divisor = 1
            for axis_idx, length in enumerate(lengths):
                if axis_idx == primary_axis:
                    coords.append(r % length)
                else:
                    if divisor * length > max_len:
                        divisor = 1
                    coords.append((r // divisor + axis_idx) % length)
                    divisor *= length
            selected.add(index_of[tuple(coords)])
        target_pairs = list(pair_axes)

    if target_pairs:
        uncovered: set[tuple[int, int, int, int]] = set()
        for i, j in target_pairs:
            for vi in range(lengths[i]):
                for vj in range(lengths[j]):
                    uncovered.add((i, vi, j, vj))
        for idx in selected:
            tup = all_tuples[idx]
            for i, j in target_pairs:
                uncovered.discard((i, tup[i], j, tup[j]))

        while uncovered:
            best_idx = -1
            best_gain = -1
            max_possible = len(target_pairs)
            for idx, tup in enumerate(all_tuples):
                if idx in selected:
                    continue
                gain = sum(1 for i, j in target_pairs if (i, tup[i], j, tup[j]) in uncovered)
                if gain > best_gain:
                    best_gain = gain
                    best_idx = idx
                    if gain == max_possible:
                        break
            if best_idx < 0 or best_gain <= 0:
                break
            selected.add(best_idx)
            chosen = all_tuples[best_idx]
            for i, j in target_pairs:
                uncovered.discard((i, chosen[i], j, chosen[j]))

    # Post-condition: every value of every axis is guaranteed covered.
    for axis_idx, length in enumerate(lengths):
        covered_vals = {all_tuples[idx][axis_idx] for idx in selected}
        assert len(covered_vals) == length, (
            f"axis {axis_idx} missing values: {set(range(length)) - covered_vals}"
        )
    return selected


def covering_parametrize(
    axes: Sequence[tuple[str, Sequence[Any]]],
    *,
    pairwise: bool = False,
    pair_axes: Sequence[tuple[int, int]] = (),
    always_include: Sequence[tuple[int, ...]] = (),
    ids: Callable[..., Any] | Sequence[str] | None = None,
):
    """Parametrize over the Cartesian product of ``axes``, marking extras ``slow``.

    Each entry in ``axes`` is ``(argnames, values)`` where ``argnames`` is a
    single parameter name or comma-separated tuple of names (matching standard
    ``@pytest.mark.parametrize`` semantics). Default runs execute the compact
    covering subset; ``--run-slow`` executes the full Cartesian product.
    """
    names_list: list[str] = []
    is_multi: list[bool] = []
    value_lists: list[list[Any]] = []
    for raw_name, values in axes:
        parts = [part.strip() for part in raw_name.split(",") if part.strip()]
        if not parts:
            raise ValueError(f"empty axis name: {raw_name!r}")
        names_list.extend(parts)
        is_multi.append(len(parts) > 1)
        value_lists.append(list(values))

    lengths = [len(vals) for vals in value_lists]
    core_indices = _select_covering_indices(
        lengths,
        pairwise=pairwise,
        pair_axes=pair_axes,
        always_include=always_include,
    )

    single_arg = len(names_list) == 1
    argnames = names_list[0] if single_arg else ",".join(names_list)

    params: list[Any] = []
    for idx, combo in enumerate(itertools.product(*value_lists)):
        flat: list[Any] = []
        for val, multi in zip(combo, is_multi, strict=True):
            if multi:
                flat.extend(val)
            else:
                flat.append(val)
        value_args = (flat[0],) if single_arg else tuple(flat)
        if idx in core_indices:
            params.append(pytest.param(*value_args))
        else:
            params.append(pytest.param(*value_args, marks=pytest.mark.slow))

    return pytest.mark.parametrize(argnames, params, ids=ids)
