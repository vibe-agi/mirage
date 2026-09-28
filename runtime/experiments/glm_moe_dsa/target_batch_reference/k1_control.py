"""Pure-host control for the bounded, greedy K1 reference experiment.

This is not an online scheduler. ``base`` is the next Target input position;
``pending`` has already been emitted, and MTP has just proposed ``draft`` using
the actual Target hidden at base-1. The two Target rows consume pending/draft.
EOS and a partial final pair are deliberately outside this experiment's scope.
"""


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def decide(*, base, pending, draft, target_greedy, remaining_tokens,
           position_capacity, vocab_size, eos_ids):
    """Return the commit and next MTP update queue without mutating state.

    ``remaining_tokens`` excludes the already emitted pending token. All
    ``mtp_updates`` use actual post-final-norm Target hidden rows and step 0
    (skip_topk=False); only the final update's greedy is the next proposal.
    Never substitute the MTP recycle_hidden for these verified Target rows.
    """
    _integer(base, "base", 1)
    _integer(position_capacity, "position_capacity", 2)
    _integer(remaining_tokens, "remaining_tokens", 2)
    _integer(vocab_size, "vocab_size", 1)
    if base + 2 > position_capacity:
        raise ValueError("the complete Target M2 pair must fit the cache")
    if not isinstance(target_greedy, (tuple, list)) or len(target_greedy) != 2:
        raise ValueError("exactly two actual Target greedy rows are required")
    if not isinstance(eos_ids, (tuple, list, set, frozenset)):
        raise ValueError("eos_ids must explicitly enumerate the excluded EOS IDs")
    for token in (pending, draft, *target_greedy, *eos_ids):
        if _integer(token, "token ID") >= vocab_size:
            raise ValueError("token ID is outside the vocabulary")
    if any(token in eos_ids for token in (pending, draft, *target_greedy)):
        raise ValueError("EOS handling is outside this bounded K1 experiment")

    correction, bonus = target_greedy
    accepted = draft == correction
    emitted = (draft, bonus) if accepted else (correction,)
    updates = tuple({"position": base + row, "hidden_row": row,
                     "input_id": token}
                    for row, token in enumerate(emitted))
    return {"accepted": accepted, "commit_count": len(emitted),
            "next_base": base + len(emitted), "next_pending": emitted[-1],
            "emitted": emitted, "rejected_slot": None if accepted else base + 1,
            "mtp_updates": updates}


def cache_slot_windows(*, kind, shape, strides, dtype, position):
    """Physical byte windows of one slot in the frozen U8 native cache.

    MLA has contiguous 656-byte token records. The Indexer descriptor is an
    opaque envelope: every 8448-byte page stores K[64,128], THEN scale[64] FP32,
    NOT 64 interleaved 132-byte records. See norm_rope/tools/native_probe.cpp
    run_c2() and indexer_select/src/plugin.cpp's frozen TMA map construction.
    """
    if kind not in ("mla", "indexer") or dtype != "U8":
        raise ValueError("only the frozen MLA/Indexer U8 layouts are supported")
    if not isinstance(shape, (tuple, list)) or len(shape) != 3:
        raise ValueError("cache shape must be [pages, 64, width]")
    if not isinstance(strides, (tuple, list)) or len(strides) != 3:
        raise ValueError("cache strides must have rank three")
    for value in (*shape, *strides):
        _integer(value, "cache dimension/stride", 1)
    width = 656 if kind == "mla" else 132
    if tuple(shape[1:]) != (64, width) or tuple(strides) != (64 * width, width, 1):
        raise ValueError("cache shape/strides differ from the frozen layout")
    if _integer(position, "position") >= shape[0] * 64:
        raise ValueError("rollback slot is outside the cache")
    if kind == "mla":
        return ((position * 656, 656),)
    page, slot = divmod(position, 64)
    return ((page * 8448 + slot * 128, 128),
            (page * 8448 + 8192 + slot * 4, 4))


def restore_slot(before, after, **layout):
    """Host rollback oracle; only the selected slot comes from ``before``.

    The coordinator must pass rejected_slot, never restore the accepted row or
    the whole pre-cycle cache. GPU copies can use cache_slot_windows directly.
    Inputs remain untouched, including on validation failure.
    """
    windows = cache_slot_windows(**layout)
    size = layout["shape"][0] * layout["strides"][0]
    if not isinstance(before, bytes) or not isinstance(after, bytes):
        raise ValueError("host snapshots must be immutable bytes")
    if len(before) != size or len(after) != size:
        raise ValueError("cache snapshot length differs from the full footprint")
    restored = bytearray(after)
    for offset, length in windows:
        restored[offset:offset + length] = before[offset:offset + length]
    return bytes(restored)
