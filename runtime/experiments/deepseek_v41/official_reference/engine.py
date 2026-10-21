"""Layer-major execution of the official V4.1 model with exact token-major semantics.

The official decode loop is token-major: every forward runs layers 0..39 for one step.
V4.1 layers talk to each other through ``model.shared_attn`` (a module global):

* ``compress_kv``  written by every KV source (2, 8, 14, 20) at every step; read by the
  layers that follow it.  The cache is append-only, so a reader at step t sees the same
  rows [0, compress_len(t)) in the source's final cache.
* ``topk_idxs``    written by every index source (2, 8, 14, 20, 24, 28, 32, 36) at every
  step; read by the following reuse layers in the same step.
* ``candidates``   written by the candidate source (20) at every step; read by 24..36.
* ``index_k``      written by an index-key owner (2, 8, 14, 20) ONLY when its compressor
  emitted a latent at this step, but read by every index source.  Ratio-2 owners emit
  nothing at even decode positions, so in the September model.py's stepwise decode (the
  1017 source publishes every owner's own keys on every call) they read the
  previous publisher there: layer 20's key cache as of the previous step
  (``index_k_policy="official"``, diagnostics).  Mirage's contract R-own -- the default,
  ``index_k_policy="owner"`` -- makes every owner read its own cache, which is what the
  official start_pos == 0 prefill does.

This engine runs layer-major (each layer's weights are loaded once and the layer runs every
step of a pass) and reproduces the token-major ``shared_attn`` values exactly: sources'
per-step ``topk_idxs``/``candidates`` are recorded and replayed; caches are append-only.
Under the official policy the one read layer-major cannot serve in the same pass -- an
owner's stale ``index_k`` read, which needs layer 20's keys of earlier rows -- is served by
splitting the schedule into passes so that the needed rows were produced by an earlier
pass; under R-own there is a single pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from official_source import require

STATE_NAMES = (
    "attn.window_kv_cache",
    "attn.compress_kv_cache",
    "attn.compressor.kv_state",
    "attn.compressor.score_state",
    "attn.indexer.k_cache",
)


@dataclass(frozen=True)
class Step:
    """One official forward call: ``rows`` tokens starting at absolute ``start``."""

    index: int
    start: int
    rows: int


class Layout:
    """Static V4.1 layer structure derived from ModelArgs (model.py semantics)."""

    def __init__(self, margs):
        self.n_layers = margs.n_layers
        self.ratios = list(margs.compress_ratios[: margs.n_layers])
        self.kv_sources = [x for x in margs.kv_source_layers if x < margs.n_layers]
        self.index_sources = [
            x for x in margs.index_source_layers if x < margs.n_layers
        ]
        self.owners = [x for x in self.index_sources if x in self.kv_sources]
        self.candidate_source = margs.candidate_source_layer
        self.index_topk = margs.index_topk
        self.window = margs.window_size

    @staticmethod
    def last_at_or_before(sources: list[int], layer: int) -> int | None:
        found = [x for x in sources if x <= layer]
        return found[-1] if found else None

    def kv_source_of(self, layer: int) -> int | None:
        return (
            self.last_at_or_before(self.kv_sources, layer)
            if self.ratios[layer]
            else None
        )

    def index_source_of(self, layer: int) -> int | None:
        if not self.ratios[layer]:
            return None
        return self.last_at_or_before(self.index_sources, layer)

    def emits_latent(self, layer: int, step: Step) -> bool:
        """Compressor.forward returns a latent at this step (and so publishes index_k)."""
        ratio = self.ratios[layer]
        if layer not in self.kv_sources or ratio == 0:
            return False
        if ratio == 1:
            return True
        if step.start == 0:
            return step.rows >= ratio
        if step.rows == 1:
            return (step.start + 1) % ratio == 0
        return True  # aligned multi-row chunk (legacy aligned-C16 adapter): all groups complete

    def compress_len(self, layer: int, step: Step) -> int:
        ratio = self.ratios[layer]
        return (step.start + step.rows) // ratio if ratio else 0

    def check_subset(self, layers: list[int]) -> None:
        require(
            layers == list(range(layers[0], layers[-1] + 1)),
            "layers must be contiguous",
        )
        require(
            layers[0] == 0 or layers[0] in self.kv_sources,
            "a layer subset must start at layer 0 or at a KV source "
            f"{self.kv_sources}: reuse layers need their source's same-step outputs",
        )


def stale_publisher(layout: Layout, layer: int, step: Step, steps: list[Step]) -> tuple:
    """Who last wrote ``shared_attn.index_k`` before ``layer`` runs ``step`` (token-major).

    Returns ("step", owner, step_index) for a publication inside the schedule, or
    ("before", owner) when it happened before the schedule started.  All owners of the
    full model count, even in a layer-subset run.
    """
    position = step.index
    require(steps[position] == step, "schedule step indices must be 0..N-1 in order")
    for index in range(position, -1, -1):
        current = steps[index]
        owners = [
            o
            for o in layout.owners
            if (index < position or o < layer) and layout.emits_latent(o, current)
        ]
        if owners:
            return ("step", owners[-1], index)
    return ("before", layout.owners[-1] if layout.owners else None)


def plan_passes(
    layout: Layout,
    steps: list[Step],
    run_layers: list[int],
    *,
    policy: str,
    exact_scores: bool,
    injected_rows: int,
) -> list[list[Step]]:
    """Split the schedule so every stale index_k read finds its rows already produced.

    A stale read by owner layer L at step t (policy "official") uses the key cache of the
    last publisher; when that publisher is in the run and published inside the schedule,
    the rows [0, compress_len_L(t)) of its cache must come from an earlier pass
    (layer-major runs L before the publisher inside one pass).  The selection only
    depends on those rows when compress_len > index_topk; ``exact_scores`` also demands
    them for recorded scores.  Publishers outside the run are served by injected history.
    """
    if policy != "official" or not steps:
        return [list(steps)]
    running = [o for o in layout.owners if o in run_layers]
    produced = {o: injected_rows // max(layout.ratios[o], 1) for o in layout.owners}
    pending = dict(produced)
    passes: list[list[Step]] = [[]]
    for step in steps:
        needs_split = False
        for layer in running:
            if layout.emits_latent(layer, step):
                continue
            rows = layout.compress_len(layer, step)
            if rows == 0 or (not exact_scores and rows <= layout.index_topk):
                continue
            kind = stale_publisher(layout, layer, step, steps)
            publisher = kind[1]
            if kind[0] != "step" or publisher <= layer or publisher not in running:
                continue
            if produced.get(publisher, 0) < rows:
                needs_split = True
        if needs_split and passes[-1]:
            produced = dict(pending)
            passes.append([])
        passes[-1].append(step)
        for owner in running:
            if layout.emits_latent(owner, step):
                pending[owner] = max(pending[owner], layout.compress_len(owner, step))
    return passes


def fold_wo_a(
    weight: torch.Tensor, scale: torch.Tensor, block: int = 32
) -> torch.Tensor:
    """FP8 wo_a with ``block`` x ``block`` UE8M0 scales -> BF16 (the frozen Oracle fold)."""
    value = weight.unflatten(0, (-1, block)).unflatten(-1, (-1, block)).float()
    value = value * scale[:, None, :, None].float()
    return value.flatten(2, 3).flatten(0, 1).bfloat16()


def rank_shard(
    value: torch.Tensor, target_shape, rank: int, world: int = 2
) -> torch.Tensor:
    """convert.py's TP split: narrow the one axis where checkpoint and rank shapes differ.

    Rank r of world N takes [size r, size (r + 1)) of that axis (embed, head, wq_b,
    indexer wq_b / weights_proj, wo_a, attn_sink: dim 0; wo_b: dim 1).  Engram tables are
    not sharded here (tables.py reads their rows on demand)."""
    if tuple(value.shape) == tuple(target_shape):
        return value
    axes = [a for a in range(value.dim()) if value.shape[a] != target_shape[a]]
    require(
        len(axes) == 1,
        f"TP{world} shard shape differs: {tuple(value.shape)} vs {tuple(target_shape)}",
    )
    axis = axes[0]
    require(
        value.shape[axis] == target_shape[axis] * world, f"TP{world} split is not even"
    )
    size = target_shape[axis]
    return value.narrow(axis, rank * size, size).contiguous()


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


@dataclass
class StepCapture:
    """What the hooks of one rank saw during one (layer, step)."""

    values: dict = field(default_factory=dict)
    sparse: list = field(default_factory=list)
    hc_post: list = field(default_factory=list)
    hc_mixes: list = field(default_factory=list)
    reductions: list = field(default_factory=list)
    scope: list = field(default_factory=list)


class Runner:
    """All ranks of the official model at world N (``world.size``) on one device, layer by
    layer.  Every rank has its own modules (official shard shapes at world_size N), its
    own replicated state and its own capture; hidden outputs must agree bit for bit."""

    def __init__(
        self,
        official,
        kernel,
        ckpt,
        margs,
        device,
        world,
        *,
        layers: list[int],
        steps: list[Step],
        policy: str,
        engram_layout,
        detail: bool,
    ):
        self.official, self.kernel, self.ckpt = official, kernel, ckpt
        self.margs, self.device, self.world = margs, device, world
        self.size = world.size
        self.layout = Layout(margs)
        self.layers, self.steps, self.policy = layers, steps, policy
        self.engram_layout = engram_layout
        self.detail = detail
        self.states: dict[int, list[dict]] = {}
        self.published: list = [None] * self.size  # injected layer-20-like key cache
        self.published_rows = 0
        self.final_rows: dict[int, int] = {}  # owner -> key rows final before this pass
        self.unscored: set = (
            set()
        )  # (layer, step) whose stale-read scores used placeholders
        self.records: dict = {}
        self.blocks: list = [None] * self.size
        self.captures: list = [None] * self.size
        self.expert_loads = 0
        self.expert_bytes = 0
        world.observer = self.observe_reduction
        self._install_sparse_capture()

    # ------------------------------------------------------------------ state
    def initial_states(self, layer: int) -> dict:
        m, lay = self.margs, self.layout
        ratio = lay.ratios[layer]
        bf16, f32, dev = torch.bfloat16, torch.float32, self.device
        states = {
            "attn.window_kv_cache": torch.zeros(
                (m.max_batch_size, m.window_size, m.head_dim), dtype=bf16, device=dev
            )
        }
        if layer in lay.kv_sources:
            rows = m.max_seq_len // ratio
            states["attn.compress_kv_cache"] = torch.zeros(
                (m.max_batch_size, rows, m.head_dim), dtype=bf16, device=dev
            )
            if ratio > 1:
                tail = (m.max_batch_size, ratio, m.head_dim)
                states["attn.compressor.kv_state"] = torch.zeros(
                    tail, dtype=f32, device=dev
                )
                states["attn.compressor.score_state"] = torch.full(
                    tail, float("-inf"), dtype=f32, device=dev
                )
        if layer in lay.owners:
            states["attn.indexer.k_cache"] = torch.zeros(
                (m.max_batch_size, m.max_seq_len // ratio, m.index_head_dim),
                dtype=bf16,
                device=dev,
            )
        return states

    def prepare_states(self) -> None:
        for layer in self.layers:
            if layer not in self.states:
                self.states[layer] = [
                    self.initial_states(layer) for _ in range(self.size)
                ]

    # ------------------------------------------------------------ construction
    def construct(self, layer: int, rank: int):
        """model.Block for one rank (rank shard shapes), routed Experts on meta."""
        official, margs = self.official, self.margs
        official.world_size, official.rank = self.size, rank
        original_expert = official.Expert

        class MetaRoutedExpert(original_expert):
            """Routed Experts start on meta and are loaded when first called."""

            def __init__(self, dim, inter_dim, dtype=None, swiglu_limit=0.0):
                if dtype == torch.float4_e2m1fn_x2:
                    with torch.device("meta"):
                        super().__init__(
                            dim, inter_dim, dtype=dtype, swiglu_limit=swiglu_limit
                        )
                else:
                    super().__init__(
                        dim, inter_dim, dtype=dtype, swiglu_limit=swiglu_limit
                    )

        official.Expert = MetaRoutedExpert
        try:
            with torch.device(self.device):
                return official.Block(layer, margs, self.engram_layout).eval()
        finally:
            official.Expert = original_expert

    def build_ranks(self, layer: int) -> list:
        """Every rank's block; each checkpoint tensor is read once and sharded per rank."""
        blocks = [self.construct(layer, rank) for rank in range(self.size)]
        prefix = f"layers.{layer}."
        params = [dict(block.named_parameters()) for block in blocks]
        for name in params[0]:
            if ".experts." in name and "shared_experts" not in name:
                continue
            key = prefix + name
            if name == "attn.wo_a.weight":
                value = fold_wo_a(
                    self.ckpt.tensor(key), self.ckpt.tensor(prefix + "attn.wo_a.scale")
                )
            else:
                value = self.ckpt.tensor(key)
            for rank in range(self.size):
                param = params[rank][name]
                shard = rank_shard(value, tuple(param.shape), rank, self.size)
                if param.dtype == torch.float4_e2m1fn_x2 and shard.dtype == torch.int8:
                    shard = shard.view(torch.float4_e2m1fn_x2)
                with torch.no_grad():
                    param.data.copy_(shard.to(device=self.device, dtype=param.dtype))
        return [
            self.finish_block(block, layer, rank) for rank, block in enumerate(blocks)
        ]

    def finish_block(self, block, layer: int, rank: int):
        prefix = f"layers.{layer}."
        if block.engram is not None:
            block.engram.embed.bind(
                self.ckpt, prefix + "engram.embed.weight", prefix + "engram.embed.scale"
            )
        self._lazy_experts(block, layer)
        buffers = dict(block.named_buffers())
        for name, value in self.states[layer][rank].items():
            require(
                name in buffers
                and buffers[name].shape == value.shape
                and buffers[name].dtype == value.dtype,
                f"layer {layer} state inventory differs: {name}",
            )
            owner = block
            parts = name.split(".")
            for part in parts[:-1]:
                owner = getattr(owner, part)
            owner._buffers[parts[-1]] = value
        unbound = [
            n for n in buffers if n in STATE_NAMES and n not in self.states[layer][rank]
        ]
        require(not unbound, f"unbound layer state buffers: {unbound}")
        self._install_hooks(block)
        return block

    def _lazy_experts(self, block, layer: int) -> None:
        prefix = f"layers.{layer}.ffn.experts."
        runner = self

        def loader(index):
            def hook(module, _inputs):
                if getattr(module, "_mirage_loaded", False):
                    return
                for projection in ("w1", "w2", "w3"):
                    linear = getattr(module, projection)
                    weight = runner.ckpt.tensor(f"{prefix}{index}.{projection}.weight")
                    scale = runner.ckpt.tensor(f"{prefix}{index}.{projection}.scale")
                    require(
                        tuple(weight.shape) == tuple(linear.weight.shape)
                        and tuple(scale.shape) == tuple(linear.scale.shape),
                        f"Expert {layer}/{index} shape differs",
                    )
                    runner.expert_bytes += weight.numel() + scale.numel()
                    param = torch.nn.Parameter(
                        weight.view(torch.float4_e2m1fn_x2).to(runner.device),
                        requires_grad=False,
                    )
                    scale_param = torch.nn.Parameter(
                        scale.to(runner.device), requires_grad=False
                    )
                    param.scale = scale_param
                    linear.weight = param
                    linear.scale = scale_param
                module._mirage_loaded = True
                runner.expert_loads += 1

            return hook

        for index, expert in enumerate(block.ffn.experts):
            if expert is not None:
                expert.register_forward_pre_hook(loader(index))

    # --------------------------------------------------------------- capture
    def _capture(self):
        rank = self.world.current_rank()
        return self.captures[rank] if 0 <= rank < self.size else None

    def _install_sparse_capture(self) -> None:
        official = self.official
        original = official.sparse_attn
        runner = self

        def traced(q, kv, attn_sink, topk_idxs, softmax_scale):
            out = original(q, kv, attn_sink, topk_idxs, softmax_scale)
            capture = runner._capture()
            if capture is not None:
                # kv and topk_idxs are fresh tensors model.py never writes again; the
                # output is rotated in place afterwards, so it is copied.
                capture.sparse.append(
                    (
                        q.detach().clone() if runner.detail else None,
                        kv.detach(),
                        topk_idxs.detach(),
                        out.detach().clone(),
                    )
                )
            return out

        official.sparse_attn = traced

    def _install_hooks(self, block) -> None:
        runner = self

        def store(role):
            def hook(_module, _inputs, output):
                capture = runner._capture()
                if capture is None:
                    return
                if role == "route":
                    capture.values["route_weights"] = output[0].detach().clone()
                    capture.values["route_ids"] = output[1].detach().to(torch.int32)
                else:
                    capture.values[role] = output.detach().clone()

            return hook

        for role, module in (
            ("attn_input", block.attn_norm),
            ("attn_output", block.attn),
            ("ffn_input", block.ffn_norm),
            ("route", block.ffn.gate),
            ("ffn_output", block.ffn),
        ):
            module.register_forward_hook(store(role))
        if block.engram is not None:
            block.engram.wkv.register_forward_hook(store("engram_kv"))
        if block.attn.indexer is not None and self.detail:
            # raw weights_proj output (before the 2**-6 scale), this rank's 32/N heads
            block.attn.indexer.weights_proj.register_forward_hook(
                store("index_weights")
            )
        original_post, original_mixes = block.hc_post, block.hc_mixes

        def traced_post(x, residual, post, comb):
            result = original_post(x, residual, post, comb)
            capture = runner._capture()
            if capture is not None:
                capture.hc_post.append(result.detach().clone())
            return result

        def traced_mixes(x, hc_fn, hc_scale, hc_base):
            result = original_mixes(x, hc_fn, hc_scale, hc_base)
            capture = runner._capture()
            if capture is not None and runner.detail:
                capture.hc_mixes.append(tuple(t.detach().clone() for t in result))
            return result

        block.hc_post = traced_post
        block.hc_mixes = traced_mixes
        scoped = [("wo_b", block.attn.wo_b), ("moe", block.ffn)]
        if block.attn.indexer is not None:
            scoped.append(("index_score", block.attn.indexer))
        if block.engram is not None:
            scoped.append(("engram_rows", block.engram.embed))
        for name, module in scoped:

            def enter(_module, _inputs, name=name):
                capture = runner._capture()
                if capture is not None:
                    capture.scope.append(name)

            def leave(_module, _inputs, _output):
                capture = runner._capture()
                if capture is not None and capture.scope:
                    capture.scope.pop()

            module.register_forward_pre_hook(enter)
            module.register_forward_hook(leave)

    def observe_reduction(self, kind: str, slots: list, result) -> None:
        """RankWorld observer (called before the R4 result is written back)."""
        if kind != "all_reduce":
            return
        for rank in range(self.size):
            capture = self.captures[rank]
            if capture is None or not capture.scope:
                continue
            scope = capture.scope[-1]
            if scope == "index_score" or self.detail:
                capture.reductions.append(
                    (scope, slots[rank].detach().clone(), result.clone())
                )

    # ------------------------------------------------------------------ replay
    def _replay(self, shared, rank: int, layer: int, step: Step) -> None:
        """Set the thread-local shared_attn to its token-major value before this call."""
        lay = self.layout
        if not lay.ratios[layer]:
            return
        source = lay.kv_source_of(layer)
        require(
            source in self.states,
            f"layer {layer} needs its KV source {source} in the run",
        )
        shared.compress_kv = self.states[source][rank].get("attn.compress_kv_cache")
        index_source = lay.index_source_of(layer)
        if index_source is not None and index_source != layer:
            shared.topk_idxs = self.records[(index_source, step.index)][rank][
                "topk_idxs"
            ]
        candidate = lay.candidate_source
        if 0 <= candidate < layer and candidate in self.layers:
            shared.candidates = self.records[(candidate, step.index)][rank][
                "candidates"
            ]
        if layer not in lay.index_sources:
            return
        if self.policy == "owner" and layer in lay.owners:
            shared.index_k = self.states[layer][rank]["attn.indexer.k_cache"]
            return
        publisher = stale_publisher(lay, layer, step, self.steps)[1]
        needed = lay.compress_len(layer, step)
        stale = needed and not lay.emits_latent(layer, step) and publisher != layer
        # The selection only depends on the keys when compress_len > index_topk; below
        # that, keys that are not available yet make only the (unused) scores inexact.
        selection_free = needed <= lay.index_topk
        if publisher in self.layers:
            shared.index_k = self.states[publisher][rank]["attn.indexer.k_cache"]
            # A publisher above this layer runs later in layer-major order: only the rows
            # of earlier passes (or injected history) exist when this layer runs.
            if (
                stale
                and publisher > layer
                and needed > self.final_rows.get(publisher, 0)
            ):
                require(
                    selection_free,
                    f"pass plan lets layer {layer} at {step.start} read "
                    f"unfinished rows of layer {publisher}",
                )
                self.unscored.add((layer, step.index))
        elif stale:
            if self.published[rank] is not None and needed <= self.published_rows:
                shared.index_k = self.published[rank]
            else:
                require(
                    selection_free,
                    f"layer {layer} at position {step.start} reads the index keys published by "
                    f"layer {publisher}, which is not in the run: inject published_index_k with "
                    f">= {needed} rows",
                )
                shared.index_k = torch.zeros(
                    (1, needed, self.margs.index_head_dim),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self.unscored.add((layer, step.index))
        else:
            shared.index_k = None

    # -------------------------------------------------------------- execution
    def step_task(self, rank: int, layer: int, step: Step, h, pre_mix, hashes):
        block = self.blocks[rank]
        shared = self.official.shared_attn
        self._replay(shared, rank, layer, step)
        capture = StepCapture()
        self.captures[rank] = capture
        try:
            x = h
            if block.engram is not None:
                x = block.engram(
                    x, hashes[:, :, block.engram.layer_hash_index, :], None
                )
            out, pre = block(x, step.start, pre_mix, None)
        finally:
            self.captures[rank] = None
        publication = {"topk_idxs": shared.topk_idxs, "candidates": shared.candidates}
        return x, out, pre, publication, capture

    def projection_task(self, rank: int, layer: int, step: Step, h, pre_mix):
        """Only the state writes of a ratio-1 KV source's decode call (CED projection).

        model.py Attention.forward/_compress_kv/Indexer.forward, restricted to what later
        rows and layers read: the window ring slot, the index key (from the latent BEFORE
        it is rotated) and the rotated, FP4-quantized compressed row.  No query, sparse
        attention, output projections or FFN; the hidden output is not produced."""
        official = self.official
        block = self.blocks[rank]
        attn = block.attn
        require(
            step.rows == 1
            and attn.compress_ratio == 1
            and attn.is_kv_source
            and attn.indexer is not None
            and attn.indexer.owns_k,
            "projection-only steps are defined for a ratio-1 KV + index-key source",
        )
        x = block.attn_norm(block.hc_pre(h, pre_mix))
        rd = attn.rope_head_dim
        freqs = attn.freqs_cis[step.start : step.start + 1]
        attn._window_kv(x, freqs, step.start)
        latent = attn.compressor(x, step.start)
        indexer = attn.indexer
        if indexer.freqs_cis is None:
            indexer.freqs_cis = attn.freqs_cis
        key = indexer.k_norm(indexer.wk(latent))
        official.apply_rotary_emb(
            key[..., -rd:], indexer.freqs_cis[step.start].unsqueeze(0)
        )
        official.fp4_act_quant(key, official.fp4_block_size, True)
        indexer.k_cache[:1, step.start : step.start + 1] = key
        official.apply_rotary_emb(
            latent[..., -rd:], attn.freqs_cis[step.start].unsqueeze(0)
        )
        official.fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
        attn.compress_kv_cache[:1, step.start : step.start + 1] = latent

    def run_layer(
        self,
        layer: int,
        steps: list[Step],
        inputs: dict,
        hashes: dict,
        on_step,
        project: frozenset = frozenset(),
    ) -> None:
        """Run ``layer`` for ``steps`` on every rank.

        ``inputs[step.index] = (h, pre_mix)`` is replaced by the layer's output;
        ``on_step(layer, step, x_in, captures)`` (one capture per rank) sees every full
        call.  Steps whose index is in ``project`` only write the layer's state
        (projection_task).
        """
        self.blocks = self.build_ranks(layer)
        lay = self.layout
        ranks = range(self.size)
        try:
            for step in steps:
                h, pre_mix = inputs[step.index]
                if step.index in project:
                    self.world.run(
                        *[
                            lambda r=r, s=step, h=h, p=pre_mix: self.projection_task(
                                r, layer, s, h, p
                            )
                            for r in ranks
                        ]
                    )
                    continue
                step_hashes = hashes.get(step.index)
                results = self.world.run(
                    *[
                        lambda r=r, s=step, h=h, p=pre_mix, x=step_hashes: self.step_task(
                            r, layer, s, h, p, x
                        )
                        for r in ranks
                    ]
                )
                x0, out0, pre0, _, _ = results[0]
                for rank, (x, out, pre, _, _) in enumerate(results[1:], 1):
                    for name, a, b in (
                        ("input", x0, x),
                        ("hidden", out0, out),
                        ("pre_mix", pre0, pre),
                    ):
                        require(
                            bits_equal(a, b),
                            f"TP{self.size} rank {rank} diverged from rank 0: layer "
                            f"{layer} position {step.start} {name}",
                        )
                if layer in lay.index_sources or layer == lay.candidate_source:
                    self.records[(layer, step.index)] = [r[3] for r in results]
                inputs[step.index] = (out0, pre0)
                on_step(layer, step, x0, tuple(r[4] for r in results))
        finally:
            self.blocks = [None] * self.size
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def forget_records(self, layers_done: int) -> None:
        """Drop publications no remaining layer of this pass will read."""
        lay = self.layout
        keep = set()
        for layer in self.layers:
            if layer < layers_done:
                continue
            for source in (lay.index_source_of(layer), lay.candidate_source):
                if source is not None and source >= 0:
                    keep.add(source)
        for key in [k for k in self.records if k[0] not in keep]:
            del self.records[key]

    # ------------------------------------------------------------------- head
    def head(self, norms: list, heads: list, h, pre_mix, *, full_logits: bool = False):
        """Official Transformer.forward tail on every rank: hc_pre, norm, ParallelHead."""
        official = self.official

        def task(rank):
            x = official.Block.hc_pre(None, h, pre_mix)
            normed = norms[rank](x)
            logits = heads[rank](normed, full_logits=full_logits)
            return x, normed, logits

        results = self.world.run(*[lambda r=r: task(r) for r in range(self.size)])
        for rank, values in enumerate(results[1:], 1):
            for name, a, b in zip(("collapsed", "norm", "logits"), results[0], values):
                require(
                    bits_equal(a, b),
                    f"TP{self.size} rank {rank} diverged in the head: {name}",
                )
        return results[0]
