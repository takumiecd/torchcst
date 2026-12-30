"""CPU unit tests for Phase 2 B300 runtime, optimizer, AtomState & compile optimizations."""

from __future__ import annotations

import copy
import gc
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

from torchcst import (
    Atoms,
    AtomState,
    CSTAdam,
    CSTAdamW,
    CSTLinear,
    DefaultRecipe,
    Dispatcher,
    ExecutionPlan,
    LinearBinding,
    LinearInputs,
    chart_presets,
    kernels,
)
from torchcst._backends.cuda.algorithms.split_fourier_update import (
    executor as update_executor,
)
from torchcst._backends.state import tensor_signature
from torchcst.optim import _coordinate_step, _group_validation


def _split_fourier_layer(
    no: int = 16, ni: int = 12, atoms: int = 8, dtype: torch.dtype = torch.float32
) -> CSTLinear:
    return CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=atoms,
        kernel=kernels.split_fourier(),
        dtype=dtype,
    )


# ---------------------------------------------------------------------------
# 1. Lazy AtomState identity buffers & DDP / checkpoint compatibility
# ---------------------------------------------------------------------------


def test_atom_state_identity_buffers_are_lazy_and_absent_from_named_buffers():
    layer = _split_fourier_layer(atoms=32)
    owner = layer.atom_state

    assert owner.layout_version == 0
    assert owner.has_identity_layout is True
    assert owner._buffers["_row_to_id"] is None
    assert owner._buffers["_id_to_row"] is None
    # DDP broadcast_buffers iterates named_buffers(); identity buffers must not appear.
    buf_names = {name for name, _ in layer.named_buffers()}
    assert not any(name.endswith(("_row_to_id", "_id_to_row")) for name in buf_names)

    # Read-only queries, validate, state_dict, deepcopy, and manifests keep buffers lazy.
    expected = torch.arange(32, dtype=torch.int64)
    torch.testing.assert_close(owner.row_to_id, expected)
    torch.testing.assert_close(owner.id_to_row, expected)
    assert owner.row_of(7).item() == 7
    torch.testing.assert_close(
        owner.row_of(torch.tensor([3, 0, 31])), torch.tensor([3, 0, 31])
    )
    owner.validate()

    sd = layer.state_dict()
    assert "atom_state._row_to_id" not in sd
    assert "atom_state._id_to_row" not in sd

    opt_native = CSTAdamW(layer.parameters(), model=layer, orthonormal_frame=True)
    assert opt_native._manifest()["sites"][0][2] == tuple(range(32))

    cloned = copy.deepcopy(layer)
    assert cloned.atom_state.has_identity_layout is True
    assert cloned.atom_state._buffers["_row_to_id"] is None

    # No-op identity relayout stays lazy.
    owner.relayout(expected)
    assert owner.layout_version == 0
    assert owner.has_identity_layout is True
    assert owner._buffers["_row_to_id"] is None


def test_atom_state_lazy_relayout_and_bidirectional_checkpoint_compatibility():
    torch.manual_seed(0)
    src = _split_fourier_layer(atoms=6, dtype=torch.float64)
    perm = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.int64)

    # Non-identity relayout materializes buffers and bumps layout_version.
    src.atom_state.relayout(perm)
    assert src.atom_state.has_identity_layout is False
    assert src.atom_state.layout_version == 1
    assert src.atom_state._buffers["_row_to_id"] is not None
    assert src.atom_state._buffers["_id_to_row"] is not None
    torch.testing.assert_close(src.atom_state.row_to_id, perm)

    # Loading a relayouted checkpoint into a fresh lazy target succeeds with strict=True.
    dst_lazy = _split_fourier_layer(atoms=6, dtype=torch.float64)
    assert dst_lazy.atom_state.has_identity_layout is True
    dst_lazy.load_state_dict(copy.deepcopy(src.state_dict()), strict=True)
    assert dst_lazy.atom_state.has_identity_layout is False
    torch.testing.assert_close(dst_lazy.atom_state.row_to_id, perm)
    torch.testing.assert_close(dst_lazy.atoms.p, src.atoms.p)

    # Loading a fresh lazy checkpoint into a previously relayouted target also works.
    fresh = _split_fourier_layer(atoms=6, dtype=torch.float64)
    dst_lazy.load_state_dict(copy.deepcopy(fresh.state_dict()), strict=True)
    assert dst_lazy.atom_state._buffers["_row_to_id"] is None
    torch.testing.assert_close(
        dst_lazy.atom_state.row_to_id, torch.arange(6, dtype=torch.int64)
    )
    torch.testing.assert_close(dst_lazy.atoms.p, fresh.atoms.p)

    # Loading a legacy checkpoint that includes identity buffers works seamlessly.
    legacy_sd = copy.deepcopy(fresh.state_dict())
    legacy_sd["atom_state._row_to_id"] = torch.arange(6, dtype=torch.int64)
    legacy_sd["atom_state._id_to_row"] = torch.arange(6, dtype=torch.int64)
    dst_legacy = _split_fourier_layer(atoms=6, dtype=torch.float64)
    dst_legacy.load_state_dict(legacy_sd, strict=True)
    torch.testing.assert_close(dst_legacy.atoms.p, fresh.atoms.p)


def test_atom_state_direct_private_buffer_access_materializes_version_zero():
    layer = _split_fourier_layer(atoms=5)
    assert layer.atom_state._buffers["_id_to_row"] is None
    buf = layer.atom_state._id_to_row
    assert buf._version == 0
    assert buf.dtype == torch.int64
    torch.testing.assert_close(buf, torch.arange(5, dtype=torch.int64))


# ---------------------------------------------------------------------------
# 2. Single _ReadParameter read-lease (no double wrapping) & torch.compile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "req_x,req_p,expected_readers",
    [
        (True, True, 1),
        (True, False, 1),
        (False, True, 1),
        (False, False, 0),
    ],
)
def test_cst_linear_attaches_at_most_one_read_lease(req_x, req_p, expected_readers):
    layer = _split_fourier_layer(no=12, ni=8, atoms=6, dtype=torch.float64)
    layer.atoms.p.requires_grad_(req_p)
    x = torch.randn(3, 8, dtype=torch.float64, requires_grad=req_x)

    y = layer(x)
    live = sum(r() is not None for r in layer.atom_state._readers)
    assert live == expected_readers

    if expected_readers > 0:
        with pytest.raises(RuntimeError, match="backward"):
            layer.atom_state.relayout(torch.tensor([1, 2, 3, 4, 5, 0]))
        y.square().sum().backward()
        if req_x:
            assert x.grad is not None
        if req_p:
            assert layer.atoms.p.grad is not None

    del y
    gc.collect()
    layer.atom_state.relayout(torch.tensor([1, 2, 3, 4, 5, 0]))


@pytest.mark.parametrize("req_x,req_p", [(True, True), (True, False), (False, True)])
def test_direct_dispatcher_run_attaches_single_read_lease(req_x, req_p):
    from torchcst._backends.catalog import get_registry

    layer = _split_fourier_layer(no=12, ni=8, atoms=6, dtype=torch.float64)
    layer.atoms.p.requires_grad_(req_p)
    x = torch.randn(3, 8, dtype=torch.float64, requires_grad=req_x)
    binding = LinearBinding(layer.operator)
    dispatcher = Dispatcher(registry=get_registry())
    plan = ExecutionPlan("torch_factored", "v1", DefaultRecipe())

    y = dispatcher.run(binding, LinearInputs(x), plan=plan)
    assert sum(r() is not None for r in layer.atom_state._readers) == 1
    with pytest.raises(RuntimeError, match="backward"):
        layer.atom_state.relayout(torch.tensor([1, 2, 3, 4, 5, 0]))
    y.sum().backward()
    del y
    gc.collect()
    layer.atom_state.relayout(torch.tensor([1, 2, 3, 4, 5, 0]))


def test_cst_linear_torch_compile_fullgraph_matches_eager():
    # Run in an isolated subprocess so loading torch._dynamo inside pytest does
    # not pre-populate Optimizer.zero_grad.__dynamo_disable for unrelated tests.
    source = """
import copy
import torch
from torchcst import CSTLinear, chart_presets, kernels

torch.manual_seed(17)
eager = CSTLinear(
    chart_presets.regular_grid(16),
    chart_presets.regular_grid(12),
    atoms=8,
    kernel=kernels.split_fourier(),
    dtype=torch.float32,
)
compiled_mod = copy.deepcopy(eager)
compiled_fn = torch.compile(compiled_mod, fullgraph=True, backend="eager")

x_eager = torch.randn(4, 12, requires_grad=True)
x_comp = x_eager.detach().clone().requires_grad_(True)

y_eager = eager(x_eager)
y_comp = compiled_fn(x_comp)
torch.testing.assert_close(y_comp, y_eager, rtol=1e-6, atol=1e-6)
assert compiled_mod.atom_state._readers == []

y_eager.square().sum().backward()
y_comp.square().sum().backward()
torch.testing.assert_close(x_comp.grad, x_eager.grad, rtol=1e-6, atol=1e-6)
torch.testing.assert_close(
    compiled_mod.atoms.p.grad, eager.atoms.p.grad, rtol=1e-6, atol=1e-6
)
"""
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join((str(root / "src"), str(root))),
    )
    subprocess.run(
        [sys.executable, "-c", source],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_atom_state_protect_tensor_is_noop_when_compiling(monkeypatch):
    owner = AtomState(Atoms(torch.randn(4, 5)))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    result = owner.protect_tensor(owner.atoms.p)
    assert result is owner.atoms.p
    assert owner._readers == []


# ---------------------------------------------------------------------------
# 3. _FusedFourierFastCache LR-scheduler hits, _groups_for_step caching, parity
# ---------------------------------------------------------------------------


def test_fused_fourier_fast_cache_hits_across_5_lr_scheduler_steps_without_rebuild():
    torch.manual_seed(5)
    model = nn.Sequential(
        _split_fourier_layer(no=16, ni=12, atoms=8),
        _split_fourier_layer(no=12, ni=16, atoms=8),
    )
    opt = CSTAdamW(
        [
            {
                "params": [model[0].atoms.p],
                "lr": 1e-2,
                "amplitude_weight_decay": 0.02,
            },
            {
                "params": [model[1].atoms.p],
                "lr": 2e-2,
                "amplitude_weight_decay": 0.04,
            },
        ],
        model=model,
        orthonormal_frame=True,
        check_finite=False,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)

    # Seed optimizer state as if step 0 just initialized tensors.
    for p in model.parameters():
        opt.state[p] = {
            "step": torch.zeros((), dtype=torch.float32),
            "exp_avg": torch.zeros_like(p),
            "exp_avg_sq": torch.zeros_like(p),
        }

    gv = _group_validation.prepare(
        opt, opt.param_groups, opt._groups_for_step(opt.param_groups)
    )
    assert gv is not None
    dv = _coordinate_step._dict_version_fn()
    assert dv is not None

    recorded_calls = []

    class _FakeExecutor:
        @staticmethod
        def fused_cst_adam_foreach_step(
            p_list,
            g_list,
            m_list,
            v_list,
            step_tensors,
            *,
            step_vals,
            lrs,
            amp_decays=None,
            amplitude_weight_decays=None,
            **kwargs,
        ):
            lrs_norm = list(lrs) if isinstance(lrs, list) else [lrs] * len(p_list)
            wds_norm = (
                list(amplitude_weight_decays)
                if isinstance(amplitude_weight_decays, list)
                else [amplitude_weight_decays] * len(p_list)
            )
            recorded_calls.append((lrs_norm, wds_norm, step_vals))

    p0, p1 = model[0].atoms.p, model[1].atoms.p
    items = tuple(
        _coordinate_step._PreparedFusedFourierStep(
            site=m,
            point=m.atoms.p,
            grad=torch.zeros_like(m.atoms.p),
            lr=opt.param_groups[idx]["lr"],
            eps=1e-8,
            widths=(m.out_features, m.in_features),
            field_ratios=_coordinate_step._UNIT_FIELD_RATIOS,
            amplitude_weight_decay=opt.param_groups[idx]["amplitude_weight_decay"],
            capturable=False,
            fused=False,
            is_rmsprop=False,
            beta1=0.9,
            beta2=0.999,
        )
        for idx, m in enumerate(model)
    )
    group_records = tuple(
        [
            group,
            dv(group),
            _coordinate_step._group_static_items(group),
            "amplitude_weight_decay" in group,
            None,
            None,
            float(group["lr"]),
            float(group.get("amplitude_weight_decay", 0.0)),
        ]
        for group in opt.param_groups
    )
    table_checks = tuple(
        (
            p,
            p.shape,
            p.dtype,
            p.device,
            opt.state[p],
            dv(opt.state[p]),
            opt.state[p]["exp_avg"],
            opt.state[p]["exp_avg_sq"],
            opt.state[p]["step"],
            opt.state[p]["step"].device,
            opt.state[p]["step"].dtype,
        )
        for p in (p0, p1)
    )
    cache = _coordinate_step._FusedFourierFastCache(
        gv=gv,
        dv=dv,
        optimizer=opt,
        param_groups=opt.param_groups,
        is_rmsprop=False,
        all_params_fused=True,
        group_records=group_records,
        item_group_indices=(0, 1),
        field_lr_checks=(),
        items=items,
        table_checks=table_checks,
        p_list=[p0, p1],
        m_list=[opt.state[p0]["exp_avg"], opt.state[p1]["exp_avg"]],
        v_list=[opt.state[p0]["exp_avg_sq"], opt.state[p1]["exp_avg_sq"]],
        step_tensors=None,
        all_cuda_steps=False,
        all_cpu_steps=True,
        cpu_steps=[opt.state[p0]["step"], opt.state[p1]["step"]],
        mixed_steps=((False, opt.state[p0]["step"]), (False, opt.state[p1]["step"])),
        lrs=[1e-2, 2e-2],
        beta1s=0.9,
        beta2s=0.999,
        alphas=0.0,
        epses=1e-8,
        amp_decays=[0.02, 0.04],
        n_outs=[16, 12],
        n_ins=[12, 16],
        field_ratios_arg=None,
        penalty=0.0,
        transport_first=True,
        transport_second=False,
        orthonormal_frame=True,
        executor_mod=_FakeExecutor,
    )
    opt.__dict__["_fused_fourier_cache"] = cache

    # Run 5 steps with scheduler mutating lr AND live amplitude_weight_decay changes:
    # the EXACT same cache object must hit on every single step with ZERO rebuilds!
    expected_lrs = []
    expected_wds = []
    for step_idx in range(5):
        for p in (p0, p1):
            p.grad = torch.randn_like(p)
        opt.param_groups[0]["amplitude_weight_decay"] = 0.01 * (step_idx + 1)
        expected_lrs.append([opt.param_groups[0]["lr"], opt.param_groups[1]["lr"]])
        expected_wds.append(
            [
                opt.param_groups[0]["amplitude_weight_decay"],
                opt.param_groups[1]["amplitude_weight_decay"],
            ]
        )
        opt.step()
        assert opt.__dict__["_fused_fourier_cache"] is cache
        scheduler.step()

    assert len(recorded_calls) == 5
    for idx, (lrs_seen, wds_seen, step_val) in enumerate(recorded_calls):
        assert lrs_seen == pytest.approx(expected_lrs[idx])
        assert wds_seen == pytest.approx(expected_wds[idx])
        assert step_val == float(idx + 1)

    # Invalid live scalar or non-LR option mutation must cleanly invalidate the cache.
    opt.param_groups[0]["lr"] = float("nan")
    assert cache.try_collect_grads(opt, opt.param_groups, is_rmsprop=False) is None

    opt.param_groups[0]["lr"] = 1e-3
    assert cache.try_collect_grads(opt, opt.param_groups, is_rmsprop=False) is not None

    opt.param_groups[0]["weight_decay"] = 0.1
    assert cache.try_collect_grads(opt, opt.param_groups, is_rmsprop=False) is None


@pytest.mark.parametrize("orthonormal_frame", [False, True])
def test_cst_adamw_groups_cache_and_parity_across_lr_scheduler_steps(orthonormal_frame):
    torch.manual_seed(31)
    model_cached = nn.Sequential(
        _split_fourier_layer(no=12, ni=8, atoms=6, dtype=torch.float64),
        nn.Linear(12, 6, dtype=torch.float64),
    )
    model_ref = copy.deepcopy(model_cached)

    opt_cached = CSTAdamW(
        [
            {"params": [model_cached[0].atoms.p], "amplitude_weight_decay": 0.05},
            {"params": list(model_cached[1].parameters()), "weight_decay": 0.02},
        ],
        model=model_cached,
        lr=0.02,
        orthonormal_frame=orthonormal_frame,
        check_finite=False,
    )
    opt_ref = CSTAdamW(
        [
            {"params": [model_ref[0].atoms.p], "amplitude_weight_decay": 0.05},
            {"params": list(model_ref[1].parameters()), "weight_decay": 0.02},
        ],
        model=model_ref,
        lr=0.02,
        orthonormal_frame=orthonormal_frame,
        check_finite=True,
    )
    sched_cached = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cached, T_max=5)
    sched_ref = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ref, T_max=5)

    initial_mapping = opt_cached._groups_for_step()
    for step_idx in range(5):
        x = torch.randn(3, 8, dtype=torch.float64)
        opt_cached.zero_grad()
        opt_ref.zero_grad()
        model_cached(x).square().mean().backward()
        model_ref(x).square().mean().backward()

        # Structural mapping is reused across LR changes.
        assert opt_cached._groups_for_step() is initial_mapping
        opt_cached.step()
        opt_ref.step()
        sched_cached.step()
        sched_ref.step()

        for p_c, p_r in zip(
            model_cached.parameters(), model_ref.parameters(), strict=True
        ):
            torch.testing.assert_close(p_c, p_r, rtol=0, atol=0)
            for key, val in opt_ref.state[p_r].items():
                torch.testing.assert_close(opt_cached.state[p_c][key], val, rtol=0, atol=0)

    # Structural mutation invalidates _groups_for_step cache cleanly.
    extra = nn.Parameter(torch.ones(2, dtype=torch.float64))
    model_cached.register_parameter("extra", extra)
    opt_cached.add_param_group({"params": [extra], "weight_decay": 0.01})
    new_mapping = opt_cached._groups_for_step()
    assert new_mapping is not initial_mapping


def test_cst_optimizer_validate_groups_reuses_guard_across_scheduler_step():
    model = _split_fourier_layer(no=12, ni=8, atoms=6, dtype=torch.float32)
    opt = CSTAdam(
        model.parameters(),
        model=model,
        lr=1e-2,
        orthonormal_frame=True,
        check_finite=False,
    )
    mapping = opt._validate_groups(opt.param_groups)
    gv0 = opt.__dict__.get("_group_validation")
    assert gv0 is not None
    guard0 = gv0.guard

    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    for _ in range(5):
        model.atoms.p.grad = torch.randn_like(model.atoms.p)
        opt.step()
        sched.step()
        assert not gv0.current(opt, opt.param_groups)
        assert gv0.structural_current(opt, opt.param_groups)
        assert opt._validate_groups(opt.param_groups) is mapping
        # Same underlying guard instance reused — zero topology rebuild!
        assert opt.__dict__["_group_validation"].guard is guard0
        assert opt.__dict__["_group_validation"].current(opt, opt.param_groups)


def test_cst_adamw_auto_fuse_helper_is_safe_on_cpu_and_explicit_flags():
    model = nn.Linear(4, 3)
    opt = CSTAdamW(model.parameters(), model=model, lr=1e-2)
    model.weight.grad = torch.randn_like(model.weight)
    model.bias.grad = torch.randn_like(model.bias)
    assert opt._should_auto_fuse_cuda_group(opt.param_groups[0]) is False

    opt_explicit = CSTAdamW(model.parameters(), model=model, lr=1e-2, fused=False)
    assert opt_explicit._should_auto_fuse_cuda_group(opt_explicit.param_groups[0]) is False


# ---------------------------------------------------------------------------
# 4. FSDP2 subclass, tensor_signature(FakeTensor/wrapper), DTensor Shard(0), sm_103a
# ---------------------------------------------------------------------------


def test_group_validation_allows_fsdp_cst_linear_subclass():
    class FSDPCSTLinear(CSTLinear):
        pass

    class CustomChartsCSTLinear(CSTLinear):
        def cst_charts(self):
            return super().cst_charts()

    layer = _split_fourier_layer(no=12, ni=8, atoms=6)
    layer.__class__ = FSDPCSTLinear
    opt = CSTAdam(layer.parameters(), model=layer, check_finite=False)
    gv = _group_validation.prepare(
        opt, opt.param_groups, {id(layer.atoms.p): opt.param_groups[0]}
    )
    assert gv is not None
    assert gv.current(opt, opt.param_groups)

    custom = _split_fourier_layer(no=12, ni=8, atoms=6)
    custom.__class__ = CustomChartsCSTLinear
    opt_custom = CSTAdam(custom.parameters(), model=custom, check_finite=False)
    assert (
        _group_validation.prepare(
            opt_custom,
            opt_custom.param_groups,
            {id(custom.atoms.p): opt_custom.param_groups[0]},
        )
        is None
    )


def test_tensor_signature_handles_fake_tensor_and_raising_wrapper_without_warnings():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with FakeTensorMode():
            fake = torch.empty(8, 5, dtype=torch.float32)
            assert tensor_signature(fake) is None
    assert not any("data pointer" in str(w.message).lower() for w in caught)

    class NoDataPtrTensor(torch.Tensor):
        def data_ptr(self):
            raise RuntimeError("wrapper subclass has no data_ptr")

    wrapped = torch.empty(4, 5).as_subclass(NoDataPtrTensor)
    assert tensor_signature(wrapped) is None


def test_shard0_dtensor_unwrapping_guards_and_parity():
    from torch.distributed.tensor import DTensor, Replicate, Shard
    from torch.testing._internal.distributed.fake_pg import FakeStore

    if torch.distributed.is_initialized():
        pytest.skip("process group already initialized")

    store = FakeStore()
    torch.distributed.init_process_group(
        backend="fake", rank=0, world_size=2, store=store
    )
    try:
        mesh = torch.distributed.device_mesh.init_device_mesh("cpu", (2,))
        local_p = torch.randn(4, 5, dtype=torch.float64)
        local_g = torch.randn(4, 5, dtype=torch.float64)
        local_m = torch.zeros_like(local_p)
        local_v = torch.zeros_like(local_p)

        dt_p = DTensor.from_local(local_p.clone(), mesh, (Shard(0),))
        dt_g = DTensor.from_local(local_g.clone(), mesh, (Shard(0),))
        dt_m = DTensor.from_local(local_m.clone(), mesh, (Shard(0),))
        dt_v = DTensor.from_local(local_v.clone(), mesh, (Shard(0),))

        assert _coordinate_step._is_row_sharded_dtensor(dt_p) is True
        assert (
            _coordinate_step._is_row_sharded_dtensor(
                DTensor.from_local(local_p.clone(), mesh, (Replicate(),))
            )
            is False
        )
        assert (
            _coordinate_step._is_row_sharded_dtensor(
                DTensor.from_local(local_p.clone(), mesh, (Shard(1),))
            )
            is False
        )

        # tensor_signature works on DTensor without crashing.
        sig = tensor_signature(dt_p)
        assert sig is not None

        # Valid matching Shard(0) unwrap returns local views sharing storage.
        p_l, g_l, m_l, v_l = _coordinate_step._unwrap_shard0_local_tensors(
            dt_p, dt_g, dt_m, dt_v, is_rmsprop=False
        )
        assert p_l.data_ptr() == dt_p.to_local().data_ptr()
        assert g_l.shape == (4, 5)
        assert m_l.shape == (4, 5)
        assert v_l.shape == (4, 5)

        # Mismatched placement is rejected cleanly.
        bad_g = DTensor.from_local(local_g.clone(), mesh, (Replicate(),))
        with pytest.raises(ValueError, match="device_mesh and placements"):
            _coordinate_step._unwrap_shard0_local_tensors(
                dt_p, bad_g, dt_m, dt_v, is_rmsprop=False
            )

        # End-to-end orthonormal_frame step on Shard(0) DTensor matches local reference!
        layer = _split_fourier_layer(no=12, ni=8, atoms=4, dtype=torch.float64)
        ref_p = local_p.clone()
        opt = CSTAdamW(
            layer.parameters(),
            model=layer,
            lr=0.01,
            amplitude_weight_decay=0.02,
            orthonormal_frame=True,
        )
        item_dt = _coordinate_step._PreparedFusedFourierStep(
            site=layer,
            point=dt_p,
            grad=dt_g,
            lr=0.01,
            eps=1e-8,
            widths=(12, 8),
            field_ratios=_coordinate_step._UNIT_FIELD_RATIOS,
            amplitude_weight_decay=0.02,
            capturable=False,
            fused=False,
            is_rmsprop=False,
            beta1=0.9,
            beta2=0.999,
            use_torch_reference=True,
        )
        _coordinate_step.run_fused_fourier_steps(opt, [item_dt], is_rmsprop=False)

        from torchcst._backends.torch.updates import fourier_moments

        ref_state = {}
        fourier_moments.step_orthonormal_frame(
            ref_p,
            local_g,
            ref_state,
            lr=0.01,
            betas=(0.9, 0.999),
            eps=1e-8,
            movement_penalty=0.0,
            amplitude_weight_decay=0.02,
            widths=(12, 8),
            transport_first=True,
        )
        torch.testing.assert_close(dt_p.to_local(), ref_p, rtol=0, atol=0)
        torch.testing.assert_close(
            opt.state[dt_p]["exp_avg"].to_local(), ref_state["exp_avg"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            opt.state[dt_p]["exp_avg_sq"].to_local(),
            ref_state["exp_avg_sq"],
            rtol=0,
            atol=0,
        )
    finally:
        torch.distributed.destroy_process_group()


def test_split_fourier_update_executor_arch_tag_selection():
    assert update_executor._select_arch_tag((10, 3), (12, 9)) == "103a"
    assert update_executor._select_arch_tag((10, 3), (13, 0)) == "103a"
    assert update_executor._select_arch_tag((10, 3), (12, 8)) == "100a"
    assert update_executor._select_arch_tag((10, 0), (12, 8)) == "100a"
    assert update_executor._select_arch_tag((9, 0), (12, 4)) == "90a"
    assert update_executor._select_arch_tag((12, 1), (12, 9)) == "121a"
    assert update_executor._select_arch_tag((8, 6), (12, 9)) == "86"
