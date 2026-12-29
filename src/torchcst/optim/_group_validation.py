"""Reuse group validation only while its complete CPU metadata contract holds.

This cache contains parameter IDs and existing group references, never tensor
values or invocation buffers. Every call checks registrations, group contents
and callback definitions. Changed or custom configurations use fresh validation.
"""

import gc
import inspect
import weakref

import torch

# Capture the standard walkers when the optimizer module is first imported.
_WALKERS = tuple(
    (fn, fn.__code__, fn.__defaults__, fn.__kwdefaults__)
    for fn in (
        torch.nn.Module.modules,
        torch.nn.Module.named_modules,
        torch.nn.Module.named_parameters,
        torch.nn.Module._named_members,
        torch.nn.Module.__getattr__,
        torch.Tensor.__hash__,
    )
)


def _dict_version_fn():
    """Return CPython dict-version reader from torch._C without loading torch._dynamo."""
    try:
        from torch._C._dynamo.guards import dict_version
    except (ImportError, AttributeError):
        return None
    return dict_version


class _DictVersionGuard:
    """Lightweight C++ dict-version guard used when torch._dynamo.guards is unloaded.

    Holds only weak references to modules and integer object IDs for the optimizer,
    param groups and parameters, so keeping the guard never retains an optimizer or model.
    """

    def __init__(
        self,
        *,
        dv,
        opt_type,
        validate_attr,
        has_allows_decay,
        allows_decay,
        model_param_ids_id,
        model_id,
        sites_id,
        groups_id,
        group_records,
        class_records,
        callback_records,
        global_records,
        m_full,
        m_mod,
        m_param,
        m_chart,
    ):
        self._dv = dv
        self._opt_type = opt_type
        self._validate_attr = validate_attr
        self._has_allows_decay = has_allows_decay
        self._allows_decay = allows_decay
        self._model_param_ids_id = model_param_ids_id
        self._model_id = model_id
        self._sites_id = sites_id
        self._groups_id = groups_id
        self._group_records = group_records
        self._class_records = class_records
        self._callback_records = callback_records
        self._global_records = global_records
        self._m_full = m_full
        self._m_mod = m_mod
        self._m_param = m_param
        self._m_chart = m_chart

    def check(self, optimizer):
        dv = self._dv
        od = optimizer.__dict__
        if (
            type(optimizer) is not self._opt_type
            or self._validate_attr in od
            or od.get("check_finite") is not False
            or id(od.get("model")) != self._model_id
            or id(od.get("_sites")) != self._sites_id
            or id(od.get("param_groups")) != self._groups_id
        ):
            return False
        if (
            self._has_allows_decay
            and od.get("_allows_amplitude_decay") is not self._allows_decay
        ):
            return False
        if (
            self._model_param_ids_id is not None
            and id(od.get("_model_parameter_ids")) != self._model_param_ids_id
        ):
            return False

        groups = od["param_groups"]
        group_records = self._group_records
        if len(groups) != len(group_records):
            return False
        for group, (gid, params_id, param_ids) in zip(groups, group_records):
            if id(group) != gid:
                return False
            params = group.get("params")
            if id(params) != params_id or tuple(map(id, params)) != param_ids:
                return False

        for r, v0, v1, v2 in self._m_full:
            x = r()
            if (
                x is None
                or dv(x.__dict__) != v0
                or dv(x._modules) != v1
                or dv(x._parameters) != v2
            ):
                return False
        for r, v0, v1 in self._m_mod:
            x = r()
            if x is None or dv(x.__dict__) != v0 or dv(x._modules) != v1:
                return False
        for r, v0, v1 in self._m_param:
            x = r()
            if x is None or dv(x.__dict__) != v0 or dv(x._parameters) != v1:
                return False
        for r, v0, spec_type, spec_ver in self._m_chart:
            x = r()
            if x is None or dv(x.__dict__) != v0:
                return False
            spec = x.spec
            if type(spec) is not spec_type or (
                spec_ver is not None and dv(spec.__dict__) != spec_ver
            ):
                return False

        for cls, mro, ns_checks in self._class_records:
            if cls.__mro__ != mro:
                return False
            for raw, ver in ns_checks:
                if dv(raw) != ver:
                    return False

        for fn, code, defaults, keywords in self._callback_records:
            if (
                fn.__code__ is not code
                or fn.__defaults__ is not defaults
                or fn.__kwdefaults__ is not keywords
            ):
                return False

        for ns, ver in self._global_records:
            if dv(ns) != ver:
                return False

        return True


class GroupValidation:
    def __init__(
        self,
        guard,
        optimizer,
        groups,
        mapping,
        *,
        dv=None,
        group_dict_versions=(),
    ):
        self.guard = guard
        self.optimizer = optimizer
        self.groups = groups
        self.mapping = mapping
        self._dv = dv
        self._group_dict_versions = group_dict_versions

    def structural_current(self, optimizer, groups):
        """Check topology, ownership, callbacks, and param-list identity.

        Invariant across live scalar updates (e.g. ``scheduler.step()`` mutating
        ``group["lr"]`` or ``group["amplitude_weight_decay"]``).
        """
        return (
            self.guard is not None
            and optimizer is self.optimizer
            and groups is self.groups
            and not torch._C._is_torch_function_mode_enabled()
            and not torch._C._len_torch_dispatch_stack()
            and self.guard.check(optimizer)
        )

    def current(self, optimizer, groups):
        if not self.structural_current(optimizer, groups):
            return False
        dv = self._dv
        versions = self._group_dict_versions
        if dv is None or len(groups) != len(versions):
            return False
        for group, (gid, ver) in zip(groups, versions):
            if id(group) != gid or dv(group) != ver:
                return False
        return True

    def with_updated_group_versions(self, groups):
        """Return a shallow clone sharing the structural guard with fresh group versions."""
        dv = self._dv
        if dv is None or self.guard is None:
            return None
        return GroupValidation(
            self.guard,
            self.optimizer,
            self.groups,
            self.mapping,
            dv=dv,
            group_dict_versions=tuple((id(g), dv(g)) for g in groups),
        )

    def __getstate__(self):
        # Optional metadata is reconstructed after serialization/deepcopy.
        return {}

    def __setstate__(self, state):
        self.guard = self.optimizer = self.groups = self.mapping = None
        self._dv = None
        self._group_dict_versions = ()


def _is_standard_cst_linear(site, cst_linear_cls, cst_module_cls) -> bool:
    cls = type(site)
    if cls is cst_linear_cls:
        return True
    return (
        isinstance(site, cst_linear_cls)
        and cls.cst_charts is cst_linear_cls.cst_charts
        and cls.atoms is cst_module_cls.atoms
    )


def _prepare(optimizer, groups, mapping):
    """Build after successful fresh validation; unsupported APIs return None."""
    from torchcst._builtin_callbacks import original_functions
    from torchcst.charts.base import ChartSpec, ChartState
    from torchcst.charts.regular_grid import RegularGridChartSpec, RegularGridChartState
    from torchcst.nn.linear import CSTLinear
    from torchcst.nn.module import CSTModule
    from torchcst.operators._native_metadata_guard import (
        _plain_owner,
        guard_api,
        guard_callable_metadata,
    )
    from torchcst.operators.metadata import _standard_walk

    from .adamw import CSTAdamW
    from .moments import CSTAdam, CSTRMSprop
    from .optimizer import CSTOptimizer

    opt_type = type(optimizer)
    is_adamw = opt_type is CSTAdamW
    if opt_type not in (CSTOptimizer, CSTAdam, CSTRMSprop) and not is_adamw:
        return None

    api = guard_api()
    dv = _dict_version_fn()
    if dv is None:
        return None

    validate_attr = "_groups_for_step" if is_adamw else "_validate_groups"
    if (
        optimizer.check_finite is not False
        or groups is not optimizer.param_groups
        or type(groups) is not list
        or validate_attr in optimizer.__dict__
        or type(optimizer._sites) is not tuple
        or not all(
            _is_standard_cst_linear(site, CSTLinear, CSTModule)
            for site in optimizer._sites
        )
        or any(
            not hasattr(torch._C, name)
            for name in ("_is_torch_function_mode_enabled", "_len_torch_dispatch_stack")
        )
        or torch._C._is_torch_function_mode_enabled()
        or torch._C._len_torch_dispatch_stack()
    ):
        return None

    if is_adamw:
        if (
            opt_type._groups_for_step is not CSTAdamW._groups_for_step
            or type(optimizer.__dict__.get("_model_parameter_ids")) is not set
        ):
            return None
        callbacks = (
            CSTLinear.cst_charts,
            CSTModule.atoms.fget,
            ChartState.trainable.fget,
            ChartSpec.trainable.fget,
        )
    else:
        if (
            type(optimizer._allows_amplitude_decay) is not bool
            or opt_type._validate_groups is not CSTOptimizer._validate_groups
        ):
            return None
        callbacks = (
            CSTOptimizer._validate_groups,
            CSTLinear.cst_charts,
            CSTModule.atoms.fget,
            ChartState.trainable.fget,
            ChartSpec.trainable.fget,
        )

    if any(original_functions(fn) is None for fn in callbacks):
        return None
    if any(
        fn.__code__ is not code
        or fn.__defaults__ is not defaults
        or fn.__kwdefaults__ is not keywords
        for fn, code, defaults, keywords in _WALKERS
    ):
        return None
    for group in groups:
        if (
            type(group) is not dict
            or any(type(key) is not str for key in group)
            or type(group.get("params")) is not list
            or type(group.get("differentiable", False)) is not bool
        ):
            return None
    model = optimizer.model
    if (
        type(model).named_parameters is not _WALKERS[2][0]
        or type(model)._named_members is not _WALKERS[3][0]
        or "named_parameters" in model.__dict__
        or "_named_members" in model.__dict__
    ):
        return None
    # Inspect registrations without calling an unknown root/child walker a
    # second time merely to decide whether caching is supported.
    modules, visited = [], set()

    def collect(module):
        if id(module) in visited:
            return True
        if not _plain_owner(module, _standard_walk):
            return False
        visited.add(id(module))
        modules.append(module)
        return all(
            child is None or collect(child) for child in module._modules.values()
        )

    if not collect(model):
        return None
    module_ids = {id(module) for module in modules}
    if any(id(site) not in module_ids for site in optimizer._sites):
        return None
    if any(
        "chart" in site.__dict__ or "chart" in site._modules
        for site in optimizer._sites
    ):
        return None
    if any(
        key in module.__dict__
        for module in modules
        for table in ("_parameters", "_modules")
        for key in module.__dict__[table]
    ):
        return None
    if any(
        name in site.__dict__
        for site in optimizer._sites
        for name in ("cst_charts", "atoms")
    ):
        return None
    if any(
        p is not None and type(p) is not torch.nn.Parameter
        for module in modules
        for p in module._parameters.values()
    ):
        return None
    charts = tuple(chart for site in optimizer._sites for chart in site.cst_charts())
    if any(
        type(chart) is not RegularGridChartState
        or type(chart.spec) is not RegularGridChartSpec
        or inspect.getattr_static(type(chart), "trainable") is not ChartState.trainable
        for chart in charts
    ):
        return None
    chart_ids = {id(chart) for chart in charts}
    if any(id(chart) not in module_ids for chart in charts):
        return None
    for chart in charts:
        if chart.trainable is not False:
            return None

    behavior = (
        *_WALKERS,
        *((fn, fn.__code__, fn.__defaults__, fn.__kwdefaults__) for fn in callbacks),
    )

    if api is None:
        return _prepare_dict_version_guard(
            dv=dv,
            optimizer=optimizer,
            opt_type=opt_type,
            is_adamw=is_adamw,
            validate_attr=validate_attr,
            model=model,
            groups=groups,
            mapping=mapping,
            modules=modules,
            charts=charts,
            chart_ids=chart_ids,
            callbacks=callbacks,
            behavior=behavior,
        )

    root_type, kind = api
    guard = root_type()
    verbose = ["optimizer groups and parameter ownership"]

    def attr(node, name, value):
        return node.getattr_manager(name, name, value, kind)

    def item(node, name, value):
        return node.dict_getitem_manager(name, str(name), value, kind)

    def same(node, value):
        node.add_id_match_guard(id(value), verbose, None)

    seen_classes, seen_bases = set(), set()

    def class_guard(node, value):
        cls = type(value)
        node.add_type_match_guard(id(cls), verbose, None)
        cm = node.type_manager("type", cls, kind)
        if cls in seen_classes:
            return
        seen_classes.add(cls)
        mro = cm.type_mro_manager("bases", cls.__mro__, kind)
        mro.add_length_check_guard(len(cls.__mro__), verbose, None)
        for index, base in enumerate(cls.__mro__):
            bn = mro.tuple_getitem_manager(index, "base", base, kind)
            same(bn, base)
            if base in seen_bases:
                continue
            seen_bases.add(base)
            if base.__flags__ & (1 << 8):
                continue
            raw = next(v for v in gc.get_referents(base.__dict__) if type(v) is dict)
            bn.type_dict_manager("namespace", raw, kind).add_dict_version_guard(
                raw, verbose, None
            )

    seen_modules = set()
    site_ids = {id(site) for site in optimizer._sites}
    has_owned_subtree = {}

    def mark_owned(mod):
        mid = id(mod)
        if mid in has_owned_subtree:
            return has_owned_subtree[mid]
        owned = (
            mid in site_ids
            or any(p is not None for p in mod._parameters.values())
        )
        for child in mod._modules.values():
            if child is not None and mark_owned(child):
                owned = True
        has_owned_subtree[mid] = owned
        return owned

    mark_owned(model)

    def walk(node, module):
        same(node, module)
        class_guard(node, module)
        mid = id(module)
        if mid in seen_modules:
            return
        seen_modules.add(mid)
        is_chart = mid in chart_ids
        if is_chart:
            spec = module.spec
            spec_node = attr(node, "spec", spec)
            same(spec_node, spec)
            class_guard(spec_node, spec)
            # Exact, certified ChartSpec.trainable is the constant False. No
            # Python property call or tensor-buffer checks are needed here.
        ns = attr(node, "__dict__", module.__dict__)
        for name in ("modules", "named_modules", "named_parameters", "_named_members"):
            ns.add_dict_contains_guard(False, name, verbose, None)
        if is_chart and not has_owned_subtree.get(mid, False):
            # Certified non-trainable charts own no parameters and their
            # geometry submodule is unused by group validation.
            return
        for name in ("_parameters", "_modules"):
            values = module.__dict__[name]
            dn = item(ns, name, values)
            same(dn, values)
            dn.add_dict_version_guard(values, verbose, None)
            for key in values:
                ns.add_dict_contains_guard(False, key, verbose, None)
            if name == "_parameters":
                for key, parameter in values.items():
                    if parameter is not None:
                        pn = item(dn, key, parameter)
                        same(pn, parameter)
                        class_guard(pn, parameter)
            if name == "_modules":
                for key, child in values.items():
                    if child is not None and (
                        id(child) in chart_ids
                        or has_owned_subtree.get(id(child), False)
                    ):
                        walk(item(dn, key, child), child)

    try:
        class_guard(guard, optimizer)
        ns = attr(guard, "__dict__", optimizer.__dict__)
        ns.add_dict_contains_guard(False, validate_attr, verbose, None)
        same(attr(guard, "check_finite", False), False)
        if is_adamw:
            same(
                attr(
                    guard,
                    "_model_parameter_ids",
                    optimizer._model_parameter_ids,
                ),
                optimizer._model_parameter_ids,
            )
        else:
            same(
                attr(
                    guard,
                    "_allows_amplitude_decay",
                    optimizer._allows_amplitude_decay,
                ),
                optimizer._allows_amplitude_decay,
            )
        sites = attr(guard, "_sites", optimizer._sites)
        same(sites, optimizer._sites)
        if is_adamw:
            # CSTAdamW validates ownership via _model_parameter_ids rather than
            # walking model.named_parameters(); guard only sites and their atom
            # tables plus param_groups.
            same(attr(guard, "model", model), model)
        else:
            walk(attr(guard, "model", model), model)
        gn = attr(guard, "param_groups", groups)
        same(gn, groups)
        gn.add_length_check_guard(len(groups), verbose, None)
        for index, group in enumerate(groups):
            node = gn.list_getitem_manager(index, "group", group, kind)
            same(node, group)
            params = group["params"]
            pn = item(node, "params", params)
            same(pn, params)
            pn.add_length_check_guard(len(params), verbose, None)
            for j, p in enumerate(params):
                same(pn.list_getitem_manager(j, "parameter", p, kind), p)
        for index, site in enumerate(optimizer._sites):
            sn = sites.tuple_getitem_manager(index, "site", site, kind)
            same(sn, site)
            if is_adamw:
                walk(sn, site)
            for name in ("cst_charts", "atoms", "chart"):
                attr(sn, "__dict__", site.__dict__).add_dict_contains_guard(
                    False, name, verbose, None
                )
        # The function tuple is constant, outside dictionary-version shortcuts.
        guard_callable_metadata(guard, behavior, kind, verbose)
        globals_seen = set()
        for fn in (*[row[0] for row in _WALKERS], *callbacks):
            namespace = fn.__globals__
            if id(namespace) in globals_seen:
                continue
            globals_seen.add(id(namespace))
            node = guard.lambda_manager(
                lambda _, ns=namespace: ns, "callback globals", namespace, kind
            )
            node.add_dict_version_guard(namespace, verbose, None)
        # Validation calls math.isfinite through this module. Its binding can
        # change without replacing the wrapper's global `math` module itself.
        math_globals = callbacks[0].__globals__.get("math")
        if math_globals is not None:
            namespace = math_globals.__dict__
            guard.lambda_manager(
                lambda _: namespace, "math callbacks", namespace, kind
            ).add_dict_version_guard(namespace, verbose, None)
        group_versions = tuple((id(group), dv(group)) for group in groups)
        return (
            GroupValidation(
                guard,
                optimizer,
                groups,
                mapping,
                dv=dv,
                group_dict_versions=group_versions,
            )
            if guard.check(optimizer)
            else None
        )
    except (AttributeError, RuntimeError, TypeError, StopIteration, ValueError):
        fallback_dv = dv if dv is not None else _dict_version_fn()
        if fallback_dv is None:
            return None
        try:
            return _prepare_dict_version_guard(
                dv=fallback_dv,
                optimizer=optimizer,
                opt_type=opt_type,
                is_adamw=is_adamw,
                validate_attr=validate_attr,
                model=model,
                groups=groups,
                mapping=mapping,
                modules=modules,
                charts=charts,
                chart_ids=chart_ids,
                callbacks=callbacks,
                behavior=behavior,
            )
        except (AttributeError, RuntimeError, TypeError, StopIteration, ValueError):
            return None


def _prepare_dict_version_guard(
    *,
    dv,
    optimizer,
    opt_type,
    is_adamw,
    validate_attr,
    model,
    groups,
    mapping,
    modules,
    charts,
    chart_ids,
    callbacks,
    behavior,
):
    """Build a weakref + C++ dict_version guard without importing torch._dynamo."""
    site_ids = {id(site) for site in optimizer._sites}

    # Determine which modules lie on the ownership path to any parameter or site.
    has_owned_subtree = {}

    def mark_owned(mod):
        mid = id(mod)
        if mid in has_owned_subtree:
            return has_owned_subtree[mid]
        owned = (
            mid in site_ids
            or any(p is not None for p in mod._parameters.values())
        )
        for child in mod._modules.values():
            if child is not None and mark_owned(child):
                owned = True
        has_owned_subtree[mid] = owned
        return owned

    mark_owned(model)

    m_full, m_mod, m_param, m_chart = [], [], [], []
    for mod in modules:
        mid = id(mod)
        if mid in chart_ids:
            spec = mod.spec
            spec_ver = dv(spec.__dict__) if hasattr(spec, "__dict__") else None
            m_chart.append((weakref.ref(mod), dv(mod.__dict__), type(spec), spec_ver))
            continue
        if not has_owned_subtree.get(mid, False):
            continue
        has_params = any(p is not None for p in mod._parameters.values())
        has_child_owned = any(
            child is not None
            and (id(child) in chart_ids or has_owned_subtree.get(id(child), False))
            for child in mod._modules.values()
        )
        if mid == id(model) or (has_params and has_child_owned):
            m_full.append(
                (
                    weakref.ref(mod),
                    dv(mod.__dict__),
                    dv(mod._modules),
                    dv(mod._parameters),
                )
            )
        elif has_child_owned:
            m_mod.append((weakref.ref(mod), dv(mod.__dict__), dv(mod._modules)))
        else:
            m_param.append((weakref.ref(mod), dv(mod.__dict__), dv(mod._parameters)))

    group_records = tuple(
        (
            id(group),
            id(group["params"]),
            tuple(map(id, group["params"])),
        )
        for group in groups
    )

    seen_classes, seen_bases = set(), set()
    class_records = []

    def record_class(cls):
        if cls in seen_classes:
            return
        seen_classes.add(cls)
        ns_checks = []
        for base in cls.__mro__:
            if base in seen_bases or (base.__flags__ & (1 << 8)):
                continue
            seen_bases.add(base)
            raw = next(v for v in gc.get_referents(base.__dict__) if type(v) is dict)
            ns_checks.append((raw, dv(raw)))
        class_records.append((cls, cls.__mro__, tuple(ns_checks)))

    record_class(opt_type)
    for mod in modules:
        record_class(type(mod))
        for p in mod._parameters.values():
            if p is not None:
                record_class(type(p))
    for chart in charts:
        record_class(type(chart.spec))

    globals_seen = set()
    global_records = []
    for fn in (*[row[0] for row in _WALKERS], *callbacks):
        namespace = fn.__globals__
        if id(namespace) not in globals_seen:
            globals_seen.add(id(namespace))
            global_records.append((namespace, dv(namespace)))
    import math as _math

    if id(_math.__dict__) not in globals_seen:
        globals_seen.add(id(_math.__dict__))
        global_records.append((_math.__dict__, dv(_math.__dict__)))

    guard = _DictVersionGuard(
        dv=dv,
        opt_type=opt_type,
        validate_attr=validate_attr,
        has_allows_decay=not is_adamw,
        allows_decay=False if is_adamw else optimizer._allows_amplitude_decay,
        model_param_ids_id=(
            id(optimizer._model_parameter_ids) if is_adamw else None
        ),
        model_id=id(model),
        sites_id=id(optimizer._sites),
        groups_id=id(groups),
        group_records=group_records,
        class_records=tuple(class_records),
        callback_records=behavior,
        global_records=tuple(global_records),
        m_full=tuple(m_full),
        m_mod=tuple(m_mod),
        m_param=tuple(m_param),
        m_chart=tuple(m_chart),
    )
    group_versions = tuple((id(group), dv(group)) for group in groups)
    return (
        GroupValidation(
            guard,
            optimizer,
            groups,
            mapping,
            dv=dv,
            group_dict_versions=group_versions,
        )
        if guard.check(optimizer)
        else None
    )


def prepare(optimizer, groups, mapping):
    """Unsupported metadata/private APIs keep the fresh Python validator."""
    try:
        return _prepare(optimizer, groups, mapping)
    except (AttributeError, RuntimeError, TypeError, StopIteration, ValueError):
        return None
