"""Task26-R4.5 bounded GPU projection from the five frozen base vectors.

This is an alternative implementation of the frozen Task26 projections. It
streams g0, m0, v0, Dg_positive and Dg_negative in parameter blocks and
constructs the AdamW maps in FP64 on the GPU. The saved actual baseline update
is streamed as a sixth vector only for the frozen oracle/curvature fields.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np


def _process_io():
    result = {}
    try:
        for line in Path('/proc/self/io').read_text().splitlines():
            key, value = line.split(':', 1)
            if key.strip() in {'rchar', 'read_bytes', 'wchar', 'write_bytes'}:
                result[key.strip()] = int(value.strip())
    except OSError:
        pass
    return result


def _value(value):
    if isinstance(value, tuple):
        value = value[-1]
    return value


def _projection_result(sums, baseline_delta_nll, euc_raw_scale, euc_norm_scale):
    result = {
        'a_pred_u0': float(sums['a_pred_u0']),
        'a_actual_u0_oracle': float(sums['a_actual_u0']),
        'gradient_norm': math.sqrt(max(float(sums['gradient_norm_sq']), 0.0)),
        'none_grad_parameter_count': int(sums['none_grad_parameter_count']),
    }
    for direction in ('positive', 'negative'):
        dd = float(sums[f'{direction}_Dg'])
        full = float(sums[f'{direction}_du_full_J'])
        ua = float(sums[f'{direction}_uA_finite'])
        ub = float(sums[f'{direction}_uB_finite'])
        pred_center = float(sums['a_pred_u0'])
        bq = float(baseline_delta_nll)
        result[f'{direction}_signed_euclidean_raw'] = float(euc_raw_scale) * dd
        result[f'{direction}_signed_euclidean_norm_matched'] = float(euc_norm_scale) * dd
        result[f'{direction}_signed_adamw_preconditioner'] = float(sums[f'{direction}_du_precond_only'])
        result[f'{direction}_signed_adamw_full_jacobian'] = full
        result[f'{direction}_finite_adamw'] = ua - ub
        result[f'{direction}_finite_A_projection'] = ua
        result[f'{direction}_finite_B_projection'] = ub
        result[f'{direction}_active_set_predcenter_fullJ'] = float(pred_center > 0.0) * full
        result[f'{direction}_active_set_actualcenter_fullJ'] = float(bq > 0.0) * full
        result[f'{direction}_finite_hinge_m3_predcenter'] = max(pred_center + 0.5 * full, 0.0) - max(pred_center - 0.5 * full, 0.0)
        result[f'{direction}_finite_hinge_m4_predcenter'] = max(pred_center + ua - pred_center, 0.0) - max(pred_center + ub - pred_center, 0.0)
        result[f'{direction}_finite_hinge_m3_actual_baseline_center'] = max(bq + 0.5 * full, 0.0) - max(bq - 0.5 * full, 0.0)
        result[f'{direction}_finite_hinge_m4_actual_baseline_center'] = max(bq + ua - pred_center, 0.0) - max(bq + ub - pred_center, 0.0)
        result[f'{direction}_finite_hinge_m3_actual_update_projection_center_DIAGNOSTIC'] = max(float(sums['a_actual_u0']) + 0.5 * full, 0.0) - max(float(sums['a_actual_u0']) - 0.5 * full, 0.0)
        result[f'{direction}_finite_hinge_m4_actual_update_projection_center_DIAGNOSTIC'] = max(float(sums['a_actual_u0']) + ua - pred_center, 0.0) - max(float(sums['a_actual_u0']) + ub - pred_center, 0.0)
        result[f'{direction}_empirical_diag_fullJ_actualU0_proxy'] = float(sums[f'{direction}_diag_fullJ_actualU0'])
        result[f'{direction}_empirical_diag_fullJ_predU0_proxy'] = float(sums[f'{direction}_diag_fullJ_predU0'])
        result[f'{direction}_empirical_diag_finite_proxy'] = float(sums[f'{direction}_diag_finite'])
        result[f'{direction}_projected_full_second_moment_predU0'] = pred_center * full
        result[f'{direction}_projected_full_second_moment_actualU0'] = float(sums['a_actual_u0']) * full
        result[f'{direction}_curvature_interpretation'] = 'empirical gradient second-moment proxy; not a Hessian or Fisher'
    return result


def project_gradient_online_cuda(
    params,
    layout,
    baseline_gradient_path,
    dg_positive_path,
    dg_negative_path,
    actual_update_path,
    optimizer_state,
    optimizer_param_groups,
    clip_scales,
    euc_scales,
    torch,
    chunk_elements=1_000_000,
):
    """Compute the frozen predictor fields from bounded blocks on CUDA.

    The loss gradient is the already-computed per-question FP32 model gradient.
    No model update is performed. All scalar reductions and AdamW map formulas
    use FP64; source vectors and saved maps follow the frozen FP32 storage.
    """
    if chunk_elements <= 0:
        raise ValueError('chunk_elements must be positive')
    from task25_batch_sensitivity_v1 import canonical_name

    canonical_params = {canonical_name(k): _value(v) for k, v in params.items()}
    canonical_layout = [dict(item, name=canonical_name(item['name'])) for item in layout]
    expected = {str(item['name']) for item in canonical_layout}
    if set(canonical_params) != expected:
        raise RuntimeError('online projector model parameters differ from frozen canonical layout')
    if not canonical_params:
        raise RuntimeError('online projector received no trainable parameters')
    first = next(iter(canonical_params.values()))
    device = first.device
    n_total = sum(int(item['numel']) for item in canonical_layout)

    state = optimizer_state['state']
    groups = optimizer_param_groups
    if len(groups) != 2:
        raise RuntimeError(f'expected two frozen Step20 AdamW groups, got {len(groups)}')
    if any(not isinstance(name, str) for group in groups for name in group['params']):
        raise RuntimeError('optimizer groups do not contain the frozen named parameters')
    group_sets = [{canonical_name(name) for name in group['params']} for group in groups]
    if group_sets[0] & group_sets[1]:
        raise RuntimeError('canonical parameter occurs in both AdamW groups')
    if group_sets[0] | group_sets[1] != expected:
        raise RuntimeError('AdamW group membership differs from canonical parameter layout')

    # Current frozen Task26 mapping code supports zero decoupled weight decay;
    # assert that unchanged contract rather than silently omit a term.
    group_hparams = []
    for group in groups:
        if group.get('foreach') is not False or group.get('fused') is not False:
            raise RuntimeError('online projector requires the frozen foreach=False, fused=False AdamW')
        wd = float(group['weight_decay'])
        if wd != 0.0:
            raise RuntimeError('online projector mapping currently requires frozen weight_decay=0')
        group_hparams.append((float(group['lr']), float(group['betas'][0]), float(group['betas'][1]), float(group['eps'])))
    if group_hparams[0] != group_hparams[1]:
        raise RuntimeError('frozen Task26 AdamW groups use non-identical hyperparameters')

    n = n_total
    g0 = np.memmap(baseline_gradient_path, dtype=np.float32, mode='r', shape=(n,))
    dpos = np.memmap(dg_positive_path, dtype=np.float32, mode='r', shape=(n,))
    dneg = np.memmap(dg_negative_path, dtype=np.float32, mode='r', shape=(n,))
    uactual = np.memmap(actual_update_path, dtype=np.float32, mode='r', shape=(n,))
    vector_paths = [Path(baseline_gradient_path), Path(dg_positive_path), Path(dg_negative_path), Path(actual_update_path)]
    for path in vector_paths:
        if path.stat().st_size != 4 * n_total:
            raise RuntimeError(f'wrong FP32 vector size: {path}')

    # Six rows: the five frozen mapping inputs (g0, m0, v0, Dg+, Dg-) plus
    # actual U0 for the explicitly labelled post-update oracle fields.
    host = np.empty((6, chunk_elements), dtype=np.float32)
    acc = {
        'dots': torch.zeros(12, dtype=torch.float64, device=device),
        'diag': torch.zeros(6, dtype=torch.float64, device=device),
        'grad_norm_sq': torch.zeros((), dtype=torch.float64, device=device),
    }
    vector_seconds = gpu_loop_seconds = 0.0
    none_grad_parameters = 0
    offset = 0
    lr, beta1, beta2, eps = group_hparams[0]
    step = 21.0
    bc1, bc2 = 1.0 - beta1 ** step, 1.0 - beta2 ** step
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    io_before = _process_io()
    gpu_start = torch.cuda.Event(enable_timing=True)
    gpu_end = torch.cuda.Event(enable_timing=True)
    gpu_start.record()

    for item in canonical_layout:
        name = str(item['name'])
        param = canonical_params[name]
        width_param = int(item['numel'])
        if math.prod(param.shape) != width_param:
            raise RuntimeError(f'{name}: frozen layout numel differs from model parameter')
        grad = param.grad
        if grad is None:
            none_grad_parameters += 1
        else:
            grad = grad.detach().reshape(-1)
            if grad.device != device or grad.numel() != width_param:
                raise RuntimeError(f'{name}: per-question gradient device/shape mismatch')
        st = state.get(name)
        if st is None:
            raise RuntimeError(f'{name}: Step20 AdamW state missing')
        if float(st['step'].item()) != 20.0:
            raise RuntimeError(f'{name}: optimizer step is not 20')
        m_cpu = st['exp_avg'].detach().cpu().numpy().reshape(-1)
        v_cpu = st['exp_avg_sq'].detach().cpu().numpy().reshape(-1)
        if len(m_cpu) != width_param or len(v_cpu) != width_param:
            raise RuntimeError(f'{name}: optimizer moment shape mismatch')
        group_index = 0 if name in group_sets[0] else 1
        lr_i, b1_i, b2_i, eps_i = group_hparams[group_index]
        if (lr_i, b1_i, b2_i, eps_i) != (lr, beta1, beta2, eps):
            raise RuntimeError('parameter-group hyperparameter lookup changed during projection')

        for start in range(0, width_param, chunk_elements):
            end = min(width_param, start + chunk_elements)
            width = end - start
            global_slice = slice(offset + start, offset + end)
            t_read = time.perf_counter()
            np.copyto(host[0, :width], g0[global_slice])
            np.copyto(host[1, :width], m_cpu[start:end])
            np.copyto(host[2, :width], v_cpu[start:end])
            np.copyto(host[3, :width], dpos[global_slice])
            np.copyto(host[4, :width], dneg[global_slice])
            np.copyto(host[5, :width], uactual[global_slice])
            vector_seconds += time.perf_counter() - t_read

            t_gpu = time.perf_counter()
            x = torch.from_numpy(host[:, :width]).to(device=device, non_blocking=False).to(torch.float64)
            g, m, v, dp, dn, ua_actual = x.unbind(0)
            h = (torch.zeros(width, dtype=torch.float64, device=device) if grad is None
                 else grad[start:end].to(dtype=torch.float64))
            h2 = h * h
            mh = (beta1 * m + (1.0 - beta1) * g) / bc1
            vh = (beta2 * v + (1.0 - beta2) * g * g) / bc2
            root = torch.sqrt(torch.clamp_min(vh, 0.0))
            den = root + eps
            u0 = (-lr * mh / den).to(torch.float32).to(torch.float64)
            jpre = -lr * ((1.0 - beta1) / bc1) / den
            jfull = jpre.clone()
            nz = root > 0
            jfull[nz] += lr * ((1.0 - beta2) / bc2) * mh[nz] * g[nz] / (root[nz] * den[nz] * den[nz])

            dp_pre = (jpre * dp).to(torch.float32).to(torch.float64)
            dp_full = (jfull * dp).to(torch.float32).to(torch.float64)
            dn_pre = (jpre * dn).to(torch.float32).to(torch.float64)
            dn_full = (jfull * dn).to(torch.float32).to(torch.float64)
            scale_pa, scale_pb = map(float, clip_scales['positive'])
            scale_na, scale_nb = map(float, clip_scales['negative'])
            gpa, gpb = (g + 0.5 * dp) * scale_pa, (g - 0.5 * dp) * scale_pb
            gna, gnb = (g + 0.5 * dn) * scale_na, (g - 0.5 * dn) * scale_nb

            def adamw_finite(gx):
                mhx = (beta1 * m + (1.0 - beta1) * gx) / bc1
                vhx = (beta2 * v + (1.0 - beta2) * gx * gx) / bc2
                return (-lr * mhx / (torch.sqrt(torch.clamp_min(vhx, 0.0)) + eps)).to(torch.float32).to(torch.float64)

            upa, upb = adamw_finite(gpa), adamw_finite(gpb)
            una, unb = adamw_finite(gna), adamw_finite(gnb)
            dots = torch.stack((u0, ua_actual, dp, dp_pre, dp_full, upa, upb,
                                dn, dn_pre, dn_full, una, unb))
            acc['dots'].add_(dots @ h)
            diag = torch.stack((ua_actual * dp_full, u0 * dp_full,
                                0.5 * (upa * upa - upb * upb),
                                ua_actual * dn_full, u0 * dn_full,
                                0.5 * (una * una - unb * unb)))
            acc['diag'].add_(diag @ h2)
            acc['grad_norm_sq'].add_(torch.dot(h, h))
            gpu_loop_seconds += time.perf_counter() - t_gpu
            del x, g, m, v, dp, dn, ua_actual, h, h2, mh, vh, root, den, u0, jpre, jfull
            del dp_pre, dp_full, dn_pre, dn_full, gpa, gpb, gna, gnb, upa, upb, una, unb, dots, diag
        offset += width_param
    if offset != n_total:
        raise RuntimeError(f'online projection consumed {offset}, expected {n_total}')
    gpu_end.record()
    gpu_end.synchronize()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    io_after = _process_io()
    dv = acc['dots'].detach().cpu().numpy().astype(np.float64, copy=False)
    cv = acc['diag'].detach().cpu().numpy().astype(np.float64, copy=False)
    norm_sq = float(acc['grad_norm_sq'].detach().cpu().item())
    sums = {'a_pred_u0': float(dv[0]), 'a_actual_u0': float(dv[1]),
            'gradient_norm_sq': norm_sq, 'none_grad_parameter_count': none_grad_parameters}
    index = 2
    for direction in ('positive', 'negative'):
        for metric in ('Dg', 'du_precond_only', 'du_full_J', 'uA_finite', 'uB_finite'):
            sums[f'{direction}_{metric}'] = float(dv[index])
            index += 1
    for direction, base in (('positive', 0), ('negative', 3)):
        sums[f'{direction}_diag_fullJ_actualU0'] = float(cv[base])
        sums[f'{direction}_diag_fullJ_predU0'] = float(cv[base + 1])
        sums[f'{direction}_diag_finite'] = float(cv[base + 2])
    result = _projection_result(sums, euc_scales.get('baseline_delta_nll', 0.0),
                                euc_scales['euc_raw_scale'], euc_scales['euc_norm_scale'])
    timings = {
        'projection_backend': 'gpu_online_five_base_vectors_fp64',
        'elapsed_seconds': elapsed,
        'vector_read_seconds': vector_seconds,
        'host_loop_seconds_including_h2d_enqueue': gpu_loop_seconds,
        'gpu_event_seconds_including_h2d': float(gpu_start.elapsed_time(gpu_end)) / 1000.0,
        'process_read_bytes_delta': max(0, io_after.get('read_bytes', 0) - io_before.get('read_bytes', 0)),
        'process_rchar_delta': max(0, io_after.get('rchar', 0) - io_before.get('rchar', 0)),
        'peak_gpu_allocated_bytes': int(torch.cuda.max_memory_allocated(device)),
        'peak_gpu_reserved_bytes': int(torch.cuda.max_memory_reserved(device)),
        'chunk_elements': int(chunk_elements),
        'base_vectors': ['g0', 'm0', 'v0', 'Dg_positive', 'Dg_negative'],
        'additional_oracle_vector': 'actual baseline01 update',
    }
    return result, timings


def project_gradient_tile_online_cuda(
    gradient_vectors,
    layout,
    baseline_gradient_path,
    dg_positive_path,
    dg_negative_path,
    actual_update_path,
    optimizer_state,
    optimizer_param_groups,
    clip_scales,
    euc_scales,
    torch,
    chunk_elements=500_000,
    none_grad_parameter_counts=None,
    oracle_update_paths=None,
):
    """Project a bounded tile of independent CPU gradient buffers together.

    Each input is a separate full-length FP32 gradient vector captured from a
    distinct frozen question loss. The vectors are never summed. For every
    parameter block, the five Step20 basis vectors (plus the actual baseline
    update oracle) are loaded once and projected against every question in the
    tile. This allows measuring read reuse at tile sizes 1, 2, and 4.
    """
    if not gradient_vectors or chunk_elements <= 0:
        raise ValueError('gradient tile and chunk size must be nonempty/positive')
    from task25_batch_sensitivity_v1 import canonical_name

    k = len(gradient_vectors)
    if none_grad_parameter_counts is None:
        none_grad_parameter_counts = [0] * k
    if len(none_grad_parameter_counts) != k:
        raise ValueError('none-grad counts do not match gradient tile')
    canonical_layout = [dict(item, name=canonical_name(item['name'])) for item in layout]
    n_total = sum(int(item['numel']) for item in canonical_layout)
    for i, gradient in enumerate(gradient_vectors):
        if len(gradient) != n_total:
            raise RuntimeError(f'gradient {i} has {len(gradient)} entries, expected {n_total}')

    state = optimizer_state['state']
    groups = optimizer_param_groups
    if len(groups) != 2 or any(not isinstance(name, str) for group in groups for name in group['params']):
        raise RuntimeError('optimizer state does not match the frozen two named AdamW groups')
    group_sets = [{canonical_name(name) for name in group['params']} for group in groups]
    if group_sets[0] & group_sets[1] or group_sets[0] | group_sets[1] != {str(x['name']) for x in canonical_layout}:
        raise RuntimeError('AdamW group membership differs from frozen canonical layout')
    hparams = []
    for group in groups:
        if group.get('foreach') is not False or group.get('fused') is not False or float(group['weight_decay']) != 0.0:
            raise RuntimeError('online tile requires the frozen foreach=False/fused=False/weight_decay=0 AdamW')
        hparams.append((float(group['lr']), float(group['betas'][0]), float(group['betas'][1]), float(group['eps'])))
    if hparams[0] != hparams[1]:
        raise RuntimeError('frozen AdamW parameter groups do not share mapping hyperparameters')
    lr, beta1, beta2, eps = hparams[0]
    bc1, bc2 = 1.0 - beta1 ** 21, 1.0 - beta2 ** 21

    g0 = np.memmap(baseline_gradient_path, dtype=np.float32, mode='r', shape=(n_total,))
    dp = np.memmap(dg_positive_path, dtype=np.float32, mode='r', shape=(n_total,))
    dn = np.memmap(dg_negative_path, dtype=np.float32, mode='r', shape=(n_total,))
    uactual = np.memmap(actual_update_path, dtype=np.float32, mode='r', shape=(n_total,))
    for path in (Path(baseline_gradient_path), Path(dg_positive_path), Path(dg_negative_path), Path(actual_update_path)):
        if path.stat().st_size != 4 * n_total:
            raise RuntimeError(f'wrong FP32 vector size: {path}')
    oracle_update_paths = dict(oracle_update_paths or {})
    oracle_names = list(oracle_update_paths)
    oracle_vectors = {
        name: np.memmap(path, dtype=np.float32, mode='r', shape=(n_total,))
        for name, path in oracle_update_paths.items()
    }
    for name, path in oracle_update_paths.items():
        if Path(path).stat().st_size != 4 * n_total:
            raise RuntimeError(f'{name}: actual oracle update has wrong size: {path}')
    host = np.empty((6 + k + len(oracle_names), chunk_elements), dtype=np.float32)

    device = torch.device('cuda:0')
    dot_acc = torch.zeros((12, k), dtype=torch.float64, device=device)
    diag_acc = torch.zeros((6, k), dtype=torch.float64, device=device)
    grad_norm_acc = torch.zeros(k, dtype=torch.float64, device=device)
    oracle_dot_acc = torch.zeros((len(oracle_names), k), dtype=torch.float64, device=device)
    vector_read_seconds = host_loop_seconds = 0.0
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    io_before = _process_io()
    event_start = torch.cuda.Event(enable_timing=True)
    event_end = torch.cuda.Event(enable_timing=True)
    event_start.record()

    offset = 0
    for item in canonical_layout:
        name = str(item['name'])
        width_param = int(item['numel'])
        st = state.get(name)
        if st is None or float(st['step'].item()) != 20.0:
            raise RuntimeError(f'{name}: invalid Step20 AdamW state')
        m_cpu = st['exp_avg'].detach().cpu().numpy().reshape(-1)
        v_cpu = st['exp_avg_sq'].detach().cpu().numpy().reshape(-1)
        if len(m_cpu) != width_param or len(v_cpu) != width_param:
            raise RuntimeError(f'{name}: optimizer moment/layout size mismatch')
        for begin in range(0, width_param, chunk_elements):
            end = min(width_param, begin + chunk_elements)
            width = end - begin
            sl = slice(offset + begin, offset + end)
            t0 = time.perf_counter()
            np.copyto(host[0, :width], g0[sl])
            np.copyto(host[1, :width], m_cpu[begin:end])
            np.copyto(host[2, :width], v_cpu[begin:end])
            np.copyto(host[3, :width], dp[sl])
            np.copyto(host[4, :width], dn[sl])
            np.copyto(host[5, :width], uactual[sl])
            for qi, grad in enumerate(gradient_vectors):
                np.copyto(host[6 + qi, :width], grad[sl])
            for oi, name in enumerate(oracle_names):
                np.copyto(host[6 + k + oi, :width], oracle_vectors[name][sl])
            vector_read_seconds += time.perf_counter() - t0

            t0 = time.perf_counter()
            x = torch.from_numpy(host[:6 + k + len(oracle_names), :width]).to(device=device, non_blocking=False).to(torch.float64)
            g, m, v, dpos, dneg, u0_actual = x[:6].unbind(0)
            h = x[6:6 + k]
            oracle_updates = x[6 + k:]
            h2 = h * h
            mh = (beta1 * m + (1.0 - beta1) * g) / bc1
            vh = (beta2 * v + (1.0 - beta2) * g * g) / bc2
            root = torch.sqrt(torch.clamp_min(vh, 0.0))
            den = root + eps
            u0 = (-lr * mh / den).to(torch.float32).to(torch.float64)
            jpre = -lr * ((1.0 - beta1) / bc1) / den
            jfull = jpre.clone()
            nz = root > 0
            jfull[nz] += lr * ((1.0 - beta2) / bc2) * mh[nz] * g[nz] / (root[nz] * den[nz] * den[nz])
            dpos_pre = (jpre * dpos).to(torch.float32).to(torch.float64)
            dpos_full = (jfull * dpos).to(torch.float32).to(torch.float64)
            dneg_pre = (jpre * dneg).to(torch.float32).to(torch.float64)
            dneg_full = (jfull * dneg).to(torch.float32).to(torch.float64)
            spa, spb = map(float, clip_scales['positive'])
            sna, snb = map(float, clip_scales['negative'])

            def finite_update(gx):
                mhx = (beta1 * m + (1.0 - beta1) * gx) / bc1
                vhx = (beta2 * v + (1.0 - beta2) * gx * gx) / bc2
                return (-lr * mhx / (torch.sqrt(torch.clamp_min(vhx, 0.0)) + eps)).to(torch.float32).to(torch.float64)

            upa = finite_update((g + 0.5 * dpos) * spa)
            upb = finite_update((g - 0.5 * dpos) * spb)
            una = finite_update((g + 0.5 * dneg) * sna)
            unb = finite_update((g - 0.5 * dneg) * snb)
            map_matrix = torch.stack((u0, u0_actual, dpos, dpos_pre, dpos_full, upa, upb,
                                      dneg, dneg_pre, dneg_full, una, unb))
            dot_acc.add_(map_matrix @ h.T)
            if oracle_names:
                oracle_dot_acc.add_(oracle_updates @ h.T)
            diag_matrix = torch.stack((u0_actual * dpos_full, u0 * dpos_full,
                                       0.5 * (upa * upa - upb * upb),
                                       u0_actual * dneg_full, u0 * dneg_full,
                                       0.5 * (una * una - unb * unb)))
            diag_acc.add_(diag_matrix @ h2.T)
            grad_norm_acc.add_(h2.sum(dim=1, dtype=torch.float64))
            host_loop_seconds += time.perf_counter() - t0
            del x, g, m, v, dpos, dneg, u0_actual, h, h2, mh, vh, root, den, u0, jpre, jfull
            del dpos_pre, dpos_full, dneg_pre, dneg_full, upa, upb, una, unb, map_matrix, diag_matrix
        offset += width_param
    if offset != n_total:
        raise RuntimeError(f'tiled projection consumed {offset}, expected {n_total}')
    event_end.record()
    event_end.synchronize()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    io_after = _process_io()
    dots = dot_acc.detach().cpu().numpy().astype(np.float64, copy=False)
    diags = diag_acc.detach().cpu().numpy().astype(np.float64, copy=False)
    norms = grad_norm_acc.detach().cpu().numpy().astype(np.float64, copy=False)
    oracle_dots = oracle_dot_acc.detach().cpu().numpy().astype(np.float64, copy=False)
    outputs = []
    for qi in range(k):
        sums = {'a_pred_u0': float(dots[0, qi]), 'a_actual_u0': float(dots[1, qi]),
                'gradient_norm_sq': float(norms[qi]),
                'none_grad_parameter_count': int(none_grad_parameter_counts[qi])}
        ix = 2
        for direction in ('positive', 'negative'):
            for metric in ('Dg', 'du_precond_only', 'du_full_J', 'uA_finite', 'uB_finite'):
                sums[f'{direction}_{metric}'] = float(dots[ix, qi])
                ix += 1
        for direction, base in (('positive', 0), ('negative', 3)):
            sums[f'{direction}_diag_fullJ_actualU0'] = float(diags[base, qi])
            sums[f'{direction}_diag_fullJ_predU0'] = float(diags[base + 1, qi])
            sums[f'{direction}_diag_finite'] = float(diags[base + 2, qi])
        result = _projection_result(sums, euc_scales.get('baseline_delta_nlls', [0.0] * k)[qi],
                                    euc_scales['euc_raw_scale'], euc_scales['euc_norm_scale'])
        result['oracle_update_projections'] = {
            name: float(oracle_dots[oi, qi]) for oi, name in enumerate(oracle_names)
        }
        outputs.append(result)
    timings = {
        'projection_backend': 'gpu_online_five_base_vectors_fp64_tiled',
        'tile_size': k,
        'elapsed_seconds': elapsed,
        'vector_read_seconds': vector_read_seconds,
        'host_loop_seconds_including_h2d_enqueue': host_loop_seconds,
        'gpu_event_seconds_including_h2d': float(event_start.elapsed_time(event_end)) / 1000.0,
        'process_read_bytes_delta': max(0, io_after.get('read_bytes', 0) - io_before.get('read_bytes', 0)),
        'process_rchar_delta': max(0, io_after.get('rchar', 0) - io_before.get('rchar', 0)),
        'peak_gpu_allocated_bytes': int(torch.cuda.max_memory_allocated(device)),
        'peak_gpu_reserved_bytes': int(torch.cuda.max_memory_reserved(device)),
        'chunk_elements': int(chunk_elements),
        'base_vectors': ['g0', 'm0', 'v0', 'Dg_positive', 'Dg_negative'],
        'additional_oracle_vector': 'actual baseline01 update',
        'gradient_vectors_are_independent_not_summed': True,
        'oracle_update_vectors_fused': oracle_names,
    }
    return outputs, timings
