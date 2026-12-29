# ============================================================
# hot_transport_chunk_corr.py
# ============================================================
# 分块稳健 HOT（Hybrid Optimal Transport）
# - 内层：相关距离 + Sinkhorn（分块流式）
# - 外层：稳定 Sinkhorn（log-domain，自适应 eps）
# - 保留旧版数值安全函数与接口兼容性
# ============================================================

import os
from typing import List, Tuple, Optional, Dict, Union
import torch


# -------------------- dtype 适配 --------------------
_Q_NORM = os.environ.get("BDC_Q_NORM", "").strip().lower()
_P_NORM = os.environ.get("BDC_P_NORM", "").strip().lower()

_DTYPE_MAP = {
    "float32": torch.float32,
    "float64": torch.float64,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    torch.float32: torch.float32,
    torch.float64: torch.float64,
    torch.bfloat16: torch.bfloat16,
}
def _as_dtype(dtype: Union[str, torch.dtype]) -> torch.dtype:
    return _DTYPE_MAP.get(dtype, torch.float32)


# -------------------- 安全统计函数 --------------------
@torch.no_grad()
def _safe_cast_for_stats(X: torch.Tensor) -> torch.Tensor:
    if X.dtype != torch.float32:
        return X.to(torch.float32)
    return X


@torch.no_grad()
def _safe_mask(x: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(x)

@torch.no_grad()
def _safe_min(x: torch.Tensor, default: float = 0.0) -> torch.Tensor:
    m = _safe_mask(x)
    if m.any():
        return torch.min(x[m])
    return torch.tensor(default, dtype=x.dtype, device=x.device)

@torch.no_grad()
def _safe_mean(x: torch.Tensor, default: float = 1.0) -> torch.Tensor:
    m = _safe_mask(x)
    if m.any():
        return torch.mean(x[m])
    return torch.tensor(default, dtype=x.dtype, device=x.device)

@torch.no_grad()
def _safe_median(x: torch.Tensor, default: float = 1.0) -> torch.Tensor:
    m = _safe_mask(x)
    if m.any():
        return torch.median(x[m])
    return torch.tensor(default, dtype=x.dtype, device=x.device)


# ============================================================
# 内层：相关距离 + Sinkhorn（分块）
# ============================================================

@torch.no_grad()
def _zscore_along_time(X: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """按时间维度做 z-score 标准化，用于相关距离。"""
    X = _safe_cast_for_stats(X)
    mean = X.mean(dim=0, keepdim=True)
    var = ((X - mean) ** 2).sum(dim=0, keepdim=True) / max(X.shape[0] - 1, 1)
    std = torch.sqrt(var + eps)
    return (X - mean) / std


@torch.no_grad()
def corr_distance_matrix(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """计算相关距离矩阵：d_corr = 1 - corr(x,y)。"""
    return 1.0 - pearson_correlation_matrix(X, Y, eps=eps)


@torch.no_grad()
def pearson_correlation_matrix(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute the feature-level Pearson correlation matrix rho in [-1, 1]."""
    T = min(X.shape[0], Y.shape[0])
    X = _safe_cast_for_stats(X[:T])
    Y = _safe_cast_for_stats(Y[:T])
    ZX = _zscore_along_time(X, eps)
    ZY = _zscore_along_time(Y, eps)
    rho = (ZX.T @ ZY) / max(T - 1, 1)
    return torch.clamp(rho, -1.0, 1.0)


@torch.no_grad()
def cosine_similarity_matrix(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute feature-level cosine similarity in [-1, 1]."""
    T = min(X.shape[0], Y.shape[0])
    X = _safe_cast_for_stats(X[:T])
    Y = _safe_cast_for_stats(Y[:T])
    X_norm = X / torch.linalg.vector_norm(X, dim=0, keepdim=True).clamp_min(eps)
    Y_norm = Y / torch.linalg.vector_norm(Y, dim=0, keepdim=True).clamp_min(eps)
    sim = X_norm.T @ Y_norm
    return torch.clamp(sim, -1.0, 1.0)


def _normalize_dependency_score_kind(kind: str) -> str:
    normalized = (kind or "bdcorr").strip().lower().replace("-", "_")
    aliases = {
        "bdc": "bdcorr",
        "bdcorr_abs": "bdcorr",
        "abs_pearson": "pearson",
        "pearson_abs": "pearson",
        "abs_cosine": "cosine",
        "cosine_abs": "cosine",
    }
    normalized = aliases.get(normalized, normalized)
    supported = {"bdcorr", "pearson", "cosine", "random"}
    if normalized not in supported:
        raise ValueError(f"Unsupported dependency_score_kind: {kind}")
    return normalized


def _normalize_feature_dependency_mode(mode: str) -> str:
    normalized = (mode or "score").strip().lower().replace("-", "_")
    aliases = {
        "fixed": "uniform",
        "none": "uniform",
        "dependency": "score",
    }
    normalized = aliases.get(normalized, normalized)
    supported = {"score", "uniform", "random"}
    if normalized not in supported:
        raise ValueError(f"Unsupported feature_dependency_mode: {mode}")
    return normalized


def _normalize_layer_dependency_mode(mode: str) -> str:
    normalized = (mode or "score").strip().lower().replace("-", "_")
    aliases = {
        "fixed": "relative_depth",
        "depth": "relative_depth",
        "relative": "relative_depth",
        "none": "uniform",
        "dependency": "score",
    }
    normalized = aliases.get(normalized, normalized)
    supported = {"score", "uniform", "relative_depth", "random"}
    if normalized not in supported:
        raise ValueError(f"Unsupported layer_dependency_mode: {mode}")
    return normalized


def _stable_random_seed(base_seed: int, *parts: int) -> int:
    seed = int(base_seed) % 2_147_483_647
    for part in parts:
        seed = (seed * 1_103_515_245 + 12_345 + int(part)) % 2_147_483_647
    return seed


@torch.no_grad()
def _random_scores(
    shape: Tuple[int, ...],
    device: Union[str, torch.device],
    random_seed: int,
    *seed_parts: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_stable_random_seed(random_seed, *seed_parts))
    return torch.rand(shape, generator=generator, dtype=torch.float32).to(device)


@torch.no_grad()
def _uniform_row_weights(
    rows: int,
    cols: int,
    device: Union[str, torch.device],
) -> torch.Tensor:
    if rows <= 0 or cols <= 0:
        return torch.empty((rows, cols), device=device, dtype=torch.float32)
    return torch.full((rows, cols), 1.0 / cols, device=device, dtype=torch.float32)


@torch.no_grad()
def _relative_depth_row_weights(
    rows: int,
    cols: int,
    device: Union[str, torch.device],
) -> torch.Tensor:
    weights = torch.zeros((rows, cols), device=device, dtype=torch.float32)
    if rows <= 0 or cols <= 0:
        return weights
    if cols == 1:
        weights[:, 0] = 1.0
        return weights
    if rows == 1:
        weights[0, 0] = 1.0
        return weights
    for i in range(rows):
        j = int(round(i * (cols - 1) / max(rows - 1, 1)))
        weights[i, min(max(j, 0), cols - 1)] = 1.0
    return weights


@torch.no_grad()
def _double_center_matrix(D: torch.Tensor) -> torch.Tensor:
    row_mean = D.mean(dim=-1, keepdim=True)
    col_mean = D.mean(dim=-2, keepdim=True)
    global_mean = D.mean(dim=(-1, -2), keepdim=True)
    return D - row_mean - col_mean + global_mean


@torch.no_grad()
def _centered_distance_stack(
    X: torch.Tensor,
    eps: float = 1e-8,
    sample_limit: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    X = _safe_cast_for_stats(X)
    if sample_limit is not None and sample_limit > 0:
        X = X[:sample_limit]

    Xc = X.transpose(0, 1).contiguous()  # [N, T]
    D = torch.abs(Xc.unsqueeze(-1) - Xc.unsqueeze(-2))
    Dc = _double_center_matrix(D)
    dvar2 = Dc.square().mean(dim=(-1, -2)).clamp_min(0.0)
    dvar = torch.sqrt(dvar2 + eps)
    return Dc.to(torch.float32), dvar.to(torch.float32)


@torch.no_grad()
def _feature_bdcorr_from_centered(
    AX: torch.Tensor,
    dvar_x: torch.Tensor,
    AY: torch.Tensor,
    dvar_y: torch.Tensor,
    eps: float = 1e-8,
    channel_chunk: int = 32,
) -> torch.Tensor:
    n_x = AX.shape[0]
    n_y = AY.shape[0]
    channel_chunk = max(int(channel_chunk), 1)
    scores = torch.empty((n_x, n_y), device=AX.device, dtype=torch.float32)

    denom = (dvar_x.unsqueeze(1) * dvar_y.unsqueeze(0)).clamp_min(eps)
    flat_AY = AY.reshape(n_y, -1)
    norm_factor = float(AX.shape[-1] * AX.shape[-2])

    for i0 in range(0, n_x, channel_chunk):
        i1 = min(i0 + channel_chunk, n_x)
        flat_AX = AX[i0:i1].reshape(i1 - i0, -1)
        dcov2 = (flat_AX @ flat_AY.transpose(0, 1)) / norm_factor
        dcov = torch.sqrt(dcov2.clamp_min(0.0))
        bdcorr = dcov / torch.sqrt(denom[i0:i1] + eps)
        scores[i0:i1] = torch.clamp(bdcorr, 0.0, 1.0).to(torch.float32)

    return torch.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)


@torch.no_grad()
def compute_feature_bdcorr_scores(
    X: torch.Tensor,
    Y: torch.Tensor,
    eps: float = 1e-8,
    sample_limit: Optional[int] = None,
    channel_chunk: int = 32,
) -> torch.Tensor:
    T = min(X.shape[0], Y.shape[0])
    if sample_limit is not None and sample_limit > 0:
        T = min(T, sample_limit)
    X = X[:T]
    Y = Y[:T]
    AX, dvar_x = _centered_distance_stack(X, eps=eps, sample_limit=None)
    AY, dvar_y = _centered_distance_stack(Y, eps=eps, sample_limit=None)
    return _feature_bdcorr_from_centered(
        AX=AX,
        dvar_x=dvar_x,
        AY=AY,
        dvar_y=dvar_y,
        eps=eps,
        channel_chunk=channel_chunk,
    )


@torch.no_grad()
def compute_layer_bdc_matrix(
    X: torch.Tensor,
    eps: float = 1e-8,
    sample_limit: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    X = _safe_cast_for_stats(X)
    if sample_limit is not None and sample_limit > 0:
        X = X[:sample_limit]

    D = torch.cdist(X, X, p=2)
    B = _double_center_matrix(D)
    dvar2 = B.square().mean().clamp_min(0.0)
    dvar = torch.sqrt(dvar2 + eps)
    return B.to(torch.float32), dvar.to(torch.float32)


@torch.no_grad()
def compute_layer_bdcorr_score(
    BX: torch.Tensor,
    dvar_x: torch.Tensor,
    BY: torch.Tensor,
    dvar_y: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    dcov2 = (BX * BY).mean().clamp_min(0.0)
    dcov = torch.sqrt(dcov2)
    denom = torch.sqrt((dvar_x * dvar_y).clamp_min(eps))
    score = dcov / (denom + eps)
    score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0)
    return torch.clamp(score.to(torch.float32), 0.0, 1.0)


@torch.no_grad()
def compute_feature_dependency_scores(
    X: torch.Tensor,
    Y: torch.Tensor,
    dependency_score_kind: str = "bdcorr",
    eps: float = 1e-8,
    channel_chunk: int = 32,
    random_seed: int = 0,
    layer_i: int = 0,
    layer_j: int = 0,
) -> torch.Tensor:
    kind = _normalize_dependency_score_kind(dependency_score_kind)
    if kind == "bdcorr":
        AX, dvar_x = _centered_distance_stack(X, eps=eps, sample_limit=None)
        AY, dvar_y = _centered_distance_stack(Y, eps=eps, sample_limit=None)
        scores = _feature_bdcorr_from_centered(
            AX=AX,
            dvar_x=dvar_x,
            AY=AY,
            dvar_y=dvar_y,
            eps=eps,
            channel_chunk=channel_chunk,
        )
    elif kind == "pearson":
        scores = pearson_correlation_matrix(X, Y, eps=eps).abs()
    elif kind == "cosine":
        scores = cosine_similarity_matrix(X, Y, eps=eps).abs()
    else:
        scores = _random_scores(
            (X.shape[1], Y.shape[1]),
            X.device,
            random_seed,
            101,
            layer_i,
            layer_j,
        )
    scores = torch.nan_to_num(scores.to(torch.float32), nan=0.0, posinf=1.0, neginf=0.0)
    return torch.clamp(scores, 0.0, 1.0)


@torch.no_grad()
def compute_layer_dependency_score(
    X: torch.Tensor,
    Y: torch.Tensor,
    dependency_score_kind: str = "bdcorr",
    eps: float = 1e-8,
    random_seed: int = 0,
    layer_i: int = 0,
    layer_j: int = 0,
) -> torch.Tensor:
    kind = _normalize_dependency_score_kind(dependency_score_kind)
    if kind == "random":
        return _random_scores((), X.device, random_seed, 202, layer_i, layer_j)

    BX, dvar_layer_x = compute_layer_bdc_matrix(X, eps=eps, sample_limit=None)
    BY, dvar_layer_y = compute_layer_bdc_matrix(Y, eps=eps, sample_limit=None)
    if kind == "bdcorr":
        return compute_layer_bdcorr_score(
            BX=BX,
            dvar_x=dvar_layer_x,
            BY=BY,
            dvar_y=dvar_layer_y,
            eps=eps,
        )
    if kind == "pearson":
        score = pearson_correlation_matrix(
            BX.reshape(-1, 1),
            BY.reshape(-1, 1),
            eps=eps,
        ).abs().squeeze()
    else:
        score = cosine_similarity_matrix(
            BX.reshape(-1, 1),
            BY.reshape(-1, 1),
            eps=eps,
        ).abs().squeeze()
    score = torch.nan_to_num(score.to(torch.float32), nan=0.0, posinf=1.0, neginf=0.0)
    return torch.clamp(score, 0.0, 1.0)


@torch.no_grad()
def compute_row_softmax(
    scores: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    tau = max(float(temperature), 1e-8)
    scores = torch.nan_to_num(scores.to(torch.float32), nan=0.0, posinf=1.0, neginf=0.0)
    scores = scores / tau
    scores = scores - scores.max(dim=1, keepdim=True).values
    weights = torch.softmax(scores, dim=1)
    weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    row_sums = weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return weights / row_sums


@torch.no_grad()
def compute_global_softmax(
    scores: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    tau = max(float(temperature), 1e-8)
    scores = torch.nan_to_num(scores.to(torch.float32), nan=0.0, posinf=1.0, neginf=0.0)
    flat_scores = scores.reshape(-1) / tau
    flat_scores = flat_scores - flat_scores.max()
    weights = torch.softmax(flat_scores, dim=0).reshape_as(scores)
    weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    total = weights.sum().clamp_min(1e-12)
    return weights / total


@torch.no_grad()
def compute_col_softmax(
    scores: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Column-wise softmax: each SOURCE channel distributes mass over targets.

    Mirror of compute_row_softmax along dim=0, normalized per column instead of
    per row so that every source channel's contribution sums to one.
    """
    tau = max(float(temperature), 1e-8)
    scores = torch.nan_to_num(scores.to(torch.float32), nan=0.0, posinf=1.0, neginf=0.0)
    scores = scores / tau
    scores = scores - scores.max(dim=0, keepdim=True).values
    weights = torch.softmax(scores, dim=0)
    weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    col_sums = weights.sum(dim=0, keepdim=True).clamp_min(1e-12)
    return weights / col_sums


@torch.no_grad()
def sinkhorn_uniform_streaming(
    C: torch.Tensor, a: torch.Tensor, b: torch.Tensor, reg: float,
    n_iters: int = 200, tol: float = 1e-6,
    block_cols: int = 2048, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """节省内存的 Sinkhorn for uniform marginals（分块 log-domain 实现）。"""
    n, m = C.shape
    logu = torch.zeros(n, device=C.device, dtype=torch.float32)
    logv = torch.zeros(m, device=C.device, dtype=torch.float32)
    loga = a.clamp_min(1e-30).log()
    logb = b.clamp_min(1e-30).log()
    C_scaled = (C / reg).to(torch.float32)

    def log_Kv(lv):
        out = torch.full((n,), -float("inf"), device=C.device, dtype=torch.float32)
        for j0 in range(0, m, block_cols):
            j1 = min(j0 + block_cols, m)
            block = (-C_scaled[:, j0:j1]) + lv[j0:j1]
            out = torch.logaddexp(out, torch.logsumexp(block, dim=1))
        return out

    def log_KTu(lu):
        out = torch.full((m,), -float("inf"), device=C.device, dtype=torch.float32)
        for i0 in range(0, n, block_cols):
            i1 = min(i0 + block_cols, n)
            block = (-C_scaled[i0:i1, :]) + lu[i0:i1].unsqueeze(1)
            out = torch.logaddexp(out, torch.logsumexp(block, dim=0))
        return out

    prev_err = 1e9
    for t in range(n_iters):
        logu = loga - log_Kv(logv)
        logv = logb - log_KTu(logu)
        if (t % 10 == 0) or (t == n_iters - 1):
            lKv = log_Kv(logv)
            row_marg = (logu + lKv).exp()
            err = (row_marg - a).abs().sum().item()
            if err < tol or abs(err - prev_err) < tol * 0.1:
                break
            prev_err = err

    Q = torch.empty((n, m), device=C.device, dtype=dtype)
    for i0 in range(0, n, block_cols):
        i1 = min(i0 + block_cols, n)
        block = (-C_scaled[i0:i1, :]) + logu[i0:i1].unsqueeze(1) + logv.unsqueeze(0)
        Q[i0:i1, :] = block.exp().to(dtype)
    Q /= Q.sum()
    return Q.to(torch.float32)


@torch.no_grad()
def compute_Q_and_layer_costs(
    X_list: List[torch.Tensor],
    Y_list: List[torch.Tensor],
    reg_inner: float = 0.1,
    device: str = "cuda",
    dtype: Union[str, torch.dtype] = torch.float32,
    verbose: bool = True,
    alignment_mode: str = "ot",
    tau_feature: float = 1.0,
    bdc_sample_limit: int = 128,
    bdc_channel_chunk: int = 32,
    sign_gate_threshold: float = 0.0,
    dependency_score_kind: str = "bdcorr",
    random_seed: int = 0,
    feature_dependency_mode: str = "score",
    layer_dependency_mode: str = "score",
) -> Tuple[List[List[torch.Tensor]], torch.Tensor, Dict]:
    """
    对每一对 (ℓ,m)：
      - ot: 相关距离矩阵 + Sinkhorn，layer 值为 cost
      - bdc_minimal: BDCorr + row-softmax，layer 值为 Bdc-M 后的 BDCorr
    """
    bdc_row_softmax_modes = {"bdc_minimal", "sign-bdc-minimal", "sign_bdc_minimal"}
    bdc_col_softmax_modes = {"bdc_minimal_col", "bdc-minimal-col"}
    bdc_global_softmax_modes = {"bdc_minimal_global_norm", "bdc-minimal-global-norm"}
    bdc_no_norm_modes = {"bdc_minimal_no_norm", "sign-bdc-minimal-no-norm", "sign_bdc_minimal_no_norm"}
    sign_bdc_modes = {"sign-bdc-minimal", "sign_bdc_minimal", "sign-bdc-minimal-no-norm", "sign_bdc_minimal_no_norm"}
    supported_modes = ({"ot"} | bdc_row_softmax_modes | bdc_col_softmax_modes
                       | bdc_global_softmax_modes | bdc_no_norm_modes)
    dependency_score_kind = _normalize_dependency_score_kind(dependency_score_kind)
    feature_dependency_mode = _normalize_feature_dependency_mode(feature_dependency_mode)
    layer_dependency_mode = _normalize_layer_dependency_mode(layer_dependency_mode)

    L = len(X_list)
    M = len(Y_list)
    Q_list = [[None for _ in range(M)] for _ in range(L)]
    C_layer = torch.empty((L, M), device=device, dtype=torch.float32)

    if alignment_mode not in supported_modes:
        raise ValueError(f"Unsupported alignment_mode: {alignment_mode}")

    for i in range(L):
        for j in range(M):
            X = X_list[i].to(device, dtype=torch.float32)
            Y = Y_list[j].to(device, dtype=torch.float32)
            if alignment_mode == "ot":
                C_inner = corr_distance_matrix(X, Y)
                C_inner = torch.nan_to_num(C_inner, nan=1.0, posinf=2.0, neginf=0.0)

                a = torch.full((C_inner.shape[0],), 1.0 / C_inner.shape[0], device=device)
                b = torch.full((C_inner.shape[1],), 1.0 / C_inner.shape[1], device=device)

                Q = sinkhorn_uniform_streaming(C_inner, a, b, reg=reg_inner)
                layer_val = (C_inner * Q).sum()
            else:
                T_pair = min(X.shape[0], Y.shape[0])
                if bdc_sample_limit is not None and bdc_sample_limit > 0:
                    T_pair = min(T_pair, bdc_sample_limit)
                X_pair = X[:T_pair]
                Y_pair = Y[:T_pair]

                if feature_dependency_mode == "uniform":
                    feature_scores = torch.zeros(
                        (X_pair.shape[1], Y_pair.shape[1]),
                        device=device,
                        dtype=torch.float32,
                    )
                elif feature_dependency_mode == "random":
                    feature_scores = compute_feature_dependency_scores(
                        X_pair,
                        Y_pair,
                        dependency_score_kind="random",
                        channel_chunk=bdc_channel_chunk,
                        random_seed=random_seed,
                        layer_i=i,
                        layer_j=j,
                    )
                else:
                    feature_scores = compute_feature_dependency_scores(
                        X_pair,
                        Y_pair,
                        dependency_score_kind=dependency_score_kind,
                        channel_chunk=bdc_channel_chunk,
                        random_seed=random_seed,
                        layer_i=i,
                        layer_j=j,
                    )
                sign_mask = None
                if alignment_mode in sign_bdc_modes and feature_dependency_mode == "score":
                    rho_feature = pearson_correlation_matrix(X_pair, Y_pair)
                    sign_mask = (rho_feature > float(sign_gate_threshold)).to(torch.float32)
                    feature_scores = feature_scores * sign_mask

                if _Q_NORM == "l1":
                    # scores are already in [0, 1]; use them linearly instead of exp()
                    Q = feature_scores / feature_scores.sum(dim=1, keepdim=True).clamp_min(1e-12)
                elif alignment_mode in bdc_row_softmax_modes:
                    Q = compute_row_softmax(feature_scores, temperature=tau_feature)
                elif alignment_mode in bdc_col_softmax_modes:
                    Q = compute_col_softmax(feature_scores, temperature=tau_feature)
                elif alignment_mode in bdc_global_softmax_modes:
                    Q = compute_global_softmax(feature_scores, temperature=tau_feature)
                elif feature_dependency_mode == "uniform":
                    Q = _uniform_row_weights(X_pair.shape[1], Y_pair.shape[1], device)
                else:
                    Q = torch.nan_to_num(
                        feature_scores.to(torch.float32),
                        nan=0.0,
                        posinf=1.0,
                        neginf=0.0,
                    )

                if layer_dependency_mode == "uniform":
                    layer_val = torch.tensor(0.0, device=device, dtype=torch.float32)
                elif layer_dependency_mode == "relative_depth":
                    layer_val = _relative_depth_row_weights(L, M, device)[i, j]
                elif layer_dependency_mode == "random":
                    layer_val = compute_layer_dependency_score(
                        X_pair,
                        Y_pair,
                        dependency_score_kind="random",
                        random_seed=random_seed,
                        layer_i=i,
                        layer_j=j,
                    )
                else:
                    layer_val = compute_layer_dependency_score(
                        X_pair,
                        Y_pair,
                        dependency_score_kind=dependency_score_kind,
                        random_seed=random_seed,
                        layer_i=i,
                        layer_j=j,
                    )

            Q_list[i][j] = Q.detach().cpu()
            C_layer[i, j] = layer_val

            if verbose and (i == 0 or j == 0):
                if alignment_mode == "ot":
                    print(f"[Layer {i},{j}][ot] cost={layer_val.item():.4f}")
                else:
                    q_row_sums = Q.sum(dim=1)
                    sign_msg = ""
                    if sign_mask is not None:
                        sign_msg = (
                            f" sign_keep_ratio={sign_mask.mean().item():.4f}"
                            f" sign_gate_threshold={float(sign_gate_threshold):.4f}"
                        )
                    print(
                        f"[Layer {i},{j}][{alignment_mode}/{dependency_score_kind}] "
                        f"feature_mode={feature_dependency_mode} "
                        f"layer_mode={layer_dependency_mode} "
                        f"score_min={feature_scores.min().item():.4f} "
                        f"score_max={feature_scores.max().item():.4f} "
                        f"score_mean={feature_scores.mean().item():.4f} "
                        f"q_row_sum_mean={q_row_sums.mean().item():.4f} "
                        f"layer_score={layer_val.item():.4f}"
                        f"{sign_msg}"
                    )

    aux = {
        "L": L,
        "M": M,
        "reg_inner": reg_inner,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "alignment_mode": alignment_mode,
        "tau_feature": tau_feature,
        "bdc_sample_limit": bdc_sample_limit,
        "bdc_channel_chunk": bdc_channel_chunk,
        "sign_gate_threshold": sign_gate_threshold,
        "dependency_score_kind": dependency_score_kind,
        "random_seed": random_seed,
        "feature_dependency_mode": feature_dependency_mode,
        "layer_dependency_mode": layer_dependency_mode,
    }
    return Q_list, C_layer, aux


# ============================================================
# 外层：稳定 Sinkhorn（log-domain + 自适应 eps）
# ============================================================

@torch.no_grad()
def normalize_cost(
    C: torch.Tensor,
    method: str = "median",
    scale_hint: float = 1.0,
) -> torch.Tensor:
    """数值稳化但不改变相对大小。"""
    C = C.to(torch.float64)
    if method == "median":
        C_min = _safe_min(C, default=0.0)
        C_shift = C - C_min
        med = _safe_median(C_shift, default=1.0)
        med = torch.clamp(med, min=1e-12)
        return (C_shift / med * scale_hint).to(torch.float32)
    elif method == "per_token_feature":
        mean = torch.clamp(_safe_mean(C, default=1.0), min=1e-12)
        return (C / mean * scale_hint).to(torch.float32)
    elif method == "min_shift":
        C_min = _safe_min(C, default=0.0)
        return (C - C_min).to(torch.float32)
    else:
        return C.to(torch.float32)


@torch.no_grad()
def compute_P_stable(
    C_layer: torch.Tensor,
    reg_outer: float = 0.5,
    max_iters: int = 1000,
    tol: float = 1e-7,
    normalize: str = "median",
    max_eps_grow: int = 6,
    clip_large: Optional[float] = None,
    verbose: bool = False,
    alignment_mode: str = "ot",
    tau_layer: float = 1.0,
    legacy_row_scale: bool = True,
    layer_dependency_mode: str = "score",
) -> torch.Tensor:
    """外层稳定 Sinkhorn，或 BDC minimal 的 row-softmax 兼容输出。"""
    L, M = C_layer.shape
    layer_dependency_mode = _normalize_layer_dependency_mode(layer_dependency_mode)
    if alignment_mode in {"bdc_minimal_global_norm", "bdc-minimal-global-norm"}:
        if layer_dependency_mode == "uniform":
            P_saved = torch.full(
                (L, M),
                1.0 / max(L * M, 1),
                device=C_layer.device,
                dtype=torch.float32,
            )
        elif layer_dependency_mode == "relative_depth":
            P_saved = _relative_depth_row_weights(L, M, C_layer.device)
            P_saved = P_saved / max(L, 1) if legacy_row_scale else P_saved
        else:
            P_saved = compute_global_softmax(C_layer, temperature=tau_layer)
        P_saved = torch.nan_to_num(P_saved, nan=0.0, posinf=0.0, neginf=0.0)
        if verbose:
            row_sums = P_saved.sum(dim=1)
            print(
                f"[HOT][{alignment_mode}/{layer_dependency_mode}] global-softmax "
                f"min={P_saved.min().item():.4e} max={P_saved.max().item():.4e} "
                f"mean={P_saved.mean().item():.4e} total={P_saved.sum().item():.4f} "
                f"row_sum_min={row_sums.min().item():.4e} row_sum_max={row_sums.max().item():.4e}"
            )
        return P_saved

    if alignment_mode in {"bdc_minimal_col", "bdc-minimal-col"}:
        if layer_dependency_mode == "uniform":
            P_col = _uniform_row_weights(L, M, C_layer.device)
        elif layer_dependency_mode == "relative_depth":
            P_col = _relative_depth_row_weights(L, M, C_layer.device)
        else:
            P_col = compute_col_softmax(C_layer, temperature=tau_layer)
        if verbose:
            col_sums = P_col.sum(dim=0)
            print(
                f"[HOT][{alignment_mode}/{layer_dependency_mode}] raw col-softmax "
                f"min={P_col.min().item():.4e} max={P_col.max().item():.4e} "
                f"mean={P_col.mean().item():.4e} col_sum_mean={col_sums.mean().item():.4f}"
            )
        # same legacy compatibility scaling as the row-softmax path
        P_saved = P_col / max(L, 1) if legacy_row_scale else P_col
        P_saved = torch.nan_to_num(P_saved, nan=0.0, posinf=0.0, neginf=0.0)
        return P_saved

    if alignment_mode in {"bdc_minimal", "sign-bdc-minimal", "sign_bdc_minimal"}:
        if layer_dependency_mode == "uniform":
            P_row = _uniform_row_weights(L, M, C_layer.device)
        elif layer_dependency_mode == "relative_depth":
            P_row = _relative_depth_row_weights(L, M, C_layer.device)
        elif _P_NORM == "l1":
            P_row = C_layer / C_layer.sum(dim=1, keepdim=True).clamp_min(1e-12)
        else:
            P_row = compute_row_softmax(C_layer, temperature=tau_layer)
        if verbose:
            row_sums = P_row.sum(dim=1)
            print(
                f"[HOT][{alignment_mode}/{layer_dependency_mode}] raw row-softmax "
                f"min={P_row.min().item():.4e} max={P_row.max().item():.4e} "
                f"mean={P_row.mean().item():.4e} row_sum_mean={row_sums.mean().item():.4f}"
            )

        # Keep the saved tensor compatible with the legacy fusion code, which
        # later multiplies P_eff by L_eff to recover a row-wise mixing weight.
        P_saved = P_row / max(L, 1) if legacy_row_scale else P_row
        P_saved = torch.nan_to_num(P_saved, nan=0.0, posinf=0.0, neginf=0.0)

        if verbose:
            saved_row_sums = P_saved.sum(dim=1)
            print(
                f"[HOT][{alignment_mode}/{layer_dependency_mode}] saved P "
                f"min={P_saved.min().item():.4e} max={P_saved.max().item():.4e} "
                f"mean={P_saved.mean().item():.4e} row_sum_mean={saved_row_sums.mean().item():.4e}"
            )
        return P_saved
    if alignment_mode in {"bdc_minimal_no_norm", "sign-bdc-minimal-no-norm", "sign_bdc_minimal_no_norm"}:
        if layer_dependency_mode == "uniform":
            P_saved = _uniform_row_weights(L, M, C_layer.device)
            P_saved = P_saved / max(L, 1) if legacy_row_scale else P_saved
            return P_saved
        if layer_dependency_mode == "relative_depth":
            P_saved = _relative_depth_row_weights(L, M, C_layer.device)
            P_saved = P_saved / max(L, 1) if legacy_row_scale else P_saved
            return P_saved
        P_saved = torch.nan_to_num(
            C_layer.to(torch.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        P_saved = torch.clamp(P_saved, 0.0, 1.0)
        if verbose:
            row_sums = P_saved.sum(dim=1)
            print(
                f"[HOT][{alignment_mode}] raw BDC scores "
                f"min={P_saved.min().item():.4e} max={P_saved.max().item():.4e} "
                f"mean={P_saved.mean().item():.4e} row_sum_mean={row_sums.mean().item():.4e}"
            )
        return P_saved

    C = C_layer.clone()
    C[~torch.isfinite(C)] = torch.tensor(float("inf"), dtype=C.dtype, device=C.device)
    if clip_large is not None:
        C = torch.clamp(C, max=clip_large)
    if normalize and normalize.lower() != "none":
        C = normalize_cost(C, method=normalize)

    r = torch.full((L,), 1.0 / L, dtype=torch.float64, device=C.device)
    c = torch.full((M,), 1.0 / M, dtype=torch.float64, device=C.device)
    logr = torch.log(r)
    logc = torch.log(c)

    def sinkhorn_logspace(eps: float) -> Optional[torch.Tensor]:
        logK = (-C.to(torch.float64)) / max(eps, 1e-12)
        logu = torch.zeros_like(logr)
        logv = torch.zeros_like(logc)

        for it in range(max_iters):
            A = logK + logv.unsqueeze(0)
            logu_new = logr - torch.logsumexp(A, dim=1)
            B = logK.T + logu_new.unsqueeze(0)
            logv_new = logc - torch.logsumexp(B, dim=1)
            if torch.max(torch.abs(logu_new - logu)).item() < tol:
                break
            logu, logv = logu_new, logv_new

        P_log = logK + logu.unsqueeze(1) + logv.unsqueeze(0)
        P = torch.exp(P_log)
        if torch.isfinite(P).all():
            return P.to(torch.float32)
        return None

    eps = max(float(reg_outer), 1e-12)
    for grow in range(max_eps_grow + 1):
        P_try = sinkhorn_logspace(eps)
        if P_try is not None:
            P_try /= P_try.sum()
            # 修正边际
            for _ in range(3):
                P_try = P_try * (1.0 / L) / (P_try.sum(dim=1, keepdim=True) + 1e-30)
                P_try = P_try * (1.0 / M) / (P_try.sum(dim=0, keepdim=True) + 1e-30)
            if verbose:
                print(f"[HOT] P ok, eps={eps:.3g}")
            return P_try
        eps *= 2.0
        if verbose:
            print(f"[HOT] Retry Sinkhorn with larger eps={eps:.3g}")
    return torch.zeros((L, M), dtype=torch.float32, device=C.device)


# ============================================================
# 重建阶段
# ============================================================

@torch.no_grad()
def reconstruct_X(
    P: torch.Tensor,
    Q_list: List[List[torch.Tensor]],
    Y_list: List[torch.Tensor],
) -> List[torch.Tensor]:
    """用 P 和 Q 重构 \hat X。"""
    L, M = P.shape
    device = P.device
    Xhat_list: List[torch.Tensor] = []
    for li in range(L):
        accum: Optional[torch.Tensor] = None
        for mj in range(M):
            Y_m = Y_list[mj]
            Q_lm = Q_list[li][mj]
            term = P[li, mj] * (Y_m @ Q_lm.T)
            accum = term if accum is None else (accum + term)
        Xhat = accum
        Xhat_list.append(Xhat.to(device))
    return Xhat_list
