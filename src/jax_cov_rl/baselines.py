"""Stage 1 classical covariance baselines (Rolling, EWMA, Ledoit-Wolf, DCC-GARCH) & metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from arch import arch_model
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


def ensure_spd(cov: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Symmetrize and clamp eigenvalues to guarantee strict positive definiteness."""
    cov = 0.5 * (cov + np.swapaxes(cov, -1, -2))
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, eps)
    return (eigvecs * eigvals[..., None, :]) @ np.swapaxes(eigvecs, -1, -2)


def cov_to_corr(cov: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convert covariance matrix (or batch of matrices) to correlation matrix."""
    diag = np.diagonal(cov, axis1=-2, axis2=-1)
    std = np.sqrt(np.maximum(diag, eps))
    denom = std[..., :, None] * std[..., None, :]
    corr = cov / np.maximum(denom, eps)
    return np.clip(corr, -1.0, 1.0)


def qlike_loss_per_step(pred_cov: np.ndarray, true_cov: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute normalized multivariate QLIKE (Stein's loss) per timestep.

    L(Sigma_hat, Sigma) = tr(Sigma_hat^{-1} Sigma) - log det(Sigma_hat^{-1} Sigma) - N >= 0.
    Equals 0 iff Sigma_hat == Sigma. Differs from Gaussian NLL only by a target-only constant.
    """
    pred = ensure_spd(pred_cov.astype(np.float64), eps=eps)
    true = ensure_spd(true_cov.astype(np.float64), eps=eps)
    n = pred.shape[-1]

    # Solve pred @ X = true -> X = pred^{-1} @ true
    inv_prod = np.linalg.solve(pred, true)
    trace_term = np.trace(inv_prod, axis1=-2, axis2=-1)

    _, logdet_pred = np.linalg.slogdet(pred)
    _, logdet_true = np.linalg.slogdet(true)
    return trace_term + (logdet_pred - logdet_true) - n


def gmv_weights(cov: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute Global Minimum Variance (GMV) portfolio weights: w = Sigma^{-1} 1 / (1^T Sigma^{-1} 1)."""
    cov_spd = ensure_spd(cov.astype(np.float64), eps=eps)
    n = cov_spd.shape[-1]
    ones = np.ones(cov_spd.shape[:-1] + (1,), dtype=np.float64)
    inv_ones = np.linalg.solve(cov_spd, ones)[..., 0]
    denom = np.sum(inv_ones, axis=-1, keepdims=True)
    return inv_ones / np.where(np.abs(denom) < 1e-12, 1e-12, denom)


@dataclass(frozen=True)
class EvaluationReport:
    """Summary of out-of-sample Stage 1 covariance forecasting metrics."""

    model_name: str
    qlike: float
    frob_cov: float
    frob_corr: float
    stress_vol_qlike: float
    stress_corr_frob: float
    gmv_realized_vol: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            "model": self.model_name,
            "qlike": self.qlike,
            "frob_cov": self.frob_cov,
            "frob_corr": self.frob_corr,
            "stress_vol_qlike": self.stress_vol_qlike,
            "stress_corr_frob": self.stress_corr_frob,
            "gmv_realized_vol": self.gmv_realized_vol,
        }


def evaluate_forecasts(
    model_name: str,
    pred_cov: np.ndarray,
    true_cov: np.ndarray,
    eps: float = 1e-8,
) -> EvaluationReport:
    """Evaluate forecasted covariance matrices against realized targets."""
    pred = pred_cov.astype(np.float64)
    true = true_cov.astype(np.float64)

    qlike_steps = qlike_loss_per_step(pred, true, eps=eps)
    frob_cov_steps = np.linalg.norm(pred - true, ord="fro", axis=(-2, -1))

    pred_corr = cov_to_corr(pred)
    true_corr = cov_to_corr(true)
    frob_corr_steps = np.linalg.norm(pred_corr - true_corr, ord="fro", axis=(-2, -1))

    # Top-10% high-volatility stress periods (by realized market trace)
    mkt_var = np.trace(true, axis1=-2, axis2=-1)
    vol_thresh = np.quantile(mkt_var, 0.90)
    vol_mask = mkt_var >= vol_thresh
    stress_vol_qlike = float(np.mean(qlike_steps[vol_mask]))

    # Top-10% correlation-breakdown periods (by step-to-step correlation jump)
    if len(true_corr) > 1:
        corr_jump = np.linalg.norm(true_corr[1:] - true_corr[:-1], ord="fro", axis=(-2, -1))
        jump_thresh = np.quantile(corr_jump, 0.90)
        jump_mask = corr_jump >= jump_thresh
        stress_corr_frob = float(np.mean(frob_corr_steps[1:][jump_mask]))
    else:
        stress_corr_frob = float(np.mean(frob_corr_steps))

    # Realized GMV portfolio volatility: sqrt(mean(w_t^T Sigma_t w_t))
    w = gmv_weights(pred, eps=eps)
    gmv_var = np.einsum("ti,tij,tj->t", w, true, w)
    gmv_realized_vol = float(np.sqrt(np.maximum(np.mean(gmv_var), 0.0)))

    return EvaluationReport(
        model_name=model_name,
        qlike=float(np.mean(qlike_steps)),
        frob_cov=float(np.mean(frob_cov_steps)),
        frob_corr=float(np.mean(frob_corr_steps)),
        stress_vol_qlike=stress_vol_qlike,
        stress_corr_frob=stress_corr_frob,
        gmv_realized_vol=gmv_realized_vol,
    )


def forecast_rolling(
    covariances: np.ndarray,
    window: int = 20,
    eps: float = 1e-8,
) -> np.ndarray:
    """Strictly causal rolling-window mean of past realized covariances.

    preds[t] forecasts covariances[t] using covariances[max(0, t - window) : t].
    """
    t_len, n, _ = covariances.shape
    preds = np.zeros((t_len, n, n), dtype=np.float64)
    preds[0] = np.eye(n, dtype=np.float64) * eps

    cumsum = np.zeros((t_len + 1, n, n), dtype=np.float64)
    cumsum[1:] = np.cumsum(covariances.astype(np.float64), axis=0)

    for t in range(1, t_len):
        start = max(0, t - window)
        preds[t] = (cumsum[t] - cumsum[start]) / float(t - start)

    return ensure_spd(preds, eps=eps).astype(np.float32)


def forecast_ewma(
    covariances: np.ndarray,
    decay: float = 0.94,
    eps: float = 1e-8,
) -> np.ndarray:
    """Strictly causal RiskMetrics EWMA on realized covariance matrices.

    preds[t] = decay * preds[t-1] + (1 - decay) * covariances[t-1].
    """
    if not (0.0 < decay < 1.0):
        raise ValueError(f"EWMA decay must be in (0, 1), got {decay}")

    t_len, n, _ = covariances.shape
    cov64 = covariances.astype(np.float64)
    preds = np.zeros((t_len, n, n), dtype=np.float64)
    preds[0] = cov64[0]
    preds[1] = cov64[0]

    for t in range(2, t_len):
        preds[t] = decay * preds[t - 1] + (1.0 - decay) * cov64[t - 1]

    return ensure_spd(preds, eps=eps).astype(np.float32)


def forecast_ledoit_wolf(
    returns: np.ndarray,
    window: int = 60,
    eps: float = 1e-8,
) -> np.ndarray:
    """Strictly causal rolling Ledoit-Wolf shrinkage covariance estimator on block returns.

    preds[t] fits LedoitWolf on returns[max(0, t - window) : t].
    """
    t_len, n = returns.shape
    ret64 = returns.astype(np.float64)
    preds = np.zeros((t_len, n, n), dtype=np.float64)
    eye = np.eye(n, dtype=np.float64)
    preds[0] = eye * eps

    lw = LedoitWolf(assume_centered=True)
    for t in range(1, t_len):
        start = max(0, t - window)
        win_ret = ret64[start:t]
        if win_ret.shape[0] < 3:
            preds[t] = (win_ret.T @ win_ret) / max(win_ret.shape[0], 1) + eye * eps
        else:
            lw.fit(win_ret)
            preds[t] = lw.covariance_

    return ensure_spd(preds, eps=eps).astype(np.float32)


def _filter_garch11(
    returns_1d: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    init_var: float,
    eps: float = 1e-10,
) -> np.ndarray:
    """Causally filter conditional variances h_t = omega + alpha * r_{t-1}^2 + beta * h_{t-1}."""
    t_len = len(returns_1d)
    h = np.empty(t_len, dtype=np.float64)
    h[0] = max(init_var, eps)
    for t in range(1, t_len):
        h[t] = max(omega + alpha * (returns_1d[t - 1] ** 2) + beta * h[t - 1], eps)
    return h


def _dcc_nll(params: np.ndarray, z_train: np.ndarray, q_bar: np.ndarray) -> float:
    """Gaussian quasi-negative log-likelihood for Engle (2002) DCC(1,1) on standardized residuals."""
    a, b = float(params[0]), float(params[1])
    if a < 0.0 or b < 0.0 or (a + b) >= 0.999:
        return 1e12

    t_len, n = z_train.shape
    q = q_bar.copy()
    eye = np.eye(n, dtype=np.float64)
    total_nll = 0.0

    for t in range(1, t_len):
        z_prev = z_train[t - 1]
        q = (1.0 - a - b) * q_bar + a * np.outer(z_prev, z_prev) + b * q
        d = np.sqrt(np.maximum(np.diag(q), 1e-8))
        r_mat = q / np.outer(d, d)
        r_mat = 0.5 * (r_mat + r_mat.T) + 1e-6 * eye

        sign, logdet = np.linalg.slogdet(r_mat)
        if sign <= 0:
            return 1e12
        z_t = z_train[t]
        quad = float(z_t @ np.linalg.solve(r_mat, z_t))
        total_nll += 0.5 * (logdet + quad)

    return total_nll / max(t_len - 1, 1)


def forecast_dcc_garch(
    returns: np.ndarray,
    train_end: int,
    eps: float = 1e-8,
) -> np.ndarray:
    """Strictly causal two-step Engle (2002) DCC-GARCH(1,1) covariance forecaster.

    All parameters (univariate GARCH(1,1) + unconditional Q_bar + DCC (a, b)) are estimated
    strictly on returns[:train_end], then filtered causally across the full series.
    """
    t_len, n = returns.shape
    ret64 = returns.astype(np.float64)
    # Scale returns by 100 for numerical stability in arch GARCH MLE
    scale = 100.0
    ret_scaled = ret64 * scale

    cond_var = np.zeros((t_len, n), dtype=np.float64)
    for i in range(n):
        r_train = ret_scaled[:train_end, i]
        init_var = float(np.var(r_train)) if np.var(r_train) > 1e-8 else 1.0
        try:
            am = arch_model(r_train, mean="Zero", vol="Garch", p=1, q=1, rescale=False)
            res = am.fit(disp="off", show_warning=False)
            omega = float(res.params["omega"])
            alpha = float(res.params["alpha[1]"])
            beta = float(res.params["beta[1]"])
            if alpha + beta >= 0.999 or omega <= 0.0:
                raise ValueError("Non-stationary GARCH fit")
        except Exception:
            # Safe RiskMetrics-like fallback if an asset's optimizer fails to converge
            omega = 0.02 * init_var
            alpha = 0.06
            beta = 0.92

        h_scaled = _filter_garch11(ret_scaled[:, i], omega, alpha, beta, init_var)
        cond_var[:, i] = h_scaled / (scale**2)

    cond_std = np.sqrt(np.maximum(cond_var, eps))
    z = ret64 / cond_std
    z_train = z[:train_end]
    q_bar = (z_train.T @ z_train) / max(train_end, 1)
    q_bar = 0.5 * (q_bar + q_bar.T) + 1e-6 * np.eye(n)

    opt = minimize(
        _dcc_nll,
        x0=np.array([0.03, 0.94], dtype=np.float64),
        args=(z_train, q_bar),
        method="Nelder-Mead",
        options={"maxiter": 200, "xatol": 1e-4, "fatol": 1e-4},
    )
    a_hat, b_hat = float(opt.x[0]), float(opt.x[1])
    if a_hat < 0.0 or b_hat < 0.0 or (a_hat + b_hat) >= 0.999:
        a_hat, b_hat = 0.03, 0.94

    # Causal forward filter for Q_t, R_t, and Sigma_t = D_t R_t D_t
    preds = np.zeros((t_len, n, n), dtype=np.float64)
    q = q_bar.copy()
    eye = np.eye(n, dtype=np.float64)

    for t in range(t_len):
        if t > 0:
            z_prev = z[t - 1]
            q = (1.0 - a_hat - b_hat) * q_bar + a_hat * np.outer(z_prev, z_prev) + b_hat * q
        d = np.sqrt(np.maximum(np.diag(q), 1e-8))
        r_mat = q / np.outer(d, d)
        r_mat = 0.5 * (r_mat + r_mat.T) + 1e-6 * eye
        d_vol = cond_std[t]
        preds[t] = (d_vol[:, None] * r_mat) * d_vol[None, :]

    return ensure_spd(preds, eps=eps).astype(np.float32)


def format_markdown_table(reports: list[EvaluationReport]) -> str:
    """Format a list of EvaluationReports as a GitHub-flavored Markdown table."""
    header = (
        "| Model | QLIKE ↓ | Frob (Cov) ↓ | Frob (Corr) ↓ | "
        "Top-10% Vol QLIKE ↓ | Top-10% Corr-Jump Frob ↓ | Realized GMV Vol ↓ |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [header, sep]
    for r in reports:
        rows.append(
            f"| {r.model_name} | {r.qlike:.4f} | {r.frob_cov:.6f} | {r.frob_corr:.4f} | "
            f"{r.stress_vol_qlike:.4f} | {r.stress_corr_frob:.4f} | {r.gmv_realized_vol:.6f} |"
        )
    return "\n".join(rows)
