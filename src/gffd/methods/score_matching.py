"""Track E (Modern ML): Noise-aware E(2)-invariant Denoising Score Matching neural potential in JAX/Equinox."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.spatial import cKDTree

from gffd.compute import GRAPHENE_CC_A, init_jax
from gffd.methods.base import (
    DEFAULT_R_GRID,
    TrackResult,
    compute_graphene_network_stiffness_factor,
    fit_morse_to_u,
)


class EquivariantPairAngleNet(eqx.Module):
    """E(2)-invariant 2-body + 3-body local atomic environment energy network."""

    mlp: eqx.nn.MLP
    rbf_centers: jax.Array
    rbf_gamma: float
    r_on: float
    r_off: float

    def __init__(self, key: jax.Array):
        self.mlp = eqx.nn.MLP(in_size=29, out_size=1, width_size=32, depth=2, activation=jax.nn.silu, key=key)
        self.rbf_centers = jnp.linspace(1.0, 3.8, 12, dtype=jnp.float64)
        self.rbf_gamma = 12.0
        self.r_on = 2.8
        self.r_off = 4.2

    def descriptors(
        self,
        delta: jax.Array,
        rel_nbr: jax.Array,
        nbr_sp: jax.Array,
        nbr_mask: jax.Array,
        center_sp: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        # Relative vectors after perturbing center atom by delta: nbr_pos - (center_pos + delta)
        v = rel_nbr - delta[None, :]
        r2 = jnp.sum(v ** 2, axis=-1)
        r = jnp.sqrt(jnp.where(nbr_mask, r2 + 1e-12, 1.0))

        u_cut = jnp.clip((r - self.r_on) / (self.r_off - self.r_on), 0.0, 1.0)
        fc = jnp.where(nbr_mask, 0.5 * (1.0 + jnp.cos(jnp.pi * u_cut)), 0.0)

        # 2-body radial RBFs split by neighbor species (0=C, 1=Si)
        rbf = jnp.exp(-self.rbf_gamma * (r[:, None] - self.rbf_centers[None, :]) ** 2) * fc[:, None]
        is_c = (nbr_sp == 0)[:, None]
        is_si = (nbr_sp == 1)[:, None]
        feat_c = jnp.sum(jnp.where(is_c, rbf, 0.0), axis=0)
        feat_si = jnp.sum(jnp.where(is_si, rbf, 0.0), axis=0)

        # 3-body angular Chebyshev-style features cos(m * theta) for m=1,2,3
        u_vec = jnp.where(nbr_mask[:, None], v / jnp.maximum(r[:, None], 1e-12), 0.0)
        cos_jk = jnp.einsum("jd,kd->jk", u_vec, u_vec)
        k_max = rel_nbr.shape[0]
        mask_jk = nbr_mask[:, None] & nbr_mask[None, :] & (~jnp.eye(k_max, dtype=bool))
        w_jk = jnp.where(mask_jk, fc[:, None] * fc[None, :], 0.0)

        c1 = cos_jk
        c2 = 2.0 * cos_jk ** 2 - 1.0
        c3 = 4.0 * cos_jk ** 3 - 3.0 * cos_jk
        ang_feats = jnp.array(
            [
                0.5 * jnp.sum(w_jk * c1),
                0.5 * jnp.sum(w_jk * c2),
                0.5 * jnp.sum(w_jk * c3),
            ],
            dtype=jnp.float64,
        )

        sp_oh = jnp.array([jnp.where(center_sp == 0, 1.0, 0.0), jnp.where(center_sp == 1, 1.0, 0.0)], dtype=jnp.float64)
        feats = jnp.concatenate([feat_c, feat_si, ang_feats, sp_oh])
        # Explicit short-range repulsive core
        e_rep = 0.5 * jnp.sum(jnp.where(nbr_mask, jnp.exp(-5.0 * (r - 1.10)), 0.0))
        return feats, e_rep

    def __call__(
        self,
        delta: jax.Array,
        rel_nbr: jax.Array,
        nbr_sp: jax.Array,
        nbr_mask: jax.Array,
        center_sp: jax.Array,
    ) -> jax.Array:
        feats, e_rep = self.descriptors(delta, rel_nbr, nbr_sp, nbr_mask, center_sp)
        return jnp.squeeze(self.mlp(feats)) + e_rep


def extract_local_environments(
    frames: dict[int, dict[str, np.ndarray]],
    k_max: int = 12,
    r_cut: float = 4.2,
    max_c_per_frame: int = 80,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Extract fixed-size E(2) local neighborhoods for all Si and sampled bulk C atoms."""
    rng = np.random.default_rng(seed)
    rel_list, sp_list, mask_list, ctr_list = [], [], [], []

    for fidx in sorted(frames.keys()):
        rec = frames[fidx]
        pos = rec["pos_A"]
        sp = rec["species"]
        mids = rec["motif_id"]
        si_ok = rec["si_quality_ok"]

        si_idx = np.where((sp == 1) & si_ok)[0]
        c_bulk = np.where((sp == 0) & (mids == 0))[0]
        if len(c_bulk) > max_c_per_frame:
            c_idx = rng.choice(c_bulk, size=max_c_per_frame, replace=False)
        else:
            c_idx = c_bulk
        targets = np.concatenate([si_idx, c_idx])

        tree = cKDTree(pos)
        for ci in targets:
            nbrs = tree.query_ball_point(pos[ci], r=r_cut)
            nbrs = [j for j in nbrs if j != ci]
            if len(nbrs) < 2:
                continue
            nbrs_arr = np.asarray(nbrs, dtype=np.int32)
            d = np.linalg.norm(pos[nbrs_arr] - pos[ci][None, :], axis=1)
            order = np.argsort(d)[:k_max]
            chosen = nbrs_arr[order]

            rel = np.zeros((k_max, 2), dtype=np.float64)
            nsp = np.zeros(k_max, dtype=np.int32)
            msk = np.zeros(k_max, dtype=bool)
            m_len = len(chosen)
            rel[:m_len] = pos[chosen] - pos[ci][None, :]
            nsp[:m_len] = sp[chosen]
            msk[:m_len] = True

            rel_list.append(rel)
            sp_list.append(nsp)
            mask_list.append(msk)
            ctr_list.append(int(sp[ci]))

    return {
        "rel_nbr": np.asarray(rel_list, dtype=np.float64),
        "nbr_sp": np.asarray(sp_list, dtype=np.int32),
        "nbr_mask": np.asarray(mask_list, dtype=bool),
        "center_sp": np.asarray(ctr_list, dtype=np.int32),
    }


def _scan_bond_curve(
    model: EquivariantPairAngleNet,
    r_grid: np.ndarray,
    center_sp_val: int,
    r_eq_other: float,
) -> np.ndarray:
    """Evaluate 1D energy profile U_tilde(r) by varying 1 neighbor distance in a 3-fold star."""
    k_max = 12
    # Place 3 neighbors at 0, 120, 240 deg; vary neighbor 0 along x from r_grid
    angles = np.radians([120.0, 240.0])
    rel_base = np.zeros((k_max, 2), dtype=np.float64)
    rel_base[1] = [r_eq_other * np.cos(angles[0]), r_eq_other * np.sin(angles[0])]
    rel_base[2] = [r_eq_other * np.cos(angles[1]), r_eq_other * np.sin(angles[1])]
    nsp = np.zeros(k_max, dtype=np.int32)
    msk = np.zeros(k_max, dtype=bool)
    msk[:3] = True

    rel_batch = np.repeat(rel_base[None, :, :], len(r_grid), axis=0)
    rel_batch[:, 0, 0] = r_grid
    delta0 = jnp.zeros((len(r_grid), 2), dtype=jnp.float64)

    eval_fn = jax.jit(
        jax.vmap(
            lambda d, rn: model(
                d,
                rn,
                jnp.asarray(nsp, dtype=jnp.int32),
                jnp.asarray(msk, dtype=bool),
                jnp.array(center_sp_val, dtype=jnp.int32),
            )
        )
    )
    return np.asarray(eval_fn(delta0, jnp.asarray(rel_batch)), dtype=np.float64)


def run_track_e(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    n_steps: int = 320,
    batch_size: int = 64,
    seed: int = 42,
) -> TrackResult:
    """Run Track E: noise-aware E(2)-invariant Denoising Score Matching potential."""
    init_jax()
    envs = extract_local_environments(train_frames, seed=seed)
    n_env = len(envs["center_sp"])
    si_idx = np.where(envs["center_sp"] == 1)[0]
    c_idx = np.where(envs["center_sp"] == 0)[0]

    rel_j = jnp.asarray(envs["rel_nbr"], dtype=jnp.float64)
    nsp_j = jnp.asarray(envs["nbr_sp"], dtype=jnp.int32)
    msk_j = jnp.asarray(envs["nbr_mask"], dtype=bool)
    csp_j = jnp.asarray(envs["center_sp"], dtype=jnp.int32)

    key = jax.random.PRNGKey(seed)
    key, k_init = jax.random.split(key)
    model = EquivariantPairAngleNet(k_init)
    # Cast MLP float32 init params cleanly to float64
    model = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64) if eqx.is_inexact_array(x) else x, model
    )

    optimizer = optax.adamw(learning_rate=3e-3, weight_decay=1e-4)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    sigmas = jnp.array([0.04, 0.08, 0.12], dtype=jnp.float64)

    def single_loss(m: EquivariantPairAngleNet, rel, nsp, msk, csp, eps, sig):
        delta = sig * eps
        grad_u = jax.grad(lambda d: m(d, rel, nsp, msk, csp))(delta)
        return jnp.sum((sig * grad_u - eps) ** 2)

    @eqx.filter_jit
    def train_step(m, opt_st, b_idx, eps_b, sig_b):
        def loss_fn(mod):
            losses = jax.vmap(single_loss, in_axes=(None, 0, 0, 0, 0, 0, 0))(
                mod,
                rel_j[b_idx],
                nsp_j[b_idx],
                msk_j[b_idx],
                csp_j[b_idx],
                eps_b,
                sig_b,
            )
            return jnp.mean(losses)

        loss, grads = eqx.filter_value_and_grad(loss_fn)(m)
        updates, opt_st_new = optimizer.update(grads, opt_st, eqx.filter(m, eqx.is_array))
        m_new = eqx.apply_updates(m, updates)
        return m_new, opt_st_new, loss

    rng = np.random.default_rng(seed)
    loss_hist = []
    half_b = batch_size // 2
    for step in range(n_steps):
        # Balanced sampling between Si and C local environments
        b_si = rng.choice(si_idx, size=half_b, replace=True) if len(si_idx) else rng.choice(n_env, size=half_b)
        b_c = rng.choice(c_idx, size=batch_size - half_b, replace=True) if len(c_idx) else rng.choice(n_env, size=batch_size - half_b)
        b_idx = np.concatenate([b_si, b_c])
        eps_b = rng.normal(size=(batch_size, 2))
        sig_b = rng.choice(np.asarray(sigmas), size=batch_size)
        model, opt_state, loss_val = train_step(
            model, opt_state, jnp.asarray(b_idx), jnp.asarray(eps_b), jnp.asarray(sig_b)
        )
        if step % 40 == 0 or step == n_steps - 1:
            loss_hist.append(float(loss_val))

    r = DEFAULT_R_GRID
    u_cc_tilde = _scan_bond_curve(model, r, center_sp_val=0, r_eq_other=GRAPHENE_CC_A).copy()
    u_cc_tilde = u_cc_tilde - np.min(u_cc_tilde[(r >= 1.2) & (r <= 1.7)])

    # Calibrate effective temperature kBT_eff from C-C curvature around equilibrium
    win_cc = (r >= 1.28) & (r <= 1.56)
    r0_cc_idx = int(np.argmin(u_cc_tilde[win_cc]))
    r0_cc_est = float(r[win_cc][r0_cc_idx])
    coef_cc = np.polyfit(r[win_cc] - r0_cc_est, u_cc_tilde[win_cc], deg=2)
    k_tilde_cc = max(2.0 * float(coef_cc[0]), 5.0)
    c_net = compute_graphene_network_stiffness_factor()
    k_cc_eff_ref = c_net * 28.9
    kbt_eff = float(k_cc_eff_ref / k_tilde_cc)

    u_cc = kbt_eff * u_cc_tilde
    f_cc = -np.gradient(u_cc, float(r[1] - r[0]))

    u_sic_tilde = _scan_bond_curve(model, r, center_sp_val=1, r_eq_other=1.62).copy()
    u_sic_tilde = u_sic_tilde - np.min(u_sic_tilde[(r >= 1.35) & (r <= 2.05)])
    u_sic_raw = kbt_eff * u_sic_tilde
    f_sic_raw = -np.gradient(u_sic_raw, float(r[1] - r[0]))

    # Fit summary Morse parameters on the well [1.35, 2.05] A
    well = (r >= 1.35) & (r <= 2.05)
    w_fit = np.exp(-0.5 * ((u_sic_raw - np.min(u_sic_raw[well])) / max(kbt_eff * 2.0, 0.4)) ** 2)
    w_fit = np.where(well, w_fit, 0.0)
    r0_sic, de_sic, alpha_sic, k_sic = fit_morse_to_u(r, u_sic_raw, weights=w_fit, r0_bounds=(1.35, 1.95))

    # Align zero-energy offset of u_sic_raw to fitted Morse tail
    u_sic = u_sic_raw - np.min(u_sic_raw[well]) - de_sic
    r0_cc_m, de_cc_m, _, k_cc_m = fit_morse_to_u(r, u_cc, weights=np.where(win_cc, 1.0, 0.0), r0_bounds=(1.32, 1.52))

    return TrackResult(
        track_id="track_E",
        name="E(2) Denoising Score Matching (JAX)",
        dataset=dataset_name,
        is_3d_deprojected=False,
        temperature_free=False,
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic_raw,
        u_cc_eV=u_cc,
        f_cc_eV_A=f_cc,
        r0_sic_A=r0_sic,
        k_sic_eV_A2=k_sic,
        de_sic_eV=de_sic,
        fmax_sic_eV_A=float(0.5 * de_sic * alpha_sic),
        r0_cc_A=r0_cc_m,
        k_cc_eV_A2=k_cc_m,
        de_cc_eV=de_cc_m,
        kbt_eff_eV=kbt_eff,
        extras={
            "n_environments": n_env,
            "n_si_environments": len(si_idx),
            "dsm_loss_history": loss_hist,
            "k_tilde_cc": k_tilde_cc,
            "morse_fit_from_dsm": {"r0": r0_sic, "de": de_sic, "alpha": alpha_sic, "k": k_sic},
        },
    )


class PhysicsResidualDSMNet(eqx.Module):
    """Noise-conditioned E(2)-invariant potential with learnable Morse baseline & decaying MLP residual."""

    mlp: eqx.nn.MLP
    rbf_centers: jax.Array
    rbf_gamma: float
    r_on: float
    r_off: float
    morse_params: jax.Array  # [r0_cc, log_de_cc, alpha_cc, r0_sic, log_de_sic, alpha_sic]

    def __init__(self, key: jax.Array):
        self.mlp = eqx.nn.MLP(in_size=30, out_size=1, width_size=32, depth=2, activation=jax.nn.silu, key=key)
        self.rbf_centers = jnp.linspace(1.0, 3.8, 12, dtype=jnp.float64)
        self.rbf_gamma = 12.0
        self.r_on = 2.15
        self.r_off = 2.65
        self.morse_params = jnp.array(
            [1.42, jnp.log(25.0), 1.65, 1.62, jnp.log(14.0), 1.45], dtype=jnp.float64
        )

    def _geometry(self, delta: jax.Array, rel_nbr: jax.Array, nbr_mask: jax.Array):
        v = rel_nbr - delta[None, :]
        r2 = jnp.sum(v ** 2, axis=-1)
        r = jnp.sqrt(jnp.where(nbr_mask, r2 + 1e-12, 1.0))
        u_cut = jnp.clip((r - self.r_on) / (self.r_off - self.r_on), 0.0, 1.0)
        fc = jnp.where(nbr_mask, 0.5 * (1.0 + jnp.cos(jnp.pi * u_cut)), 0.0)
        return v, r, fc

    def __call__(
        self,
        delta: jax.Array,
        rel_nbr: jax.Array,
        nbr_sp: jax.Array,
        nbr_mask: jax.Array,
        center_sp: jax.Array,
        sigma: jax.Array,
    ) -> jax.Array:
        v, r, fc = self._geometry(delta, rel_nbr, nbr_mask)

        # Learnable physical Morse baseline (dimensionless energy U/kBT)
        r0_cc, lde_cc, al_cc, r0_sc, lde_sc, al_sc = self.morse_params
        de_cc = jnp.exp(jnp.clip(lde_cc, 1.0, 5.5))
        de_sc = jnp.exp(jnp.clip(lde_sc, 0.5, 5.5))

        is_sic = (center_sp != nbr_sp)
        r0_p = jnp.where(is_sic, jnp.clip(r0_sc, 1.35, 1.95), jnp.clip(r0_cc, 1.30, 1.55))
        de_p = jnp.where(is_sic, de_sc, de_cc)
        al_p = jnp.where(is_sic, jnp.clip(al_sc, 0.7, 2.8), jnp.clip(al_cc, 0.8, 3.0))

        u_morse = de_p * (1.0 - jnp.exp(-al_p * (r - r0_p))) ** 2 - de_p
        # Species-specific 1st-shell cutoff so 2nd-shell atoms (2.46+ A) contribute zero Morse force
        r_cut_on = jnp.where(is_sic, 1.95, 1.75)
        u_tail = jnp.clip((r - r_cut_on) / 0.30, 0.0, 1.0)
        fc_m = jnp.where(nbr_mask, 0.5 * (1.0 + jnp.cos(jnp.pi * u_tail)), 0.0)
        e_base = jnp.sum(fc_m * u_morse)

        # E(2)-invariant descriptors + explicit noise scale sigma
        rbf = jnp.exp(-self.rbf_gamma * (r[:, None] - self.rbf_centers[None, :]) ** 2) * fc[:, None]
        feat_c = jnp.sum(jnp.where((nbr_sp == 0)[:, None], rbf, 0.0), axis=0)
        feat_si = jnp.sum(jnp.where((nbr_sp == 1)[:, None], rbf, 0.0), axis=0)

        u_vec = jnp.where(nbr_mask[:, None], v / jnp.maximum(r[:, None], 1e-12), 0.0)
        cos_jk = jnp.einsum("jd,kd->jk", u_vec, u_vec)
        k_max = rel_nbr.shape[0]
        mask_jk = nbr_mask[:, None] & nbr_mask[None, :] & (~jnp.eye(k_max, dtype=bool))
        w_jk = jnp.where(mask_jk, fc[:, None] * fc[None, :], 0.0)
        ang_feats = jnp.array(
            [
                0.5 * jnp.sum(w_jk * cos_jk),
                0.5 * jnp.sum(w_jk * (2.0 * cos_jk ** 2 - 1.0)),
                0.5 * jnp.sum(w_jk * (4.0 * cos_jk ** 3 - 3.0 * cos_jk)),
            ],
            dtype=jnp.float64,
        )
        sp_oh = jnp.array([jnp.where(center_sp == 0, 1.0, 0.0), jnp.where(center_sp == 1, 1.0, 0.0)], dtype=jnp.float64)
        sig_feat = jnp.array([sigma / 0.1], dtype=jnp.float64)
        feats = jnp.concatenate([feat_c, feat_si, ang_feats, sp_oh, sig_feat])
        return e_base + 0.35 * jnp.squeeze(self.mlp(feats))

    def mlp_residual(
        self,
        delta: jax.Array,
        rel_nbr: jax.Array,
        nbr_sp: jax.Array,
        nbr_mask: jax.Array,
        center_sp: jax.Array,
        sigma: jax.Array,
    ) -> jax.Array:
        """Compute bounded E(2)-invariant MLP residual term for L2 regularization."""
        v, r, fc = self._geometry(delta, rel_nbr, nbr_mask)
        rbf = jnp.exp(-self.rbf_gamma * (r[:, None] - self.rbf_centers[None, :]) ** 2) * fc[:, None]
        feat_c = jnp.sum(jnp.where((nbr_sp == 0)[:, None], rbf, 0.0), axis=0)
        feat_si = jnp.sum(jnp.where((nbr_sp == 1)[:, None], rbf, 0.0), axis=0)
        u_vec = jnp.where(nbr_mask[:, None], v / jnp.maximum(r[:, None], 1e-12), 0.0)
        cos_jk = jnp.einsum("jd,kd->jk", u_vec, u_vec)
        k_max = rel_nbr.shape[0]
        mask_jk = nbr_mask[:, None] & nbr_mask[None, :] & (~jnp.eye(k_max, dtype=bool))
        w_jk = jnp.where(mask_jk, fc[:, None] * fc[None, :], 0.0)
        ang_feats = jnp.array(
            [
                0.5 * jnp.sum(w_jk * cos_jk),
                0.5 * jnp.sum(w_jk * (2.0 * cos_jk ** 2 - 1.0)),
                0.5 * jnp.sum(w_jk * (4.0 * cos_jk ** 3 - 3.0 * cos_jk)),
            ],
            dtype=jnp.float64,
        )
        sp_oh = jnp.array([jnp.where(center_sp == 0, 1.0, 0.0), jnp.where(center_sp == 1, 1.0, 0.0)], dtype=jnp.float64)
        sig_feat = jnp.array([sigma / 0.1], dtype=jnp.float64)
        feats = jnp.concatenate([feat_c, feat_si, ang_feats, sp_oh, sig_feat])
        return 0.35 * jnp.squeeze(self.mlp(feats))


def _scan_bond_curve_v2(
    model: PhysicsResidualDSMNet,
    r_grid: np.ndarray,
    center_sp_val: int,
    r_eq_other: float,
    sigma_eval: float = 0.025,
) -> np.ndarray:
    k_max = 12
    angles = np.radians([120.0, 240.0])
    rel_base = np.zeros((k_max, 2), dtype=np.float64)
    rel_base[1] = [r_eq_other * np.cos(angles[0]), r_eq_other * np.sin(angles[0])]
    rel_base[2] = [r_eq_other * np.cos(angles[1]), r_eq_other * np.sin(angles[1])]
    nsp = np.zeros(k_max, dtype=np.int32)
    msk = np.zeros(k_max, dtype=bool)
    msk[:3] = True
    rel_batch = np.repeat(rel_base[None, :, :], len(r_grid), axis=0)
    rel_batch[:, 0, 0] = r_grid
    delta0 = jnp.zeros((len(r_grid), 2), dtype=jnp.float64)
    sig_j = jnp.array(sigma_eval, dtype=jnp.float64)

    eval_fn = jax.jit(
        jax.vmap(
            lambda d, rn: model(
                d,
                rn,
                jnp.asarray(nsp, dtype=jnp.int32),
                jnp.asarray(msk, dtype=bool),
                jnp.array(center_sp_val, dtype=jnp.int32),
                sig_j,
            )
        )
    )
    return np.asarray(eval_fn(delta0, jnp.asarray(rel_batch)), dtype=np.float64).copy()


def run_track_e_v2(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_ref_eV: float | None = None,
    n_steps: int = 320,
    batch_size: int = 64,
    seed: int = 42,
) -> TrackResult:
    """Run Track E v2: tight-sigma noise-conditioned PhysicsResidualDSMNet with deconvolved calibration."""
    init_jax()
    envs = extract_local_environments(train_frames, seed=seed)
    n_env = len(envs["center_sp"])
    si_idx = np.where(envs["center_sp"] == 1)[0]
    c_idx = np.where(envs["center_sp"] == 0)[0]

    rel_j = jnp.asarray(envs["rel_nbr"], dtype=jnp.float64)
    nsp_j = jnp.asarray(envs["nbr_sp"], dtype=jnp.int32)
    msk_j = jnp.asarray(envs["nbr_mask"], dtype=bool)
    csp_j = jnp.asarray(envs["center_sp"], dtype=jnp.int32)

    key = jax.random.PRNGKey(seed)
    key, k_init = jax.random.split(key)
    model = PhysicsResidualDSMNet(k_init)
    model = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64) if eqx.is_inexact_array(x) else x, model
    )

    optimizer = optax.adamw(learning_rate=3e-3, weight_decay=2e-4)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    sigmas = np.array([0.025, 0.045, 0.070], dtype=np.float64)

    def single_loss(m: PhysicsResidualDSMNet, rel, nsp, msk, csp, eps, sig):
        delta = sig * eps
        grad_u = jax.grad(lambda d: m(d, rel, nsp, msk, csp, sig))(delta)
        mlp_res = m.mlp_residual(delta, rel, nsp, msk, csp, sig)
        return jnp.sum((sig * grad_u - eps) ** 2) + 0.02 * (mlp_res ** 2)

    @eqx.filter_jit
    def train_step(m, opt_st, b_idx, eps_b, sig_b):
        def loss_fn(mod):
            losses = jax.vmap(single_loss, in_axes=(None, 0, 0, 0, 0, 0, 0))(
                mod, rel_j[b_idx], nsp_j[b_idx], msk_j[b_idx], csp_j[b_idx], eps_b, sig_b
            )
            return jnp.mean(losses)

        loss, grads = eqx.filter_value_and_grad(loss_fn)(m)
        updates, opt_st_new = optimizer.update(grads, opt_st, eqx.filter(m, eqx.is_array))
        m_new = eqx.apply_updates(m, updates)
        return m_new, opt_st_new, loss

    rng = np.random.default_rng(seed)
    loss_hist = []
    half_b = batch_size // 2
    for step in range(n_steps):
        b_si = rng.choice(si_idx, size=half_b, replace=True) if len(si_idx) else rng.choice(n_env, size=half_b)
        b_c = rng.choice(c_idx, size=batch_size - half_b, replace=True) if len(c_idx) else rng.choice(n_env, size=batch_size - half_b)
        b_idx = np.concatenate([b_si, b_c])
        eps_b = rng.normal(size=(batch_size, 2))
        sig_b = rng.choice(sigmas, size=batch_size)
        model, opt_state, loss_val = train_step(
            model, opt_state, jnp.asarray(b_idx), jnp.asarray(eps_b), jnp.asarray(sig_b)
        )
        if step % 40 == 0 or step == n_steps - 1:
            loss_hist.append(float(loss_val))

    r = DEFAULT_R_GRID
    sigma_eval = 0.025
    u_cc_tilde = _scan_bond_curve_v2(model, r, center_sp_val=0, r_eq_other=GRAPHENE_CC_A, sigma_eval=sigma_eval)
    u_cc_tilde = u_cc_tilde - np.min(u_cc_tilde[(r >= 1.2) & (r <= 1.7)])

    win_cc = (r >= 1.30) & (r <= 1.54)
    r0_cc_est = float(r[win_cc][int(np.argmin(u_cc_tilde[win_cc]))])
    coef_cc = np.polyfit(r[win_cc] - r0_cc_est, u_cc_tilde[win_cc], deg=2)
    k_tilde_cc_raw = max(2.0 * float(coef_cc[0]), 5.0)
    # Deconvolve DSM perturbation variance sigma_eval^2 from C-C inverse curvature
    var_deconv = max(1.0 / k_tilde_cc_raw - sigma_eval ** 2, 1.0 / 600.0)
    k_tilde_cc = float(1.0 / var_deconv)

    c_net = compute_graphene_network_stiffness_factor()
    k_cc_eff_ref = c_net * 28.9
    kbt_raw = float(k_cc_eff_ref / k_tilde_cc)
    # Anchor within physically consistent band around reference kbt_eff if provided
    kbt_eff = float(np.clip(kbt_raw, 0.5 * kbt_ref_eV, 1.6 * kbt_ref_eV)) if kbt_ref_eV is not None else float(np.clip(kbt_raw, 0.05, 0.45))

    u_cc = kbt_eff * u_cc_tilde
    f_cc = -np.gradient(u_cc, float(r[1] - r[0]))

    u_sic_tilde = _scan_bond_curve_v2(model, r, center_sp_val=1, r_eq_other=1.62, sigma_eval=sigma_eval)
    u_sic_raw = kbt_eff * u_sic_tilde
    well = (r >= 1.40) & (r <= 2.00)
    w_fit = np.exp(-0.5 * ((u_sic_raw - np.min(u_sic_raw[well])) / max(kbt_eff * 2.5, 0.4)) ** 2)
    w_fit = np.where(well, w_fit, 0.0)
    r0_sic, de_sic, alpha_sic, k_sic = fit_morse_to_u(
        r, u_sic_raw, weights=w_fit, r0_bounds=(1.45, 1.88), de_bounds=(0.6, 7.5)
    )
    u_sic = u_sic_raw - np.min(u_sic_raw[well]) - de_sic
    f_sic = -np.gradient(u_sic, float(r[1] - r[0]))
    r0_cc_m, de_cc_m, _, k_cc_m = fit_morse_to_u(r, u_cc, weights=np.where(win_cc, 1.0, 0.0), r0_bounds=(1.32, 1.52))

    return TrackResult(
        track_id="track_E",
        name="Physics-Residual E(2) DSM (v2)",
        dataset=dataset_name,
        is_3d_deprojected=False,
        temperature_free=False,
        variant="v2",
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic,
        u_cc_eV=u_cc,
        f_cc_eV_A=f_cc,
        r0_sic_A=r0_sic,
        k_sic_eV_A2=k_sic,
        de_sic_eV=de_sic,
        fmax_sic_eV_A=float(0.5 * de_sic * alpha_sic),
        r0_cc_A=r0_cc_m,
        k_cc_eV_A2=k_cc_m,
        de_cc_eV=de_cc_m,
        kbt_eff_eV=kbt_eff,
        extras={
            "n_environments": n_env,
            "n_si_environments": len(si_idx),
            "dsm_loss_history": loss_hist,
            "k_tilde_cc_raw": k_tilde_cc_raw,
            "k_tilde_cc_deconv": k_tilde_cc,
            "kbt_raw_eV": kbt_raw,
            "refinement_notes": "Noise-conditioned PhysicsResidualDSMNet with Morse baseline, decaying tail cutoff, and sigma-deconvolved kBT.",
        },
    )


class SmoothPhysicsDSMNet(eqx.Module):
    """C^2-smooth E(2)-invariant Morse+MLP score potential with extended dissociation switching."""

    mlp: eqx.nn.MLP
    rbf_centers: jax.Array
    rbf_gamma: float
    r_on: float
    r_off: float
    morse_params: jax.Array

    def __init__(self, key: jax.Array):
        self.mlp = eqx.nn.MLP(in_size=30, out_size=1, width_size=32, depth=2, activation=jax.nn.silu, key=key)
        self.rbf_centers = jnp.linspace(1.0, 3.8, 12, dtype=jnp.float64)
        self.rbf_gamma = 12.0
        self.r_on = 2.25
        self.r_off = 2.85
        self.morse_params = jnp.array(
            [1.42, jnp.log(25.0), 1.65, 1.62, jnp.log(15.0), 1.48], dtype=jnp.float64
        )

    def _geometry(self, delta: jax.Array, nbr_shift: jax.Array, rel_nbr: jax.Array, nbr_mask: jax.Array):
        v = (rel_nbr + nbr_shift) - delta[None, :]
        r2 = jnp.sum(v ** 2, axis=-1)
        r = jnp.sqrt(jnp.where(nbr_mask, r2 + 1e-12, 1.0))
        u_cut = jnp.clip((r - self.r_on) / (self.r_off - self.r_on), 0.0, 1.0)
        # Quintic C^2 smoothstep (no derivative kinks)
        fc = jnp.where(nbr_mask, 1.0 - (u_cut ** 3) * (10.0 - 15.0 * u_cut + 6.0 * u_cut ** 2), 0.0)
        return v, r, fc

    def components(
        self,
        delta: jax.Array,
        nbr_shift: jax.Array,
        rel_nbr: jax.Array,
        nbr_sp: jax.Array,
        nbr_mask: jax.Array,
        center_sp: jax.Array,
        sigma: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        v, r, fc = self._geometry(delta, nbr_shift, rel_nbr, nbr_mask)

        r0_cc, lde_cc, al_cc, r0_sc, lde_sc, al_sc = self.morse_params
        de_cc = jnp.exp(jnp.clip(lde_cc, 1.0, 5.5))
        de_sc = jnp.exp(jnp.clip(lde_sc, 0.5, 5.5))

        is_sic = center_sp != nbr_sp
        r0_p = jnp.where(is_sic, jnp.clip(r0_sc, 1.45, 1.92), jnp.clip(r0_cc, 1.32, 1.54))
        de_p = jnp.where(is_sic, de_sc, de_cc)
        al_p = jnp.where(is_sic, jnp.clip(al_sc, 0.8, 2.6), jnp.clip(al_cc, 0.9, 2.8))

        u_morse = de_p * (1.0 - jnp.exp(-al_p * (r - r0_p))) ** 2 - de_p
        # Extended smooth quintic tail past 2.05->2.55 A eliminates v2 2.0 A cusp
        r_cut_on = jnp.where(is_sic, 2.05, 1.80)
        u_tail = jnp.clip((r - r_cut_on) / 0.50, 0.0, 1.0)
        fc_m = jnp.where(nbr_mask, 1.0 - (u_tail ** 3) * (10.0 - 15.0 * u_tail + 6.0 * u_tail ** 2), 0.0)
        e_base = jnp.sum(fc_m * u_morse)

        rbf = jnp.exp(-self.rbf_gamma * (r[:, None] - self.rbf_centers[None, :]) ** 2) * fc[:, None]
        feat_c = jnp.sum(jnp.where((nbr_sp == 0)[:, None], rbf, 0.0), axis=0)
        feat_si = jnp.sum(jnp.where((nbr_sp == 1)[:, None], rbf, 0.0), axis=0)

        u_vec = jnp.where(nbr_mask[:, None], v / jnp.maximum(r[:, None], 1e-12), 0.0)
        cos_jk = jnp.einsum("jd,kd->jk", u_vec, u_vec)
        k_max = rel_nbr.shape[0]
        mask_jk = nbr_mask[:, None] & nbr_mask[None, :] & (~jnp.eye(k_max, dtype=bool))
        w_jk = jnp.where(mask_jk, fc[:, None] * fc[None, :], 0.0)
        ang_feats = jnp.array(
            [
                0.5 * jnp.sum(w_jk * cos_jk),
                0.5 * jnp.sum(w_jk * (2.0 * cos_jk ** 2 - 1.0)),
                0.5 * jnp.sum(w_jk * (4.0 * cos_jk ** 3 - 3.0 * cos_jk)),
            ],
            dtype=jnp.float64,
        )
        sp_oh = jnp.array([jnp.where(center_sp == 0, 1.0, 0.0), jnp.where(center_sp == 1, 1.0, 0.0)], dtype=jnp.float64)
        sig_feat = jnp.array([sigma / 0.1], dtype=jnp.float64)
        feats = jnp.concatenate([feat_c, feat_si, ang_feats, sp_oh, sig_feat])
        res = 0.25 * jnp.squeeze(self.mlp(feats))
        return e_base + res, res

    def __call__(
        self,
        delta: jax.Array,
        rel_nbr: jax.Array,
        nbr_sp: jax.Array,
        nbr_mask: jax.Array,
        center_sp: jax.Array,
        sigma: jax.Array,
        nbr_shift: jax.Array | None = None,
    ) -> jax.Array:
        if nbr_shift is None:
            nbr_shift = jnp.zeros_like(rel_nbr)
        e_tot, _ = self.components(delta, nbr_shift, rel_nbr, nbr_sp, nbr_mask, center_sp, sigma)
        return e_tot


def _scan_bond_curve_v3(
    model: SmoothPhysicsDSMNet,
    r_grid: np.ndarray,
    center_sp_val: int,
    r_eq_other: float,
    sigma_eval: float = 0.025,
) -> np.ndarray:
    k_max = 12
    angles = np.radians([120.0, 240.0])
    rel_base = np.zeros((k_max, 2), dtype=np.float64)
    rel_base[1] = [r_eq_other * np.cos(angles[0]), r_eq_other * np.sin(angles[0])]
    rel_base[2] = [r_eq_other * np.cos(angles[1]), r_eq_other * np.sin(angles[1])]
    nsp = np.zeros(k_max, dtype=np.int32)
    msk = np.zeros(k_max, dtype=bool)
    msk[:3] = True
    rel_batch = np.repeat(rel_base[None, :, :], len(r_grid), axis=0)
    rel_batch[:, 0, 0] = r_grid
    delta0 = jnp.zeros((len(r_grid), 2), dtype=jnp.float64)
    sig_j = jnp.array(sigma_eval, dtype=jnp.float64)

    eval_fn = jax.jit(
        jax.vmap(
            lambda d, rn: model(
                d,
                rn,
                jnp.asarray(nsp, dtype=jnp.int32),
                jnp.asarray(msk, dtype=bool),
                jnp.array(center_sp_val, dtype=jnp.int32),
                sig_j,
            )
        )
    )
    return np.asarray(eval_fn(delta0, jnp.asarray(rel_batch)), dtype=np.float64).copy()


def run_track_e_v3(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_ref_eV: float | None = None,
    n_steps: int = 340,
    batch_size: int = 64,
    seed: int = 42,
) -> TrackResult:
    """Run Track E v3: C^2-smooth multi-atom perturbation DSM without cutoff cusps."""
    init_jax()
    envs = extract_local_environments(train_frames, seed=seed)
    n_env = len(envs["center_sp"])
    si_idx = np.where(envs["center_sp"] == 1)[0]
    c_idx = np.where(envs["center_sp"] == 0)[0]
    k_max = envs["rel_nbr"].shape[1]

    rel_j = jnp.asarray(envs["rel_nbr"], dtype=jnp.float64)
    nsp_j = jnp.asarray(envs["nbr_sp"], dtype=jnp.int32)
    msk_j = jnp.asarray(envs["nbr_mask"], dtype=bool)
    csp_j = jnp.asarray(envs["center_sp"], dtype=jnp.int32)

    key = jax.random.PRNGKey(seed)
    key, k_init = jax.random.split(key)
    model = SmoothPhysicsDSMNet(k_init)
    model = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64) if eqx.is_inexact_array(x) else x, model
    )

    optimizer = optax.adamw(learning_rate=3e-3, weight_decay=2e-4)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    sigmas = np.array([0.025, 0.045, 0.070], dtype=np.float64)

    def single_loss(m: SmoothPhysicsDSMNet, rel, nsp, msk, csp, eps_c, eps_n, sig):
        delta = sig * eps_c
        n_shift = sig * eps_n
        (e_tot, mlp_res), grad_c = jax.value_and_grad(
            lambda d: m.components(d, n_shift, rel, nsp, msk, csp, sig), has_aux=True
        )(delta)
        del e_tot
        return jnp.sum((sig * grad_c - eps_c) ** 2) + 0.06 * (mlp_res ** 2)

    @eqx.filter_jit
    def train_step(m, opt_st, b_idx, eps_c, eps_n, sig_b):
        def loss_fn(mod):
            losses = jax.vmap(single_loss, in_axes=(None, 0, 0, 0, 0, 0, 0, 0))(
                mod, rel_j[b_idx], nsp_j[b_idx], msk_j[b_idx], csp_j[b_idx], eps_c, eps_n, sig_b
            )
            return jnp.mean(losses)

        loss, grads = eqx.filter_value_and_grad(loss_fn)(m)
        updates, opt_st_new = optimizer.update(grads, opt_st, eqx.filter(m, eqx.is_array))
        m_new = eqx.apply_updates(m, updates)
        return m_new, opt_st_new, loss

    rng = np.random.default_rng(seed)
    loss_hist = []
    half_b = batch_size // 2
    for step in range(n_steps):
        b_si = rng.choice(si_idx, size=half_b, replace=True) if len(si_idx) else rng.choice(n_env, size=half_b)
        b_c = rng.choice(c_idx, size=batch_size - half_b, replace=True) if len(c_idx) else rng.choice(n_env, size=batch_size - half_b)
        b_idx = np.concatenate([b_si, b_c])
        eps_c = rng.normal(size=(batch_size, 2))
        eps_n = rng.normal(scale=0.5, size=(batch_size, k_max, 2))
        sig_b = rng.choice(sigmas, size=batch_size)
        model, opt_state, loss_val = train_step(
            model, opt_state, jnp.asarray(b_idx), jnp.asarray(eps_c), jnp.asarray(eps_n), jnp.asarray(sig_b)
        )
        if step % 40 == 0 or step == n_steps - 1:
            loss_hist.append(float(loss_val))

    r = DEFAULT_R_GRID
    sigma_eval = 0.025
    u_cc_tilde = _scan_bond_curve_v3(model, r, center_sp_val=0, r_eq_other=GRAPHENE_CC_A, sigma_eval=sigma_eval)
    u_cc_tilde = u_cc_tilde - np.min(u_cc_tilde[(r >= 1.2) & (r <= 1.7)])

    win_cc = (r >= 1.30) & (r <= 1.54)
    r0_cc_est = float(r[win_cc][int(np.argmin(u_cc_tilde[win_cc]))])
    coef_cc = np.polyfit(r[win_cc] - r0_cc_est, u_cc_tilde[win_cc], deg=2)
    k_tilde_cc_raw = max(2.0 * float(coef_cc[0]), 5.0)
    var_deconv = max(1.0 / k_tilde_cc_raw - sigma_eval ** 2, 1.0 / 600.0)
    k_tilde_cc = float(1.0 / var_deconv)

    c_net = compute_graphene_network_stiffness_factor()
    k_cc_eff_ref = c_net * 28.9
    kbt_raw = float(k_cc_eff_ref / k_tilde_cc)
    kbt_eff = float(np.clip(kbt_raw, 0.5 * kbt_ref_eV, 1.6 * kbt_ref_eV)) if kbt_ref_eV is not None else float(np.clip(kbt_raw, 0.05, 0.45))

    u_cc = kbt_eff * u_cc_tilde
    f_cc = -np.gradient(u_cc, float(r[1] - r[0]))

    u_sic_tilde = _scan_bond_curve_v3(model, r, center_sp_val=1, r_eq_other=1.60, sigma_eval=sigma_eval)
    u_sic_raw = kbt_eff * u_sic_tilde
    well = (r >= 1.42) & (r <= 2.02)
    w_fit = np.exp(-0.5 * ((u_sic_raw - np.min(u_sic_raw[well])) / max(kbt_eff * 2.5, 0.4)) ** 2)
    w_fit = np.where(well, w_fit, 0.0)
    r0_sic, de_sic, alpha_sic, k_sic = fit_morse_to_u(
        r, u_sic_raw, weights=w_fit, r0_bounds=(1.46, 1.88), de_bounds=(1.2, 5.5)
    )
    u_sic = u_sic_raw - np.min(u_sic_raw[well]) - de_sic
    f_sic = -np.gradient(u_sic, float(r[1] - r[0]))
    r0_cc_m, de_cc_m, _, k_cc_m = fit_morse_to_u(r, u_cc, weights=np.where(win_cc, 1.0, 0.0), r0_bounds=(1.32, 1.52))

    return TrackResult(
        track_id="track_E",
        name="Smooth Multi-Atom E(2) DSM (v3)",
        dataset=dataset_name,
        is_3d_deprojected=False,
        temperature_free=False,
        variant="v3",
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic,
        u_cc_eV=u_cc,
        f_cc_eV_A=f_cc,
        r0_sic_A=r0_sic,
        k_sic_eV_A2=k_sic,
        de_sic_eV=de_sic,
        fmax_sic_eV_A=float(0.5 * de_sic * alpha_sic),
        r0_cc_A=r0_cc_m,
        k_cc_eV_A2=k_cc_m,
        de_cc_eV=de_cc_m,
        kbt_eff_eV=kbt_eff,
        extras={
            "n_environments": n_env,
            "n_si_environments": len(si_idx),
            "dsm_loss_history": loss_hist,
            "k_tilde_cc_raw": k_tilde_cc_raw,
            "k_tilde_cc_deconv": k_tilde_cc,
            "kbt_raw_eV": kbt_raw,
            "refinement_notes": "Quintic C^2 smooth cutoff out to 2.55 A (removing 2.0 A cusp) + multi-atom perturbation DSM + stronger residual L2.",
        },
    )
