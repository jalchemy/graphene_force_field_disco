"""NES-DiffTRe vs. SimFree-Eq potential discovery modules (Phases 6-9)."""

from gffd.nes_difftre.prior_replay import (
    build_prior_replay_dataset,
    compute_prior_replay_loss,
    compute_property_retention_report,
)
from gffd.nes_difftre.residual_potential import (
    N_RESIDUAL_PARAMS,
    PARAM_GROUPS,
    PARAM_NAMES,
    ErhartAlbeResidualParams,
    build_padded_neighbor_list,
    compute_ea_residual_basis_energies_nbr,
    compute_ea_residual_energy,
    compute_ea_residual_energy_nbr,
    compute_erhart_albe_energy_nbr,
    extract_effective_curves,
)
from gffd.nes_difftre.subvolumes import (
    build_stem_subvolume_bank,
    generate_manybody_twin_dataset,
)

__all__ = [
    "N_RESIDUAL_PARAMS",
    "PARAM_GROUPS",
    "PARAM_NAMES",
    "ErhartAlbeResidualParams",
    "build_padded_neighbor_list",
    "build_prior_replay_dataset",
    "build_stem_subvolume_bank",
    "compute_ea_residual_basis_energies_nbr",
    "compute_ea_residual_energy",
    "compute_ea_residual_energy_nbr",
    "compute_erhart_albe_energy_nbr",
    "compute_prior_replay_loss",
    "compute_property_retention_report",
    "extract_effective_curves",
    "generate_manybody_twin_dataset",
]
