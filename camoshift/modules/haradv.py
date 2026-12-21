from __future__ import annotations

import torch


def compute_haradv_loss(
    *,
    scm_attack: torch.Tensor,
    osdm_attack: torch.Tensor,
    scm_cost: torch.Tensor,
    osdm_cost: torch.Tensor,
    loss_cfg: dict,
    use_osdm: bool = True,
    use_haradv: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    omega_s = float(loss_cfg.get("omega_s", 1.0))
    omega_o = float(loss_cfg.get("omega_o", 1.0))
    rho_s = float(loss_cfg.get("rho_s", 1.0))
    rho_o = float(loss_cfg.get("rho_o", 1.0))
    lambda_h = float(loss_cfg.get("lambda_h", 0.05))
    t_att = float(loss_cfg.get("T_att", 2.0))
    t_cost = float(loss_cfg.get("T_cost", 20.0))

    attack_loss = omega_s * scm_attack + (omega_o * osdm_attack if use_osdm else 0.0)
    cost_loss = rho_s * scm_cost + (rho_o * osdm_cost if use_osdm else 0.0)

    if use_haradv:
        if t_att <= 0 or t_cost <= 0:
            raise ValueError("HarAdv temperatures must be positive")
        beta_att = torch.exp(-cost_loss.detach() / t_cost)
        beta_cost = torch.exp(-attack_loss.detach() / t_att)
        total_loss = (1.0 + beta_att) * attack_loss + lambda_h * (1.0 + beta_cost) * cost_loss
    else:
        beta_att = attack_loss.new_zeros(())
        beta_cost = cost_loss.new_zeros(())
        total_loss = attack_loss + lambda_h * cost_loss

    return total_loss, {
        "total_loss": total_loss,
        "attack_loss": attack_loss,
        "cost_loss": cost_loss,
        "beta_att": beta_att,
        "beta_cost": beta_cost,
    }
