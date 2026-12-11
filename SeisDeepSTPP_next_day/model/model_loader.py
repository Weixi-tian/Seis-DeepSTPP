import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

class SeisDeepSTPPLoader:
    """Wrap a trained SeisDeepSTPP model for simulation-based forecast inference."""

    def __init__(self, model, config, normalization: dict, device: str):
        """
        Parameters
        ----------
        normalization : dict with training min/max normalization fields.
        """
        self.model      = model
        self.config     = config
        self.normalization = normalization
        self.scale      = np.array(normalization["scale"], dtype=np.float32)
        self.bias       = np.array(normalization["bias"], dtype=np.float32)
        self.device     = device
        self.seq_len    = config.data.seq_len
        self.num_points = config.model.num_points if config.model.ghost_use else 0
        self.magnitude  = config.data.magnitude
        self.mag_use    = config.model.mag_use
        self.temporal_kernel_type = config.model.temporal_kernel_type
        self.spatial_kernel_type  = config.model.spatial_kernel_type
        self.background_type      = config.model.background_type


    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: str = "cpu",
    ) -> "SeisDeepSTPPLoader":
        """Load a Seis-DeepSTPP forecast checkpoint.

        checkpoints include all inference sidecars in the .pt file:
        config, normalization, model_meta, and target_coords. This keeps forecast
        loading independent of external yaml/json/npy files.
        """
        ckpt_path = Path(ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

        config = OmegaConf.create(ckpt["config"])
        meta = ckpt["model_meta"]
        target_coords = ckpt["target_coords"]

        from SeisDeepSTPP_next_event.layers import DeepSTPointProcess

        def as_tensor_or_none(value):
            return torch.tensor(value, dtype=torch.float32)

        model = DeepSTPointProcess(
            config,
            boundary_km=as_tensor_or_none(meta["boundary_km"]),
            temporal_scale=as_tensor_or_none(meta["temporal_scale"]),
            mag_scale=as_tensor_or_none(meta.get("mag_scale")),
            mag_min=meta.get("mag_min"),
            mag_max=meta.get("mag_max"),
            prob_path=config.data.get("kde_path", None),
            sliding_train=None,
            target_coords=target_coords,
        ).to(device) 
        model.load_state_dict(ckpt["model"])  #-> filling weights from checkpoint 
        model.eval()

        logger.info("Loaded Seis-DeepSTPP checkpoint from %s", ckpt_path)

        return cls(model, config, ckpt["normalization"], device)
    
    
    # Calculate MU_AREA: compute the integrated background rate used by lambda_t.
    @torch.no_grad()
    def background_mu_area(self) -> float:
        """Return mu_area = integral_S mu(s) ds for forecast lambda_t."""
        background_type = self.model.background_type
        device = self.device
        area = torch.as_tensor(self.model.area, dtype=torch.float32, device=device)
        boundary_km = torch.as_tensor(self.model.boundary_km, dtype=torch.float32, device=device)
        normalized_area = area / boundary_km

        if background_type == "no_bg":
            mu_area = torch.zeros((), dtype=torch.float32, device=device)
        elif background_type in {"mu_constant", "mu_kde_deep"}:
            mu_0 = F.softplus(self.model.mu_param.to(device)) + 1e-9
            mu_area = mu_0 * normalized_area
        else:
            raise ValueError(
                "Forecast currently supports background_type "
                "'no_bg', 'mu_constant', and 'mu_kde_deep'; "
                f"got {background_type!r}."
            )

        return float(mu_area.detach().cpu().reshape(-1)[0])

    @torch.no_grad()
    def encode_history(
        self,
        x_km: np.ndarray, # [seq_len]
        y_km: np.ndarray, # [seq_len]
        t_days: np.ndarray, # [seq_len] absolute days (any consistent epoch)
        magnitude: np.ndarray | None = None,
    ) -> tuple:
        """Encode one history window and return Seis-DeepSTPP forecast parameters.

        Inputs are physical-scale history arrays. The returned arrays are in the
        normalized scale used by the trained model, matching DeepSTPointProcess.forward().
        Returns values in the order used by forecast._one_simulation.
        """
        t_rel = t_days - t_days[0]
        dt = np.diff(t_rel, prepend=0.0) # [seq_len]; element 0 = 0

        if self.magnitude:
            raw = np.stack([x_km, y_km, magnitude, dt], axis=1) # [seq_len, 4]
        else:
            raw = np.stack([x_km, y_km, dt], axis=1) # [seq_len, 3]

        norm = (raw - self.bias) / self.scale
        st_x = torch.tensor(norm, dtype=torch.float32).unsqueeze(0).to(self.device)

        [qm, qv], k_i, b_i, inv_var, alpha_i, c_i, omega_i, d_i, gamma_i, rho_i, mu = self.model.encode(st_x)

        mu_area = self.background_mu_area() # Calculate mu_are for lambda_t

        t_cum = np.cumsum(norm[:, -1])
        history_horizon = float(t_cum[-1]) # total length of the history window
        tn_ti = history_horizon - t_cum
        src_x_norm = norm[:, 0]
        src_y_norm = norm[:, 1]

        if self.magnitude and self.model.mag_use:
            m_i = norm[:, -2]
        else:
            m_i = np.zeros_like(tn_ti, dtype=np.float32)
        
        # ghost events
        if self.model.ghost_use and self.model.num_points > 0:
            ghost = self.model.ghost.detach().cpu().numpy()
            ghost_dt = (
                torch.sigmoid(self.model.ghost_dt_raw).detach().cpu().numpy()
                * history_horizon
            )

            tn_ti = np.concatenate([tn_ti, ghost_dt.astype(np.float32)])
            src_x_norm = np.concatenate([src_x_norm, ghost[:, 0].astype(np.float32)])
            src_y_norm = np.concatenate([src_y_norm, ghost[:, 1].astype(np.float32)])

            if self.magnitude and self.model.mag_use:
                mag_min = float(self.model.mag_min)
                mag_max = float(self.model.mag_max)
                ghost_mag_min = mag_min
                ghost_mag_max = min(mag_min + 1.0, mag_max)
                ghost_mag_phys = ghost_mag_min + (
                    ghost_mag_max - ghost_mag_min
                ) * torch.sigmoid(self.model.ghost_mag_raw).detach().cpu().numpy()
                ghost_mag = (ghost_mag_phys - mag_min) / (mag_max - mag_min + 1e-8)
            else:
                ghost_mag = np.zeros(self.model.num_points, dtype=np.float32)
            m_i = np.concatenate([m_i, ghost_mag.astype(np.float32)])

        def to_numpy(value):
            if value is None:
                return None
            return value[0].detach().cpu().numpy()

        return (
            to_numpy(qm),
            to_numpy(qv),
            to_numpy(k_i),
            to_numpy(b_i),
            to_numpy(inv_var),
            to_numpy(alpha_i),
            to_numpy(c_i),
            to_numpy(omega_i),
            to_numpy(d_i),
            to_numpy(gamma_i),
            to_numpy(rho_i),
            mu.detach().cpu().numpy() if mu is not None else None,
            mu_area,
            tn_ti.astype(np.float32),
            src_x_norm.astype(np.float32),
            src_y_norm.astype(np.float32),
            m_i.astype(np.float32),
        )
