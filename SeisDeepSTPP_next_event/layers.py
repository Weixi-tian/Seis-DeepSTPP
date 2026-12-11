# stpp_transformer/model.py
import math 
import numpy as np
from scipy.integrate import quad
import torch 
import torch.nn as nn 
import torch.nn.functional as F

from omegaconf import DictConfig, OmegaConf
if __package__:
    from .utils import build_kde_from_etas, knn_bandwidth
else:
    from utils import build_kde_from_etas, knn_bandwidth


def time_cumsum(dt, dim):
    # CUDA floating-point cumsum has no deterministic implementation in PyTorch 2.5.
    if dt.is_cuda and torch.are_deterministic_algorithms_enabled():
        return torch.cumsum(dt.cpu(), dim=dim).to(dt.device)
    return torch.cumsum(dt, dim=dim)


def subsequent_mask(sz): 
    """return a suqare attention mask to only allow self-attention layers to attend the earlier poisitions """
    mask = (torch.triu(torch.ones(sz, sz)) == 1 ).transpose(0,1)
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
    return mask

class PositionalEncoding(nn.Module):
    """ Positional Encoding"""
    def __init__(self, d_model:int, dropout:float, max_len:int):
        super().__init__()
        self.d_model = d_model 
        self.dropout = nn.Dropout(p=dropout)
        self.max_len = max_len

    def forward(self, x, t): 
        device = x.device
        pe = torch.zeros((self.max_len, self.d_model))
        div_term = torch.exp(torch.arange(0, self.d_model, 2, device= device).float() * (-math.log(10000.0) / self.d_model))

        t = t.unsqueeze(-1)
        t = t.to(device)

        pe = torch.zeros((*t.shape[:2], self.d_model), device=device)
        pe[..., 0::2] = torch.sin(t * div_term)
        pe[..., 1::2] = torch.cos(t * div_term)

        x = x + pe[:x.size(0)]
        return self.dropout(x)

class TransformerEncoder(nn.Module):
    def __init__(
            self,
            emb_dim: int = 128,
            seq_len: int = 20,
            z_dim: int = 128,
            dropout: float = 0,
            num_head: int = 2,
            enc_hid_dim: int = 128,
            enc_n_layers: int = 3,
            magnitude: bool = False,
    ):
        """ Transformer Encoder
        Encode time/space record to variational posterior for location latent.

        Parameters
        ----------
        emb_dim: int, optional
            The dimension of the embedding space.
        seq_len: int, optional
            The length of input sequence.
        z_dim: int, optional
            The dimension of the latent space.
        dropout: float, optional
            The dropout rate.
        num_head: int, optional
            The number of heads in the multi-head attention mechanism.
        enc_hid_dim: int, optional
            The dimension of the feedforward network model in nn.TransformerEncoderLayer.
        enc_n_layers: int, optional
            The number of nn.TransformerEncoderLayer in nn.TransformerEncoder.
        magnitude: bool, optional
            if the input contain magnitude information
        """
        super().__init__()

        self.pos_encoder = PositionalEncoding(d_model = emb_dim, dropout = dropout, max_len = seq_len)
        enc_layer = nn.TransformerEncoderLayer(d_model = emb_dim, nhead = num_head, 
                                               dropout = dropout, dim_feedforward = enc_hid_dim)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer = enc_layer, num_layers = enc_n_layers)
        
        if magnitude:
            self.encoder = nn.Linear(in_features = 4, out_features = emb_dim)
        else:
            self.encoder = nn.Linear(in_features = 3, out_features = emb_dim)

        self.decoder = nn.Linear(in_features = emb_dim, out_features = z_dim*2)
        self.d_model = emb_dim
        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        nn.init.uniform_(self.encoder.weight, -initrange, initrange)
        nn.init.zeros_(self.decoder.bias)
        nn.init.uniform_(self.decoder.weight, -initrange, initrange)
    
    def encode(self, x): # shape of x [Batch_size, seq_len, features]
        device = x.device

        x = x.transpose(1,0)
        x_mask = subsequent_mask(len(x)).to(device)

        t = time_cumsum(x[..., -1], dim=0)

        x = self.encoder(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x, t)
        out_put = self.transformer_encoder(src = x, mask = x_mask) #
        out_put = self.decoder(out_put) #shape [T, B, 2Z]

        # split the data to mean and variance
        m, v_ = torch.split(out_put, out_put.size(-1) // 2, dim = -1)
        v = F.softplus(v_) + 1e-5

        m = m.transpose(0, 1)                      # [B, T, Z]
        v = v.transpose(0, 1)                      # [B, T, Z]
        return m,v


class MLPDecoder(nn.Module):
    def __init__(
            self,
            out_dim: int,
            z_dim: int = 128,
            dec_hid_dim: int = 128,
            dec_n_layers: int = 3,
            softplus: bool = True,
    ):
        """
        An MLP decoder that takse a latent representation
        and decodes it into spatiaotemporal kernel coefficients

        Parameters
        ----------
        out_dim: int
            The dimension of the output space.
        z_dim: int, optional
            The dimension of the latent space.
        dec_hid_dim: int, optional
            The dimension of the hidden layers.
        dec_n_layers: int, optional
            The number of hidden layers.
        softplus: bool, optional
            Whether to apply softplus activation to the output.
        """
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(z_dim, dec_hid_dim),
            nn.ELU(),
            *[nn.Linear(dec_hid_dim, dec_hid_dim), nn.ELU()]*(dec_n_layers-1),
            nn.Linear(dec_hid_dim, out_dim) 
        )
        self.softplus = softplus      

    def decode(self,z):
        out_put = self.net(z)
        if self.softplus:
            out_put = F.softplus(out_put) + 1e-5
        return out_put
    


class BackgroundMu(nn.Module):
    """
    Spatially varying background mu at normalized space.
    """
    def __init__(self, grid_len):

        super().__init__()
        self.grid_len = grid_len
        self.xmin, self.xmax, self.ymin, self.ymax = 0, 1, 0, 1

        # mu_para for each grid
        self.theta = nn.Parameter(torch.zeros(1,1,grid_len,grid_len))

    def normalize_xy_to_grid(self, xy):
        """
        Convert the normalized x, y [0,1] to [-1,1] for grid sample

        xy:  [B,N,2]  ==  st_y[..., :2]  N=1 for st_y
        return: [B,N,1,2]  last dim is (x_norm,y_norm)
        """

        x = xy[..., 0]
        y = xy[..., 1]

        x_norm = 2 * (x - self.xmin) / (self.xmax - self.xmin) - 1.0
        y_norm = 2 * (y - self.ymin) / (self.ymax - self.ymin) - 1.0

        grid = torch.stack([x_norm,y_norm], dim = -1).unsqueeze(2)  # [B, N, 1, 2]
        return grid 
    
    def query_mu(self, xy):
        """
        Query u(x,y) for any (x,y) 

        xy: [B, N, 2] == st_y[..., :2]   
        return: [B, N]  [Batch_size, N=1]  for each forecast events' μ, events/(time * area)
        """

        mu_grid = F.softplus(self.theta) + 1e-9 # [1,1,K,K]
        grid = self.normalize_xy_to_grid(xy).to(mu_grid.device) # [B,N,1,2]

        sampled = F.grid_sample(
            mu_grid.expand(xy.shape[0],-1,-1,-1), # expend to batch size 
            grid,
            align_corners=True
        )  # -> [B,1,N,1]

        mu_loc = sampled.squeeze(1).squeeze(-1)  # [B, N] 
        return  mu_loc

    def mu_grid(self):
        mu_grid  = F.softplus(self.theta) + 1e-9 # [1,1,K,K]
        return mu_grid

class BackgroundMuKDE(nn.Module):
    """
    Weighted KDE background field.

    mu(s) = (mu0_density * area) * g(s)
    g(s) = weighted KDE density (integrates to ~1 on R^2)

    weights can be:
      1) stored internally as self.weights
      2) passed externally at query time

    KNN-adaptive bandwidth (non-learnable): each center has its own h_j.
    """
    def __init__(self, centers_xy, p_bg=None, np_k = 50, alpha = 1.0, chunk_size=8192):
        super().__init__()

        self.register_buffer("centers", centers_xy.float()) #[M,2]
        if p_bg is not None:
            self.register_buffer("weights",p_bg.float()) #[M]
            self.register_buffer("wsum", p_bg.sum()) # scalar
        else:
            self.weights =None
            self.wsum = None

        self.chunk_size = int(chunk_size)

        # ---- KNN adaptive bandwidth (fixed, no grad) ----
        self.np_k = int(np_k)
        self.alpha = float(alpha)
        self.h_min = float(1e-2)
        self.h_max = float(0.2)

        self.register_buffer("h_centers",
            knn_bandwidth(self.centers, np_k=self.np_k, alpha=self.alpha,
                                h_min=self.h_min, h_max=self.h_max))
        
        h = self.h_centers.detach().cpu().numpy()
        print(f"[KNN-BW] h stats: min={h.min():.4g}, med={np.median(h):.4g}, max={h.max():.4g}")
        print(f"[KNN-BW] clipped to h_min ratio={(h<=self.h_min+1e-12).mean():.3f}, "
            f"clipped to h_max ratio={(h>=self.h_max-1e-12).mean():.3f}")

        
    def _gaussian_kernel_2d(self, r2, h):
        """
        r2: [BN, m]
        h:  [m] (per-center bandwidth)
        """
        h2 = h * h  # [m]
        norm = 1 / (2.0 * math.pi * h2) # [m]
        return norm[None, :] * torch.exp(-0.5 * r2 / h2[None, :])
    
    def kde_density(self, xy, weights=None):
        B, N, _ = xy.shape
        xy_flat = xy.reshape(-1,2) # [B*N,2]
        out = torch.zeros((xy_flat.shape[0],), device = xy.device, dtype= xy.dtype)

        centers = self.centers.to(xy.device)
        h_all = self.h_centers.to(xy.device)  # [M]

        if weights is None:
            if self.weights is None:
                raise ValueError("weights is None and self.weights is also None.")
            weights = self.weights.to(xy.device)
            wsum = self.wsum.to(xy.device)
        else:
            weights = weights.to(xy.device)
            wsum = weights.sum() + 1e-12
            
        M = centers.shape[0]
        for start in range(0, M, self.chunk_size):
            end = min(start + self.chunk_size, M)
            c = centers[start:end]                # [m,2]
            w = weights[start:end]                # [m]
            h = h_all[start:end]        # [m]

            diff = xy_flat[:, None, :] - c[None, :, :]   # [BN,m,2]
            r2 = (diff * diff).sum(dim=-1)               # [BN,m]
            k = self._gaussian_kernel_2d(r2, h)          # [BN,m]
            out = out + (k * w[None, :]).sum(dim=-1)

        g = out / wsum
        return g.view(B,N)
    
    def query_mu(self, xy, mu0_density, area, weights=None):
        """
        xy: [B,N,2]
        mu0_density: scalar tensor
        area: scalar
        weights:
            - None: use self.weights
            - Tensor [M]: use external weights
        """
        g = self.kde_density(xy, weights=weights)
        mu_area = mu0_density * area
        mu_y = mu_area * g
        return mu_y, mu_area
    

class SpatialBackgroundNet(nn.Module):
    """
    Learnable spatial background field mu(x, y) > 0.

    Input:
        xy: [B, N, 2]  normalized spatial coordinates in [0,1]

    Output:
        mu_xy: [B, N]  background intensity density at each queried location
                    unit: events / (time * area)
    """
    def __init__(
            self,
            in_dim: int = 2,
            hid_dim: int = 128,
            n_layers: int = 3,
    ):
        super().__init__()

        layers = [nn.Linear(in_dim, hid_dim),nn.Tanh(),]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hid_dim, hid_dim),nn.Tanh(),]
        layers += [nn.Linear(hid_dim, 1)]

        self.net = nn.Sequential(*layers)
            
    def forward(self,xy):
        """
        xy: [B, N, 2]
        return: [B, N]
        """
        mu_xy = self.net(xy).squeeze(-1)
        mu_xy = F.softplus(mu_xy) + 1e-9
        return mu_xy
    
    def build_grids(self, grid_size,device=None):
        """
        Build regular grid points on normalized space [0,1] x [0,1].
        return:
            xy_grid: [1, K, 2], where K = grid_size * grid_size
        """
        xs = torch.linspace(0.0, 1.0, grid_size, device=device)
        ys = torch.linspace(0.0, 1.0, grid_size, device=device)
        yy, xx = torch.meshgrid(ys, xs, indexing = "ij") # [K,K]
        xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1) # [K,2]
        return xy.unsqueeze(0) # [1,K,2]
    
    def integrate_mu_net(self, area, grid_size=200,device=None):
        """
        Approximate mu_area = ∫_S mu(s) ds
        using regular grid on normalized domain [0,1]^2.

        Returns:
        mu_area: scalar tensor
            Integrated background rate over the whole region, unit: events / time
        """
        xy_grid = self.build_grids(grid_size=grid_size, device=device)
        mu_grid = self(xy_grid) #[1,K]

        # since xy is normalized on [0,1]^2, mean(mu_grid) * area approximates ∫ mu(s) ds
        mu_area = mu_grid.mean() * area
        return mu_area


def kl_normal(qm, qv, pm, pv):
    """KL divergence between two normal distributions
    KL(N(qm,qv) || N(pm,pv))

    :param qm: tensor: (batch, dim): q mean
    :param qv: tensor: (batch, dim): q variance
    :param pm: tensor: (batch, dim): p mean
    :param pv: tensor: (batch, dim): p variance
    :return kl: tensor: (batch,): kl between each sample
    """
    element_wise = 0.5 * (torch.log(pv) - torch.log(qv) + qv / pv + (qm - pm).pow(2) / pv - 1)
    return element_wise.sum(-1)

def sample_gaussian(m, v):
    """
    Element-wise application reparameterization trick to sample from Gaussian

    :param m: tensor: (batch, ...): Mean
    :param v: tensor: (batch, ...): Variance
    :return z: tensor: (batch, ...): Samples
    """
    z = torch.randn_like(m)
    z = z * torch.sqrt(v) + m
    return z

# # kernel definition 
def triggering_kernel(k_i, alpha_i, m_i, mag_use=True):
    """ 
    production function = k_i * e^{alpha_i(m-mc)}

    k_i: [B,T]
    alpha_i: [B,T]
    m_i: [B,T]
    """
    if mag_use:
        return k_i * torch.exp(alpha_i * m_i)
    else:
        return k_i 

def temporal_kernel( b_i, c_i, omega_i, t_ti, temporal_kernel_type = 'exp'):
    """ 
    unormalized temporal kernel:
    exp:
        exp(-b_i * t)

    power_law:
        (t + c_i)^(-omega_i)
    """
    if temporal_kernel_type == 'exp':
        return  b_i * torch.exp(-b_i * t_ti)  # [B,T]
    elif temporal_kernel_type == 'power_law':
        return  omega_i * torch.pow(c_i, omega_i) * torch.pow(t_ti + c_i, - (1 + omega_i)) # [B,T]
    else:
        raise ValueError(f'Please choose exp or power_law as temporal kernel type')
    
def time_integral(b_i, c_i, omega_i, tn_ti, t_ti, temporal_kernel_type='exp'):
    """
    Integral of normalized temporal kernel from tn_ti to t_ti
    Returns [B,T]
    """
    if temporal_kernel_type == 'exp':
        return torch.exp(-b_i * tn_ti) - torch.exp(-b_i * t_ti)

    elif temporal_kernel_type == 'power_law':
        return torch.pow(c_i, omega_i) * (
            torch.pow(tn_ti + c_i, -omega_i) - torch.pow(t_ti + c_i, -omega_i)
        )
    else:
        raise ValueError(f'Please choose exp or power_law as temporal kernel type')

def spatial_kernel(s_diff, in_var, d_i, gamma_i, rho_i, m_i, spatial_kernel_type = 'gaussian'):
    """ 
    normalized spatial kernel:

    Parameters
    s_diff: [B,T,2]
    in_var: [B,T,2]
    d_i, gamma_i, rho_i, m_i: [B,T]

    Returns
    k_s: [B,T]
    """
    if spatial_kernel_type == 'gaussian':
        g2 = torch.sum(s_diff * in_var * s_diff, -1)  # [B,T]
        norm_const = torch.sqrt(torch.prod(in_var, dim=-1)) / (2 * torch.pi)
        return  norm_const * torch.exp(-0.5 * g2)
    elif spatial_kernel_type == 'power_law':
        r2 = torch.sum(s_diff**2, dim = -1)  # [B,T]
        dm_i = d_i * torch.exp(gamma_i * m_i)  # [B,T]
        norm_const = rho_i / (torch.pi * dm_i)
        return norm_const * torch.pow(1 + (r2 / dm_i), -(1.0 + rho_i))
    else: 
        raise ValueError(f'Please choose gaussian or power_law as spatial kernel type')

def space_integral(in_var, d_i, gamma_i, rho_i, m_i, spatial_kernel_type = 'gaussian'):
    """
    For normalized spatial kernels, integral over R^2 is 1.
    """
    if spatial_kernel_type in ['gaussian', 'power_law']:
        return torch.ones_like(d_i)
    else:
        raise ValueError(f'Please choose gaussian or power_law as spatial kernel type')

def lambd_t_s(k_i, alpha_i, m_i, mag_use,
        b_i, c_i, omega_i, t_ti, temporal_kernel_type,
        s_diff, in_var, d_i, gamma_i, rho_i, spatial_kernel_type,
        mu_y):
    """
    Joint intensity lambda(t, s)

    Returns
    lambda_t_s: [B]
    """
    prod_i = triggering_kernel(k_i, alpha_i, m_i, mag_use) # [B,T]
    k_t = temporal_kernel(b_i, c_i, omega_i, t_ti, temporal_kernel_type) # [B,T]
    k_s = spatial_kernel(s_diff, in_var, d_i, gamma_i, rho_i, m_i, spatial_kernel_type)

    trig = torch.sum(prod_i * k_t * k_s, dim=-1)  # [B]

    return mu_y + trig

def lambd_t(k_i, alpha_i, m_i, mag_use,
        b_i, c_i, omega_i, t_ti, temporal_kernel_type,
        in_var, d_i, gamma_i, rho_i, spatial_kernel_type,
        mu_area):
    """
    Marginal temporal intensity lambda*(t) = ∫ lambda(t,s) ds

    Returns
    lambda_t: [B]
    """
    prod_i = triggering_kernel(k_i, alpha_i, m_i, mag_use) # [B,T]
    k_t = temporal_kernel(b_i, c_i, omega_i, t_ti, temporal_kernel_type) # [B,T]
    
    trig = torch.sum(prod_i * k_t, dim=-1) #[B]

    return mu_area + trig

def int_lambd_t(k_i, alpha_i, m_i, mag_use,
                b_i, c_i, omega_i,
                tn_ti, t_ti,
                temporal_kernel_type,
                in_var, d_i, gamma_i, rho_i, spatial_kernel_type,
                mu_area):
    """
    Cumulative intensity over (t_n, t]:

        int_lambd_t = ∫_{t_n}^t lambda*(u) du

    Parameters
    tn_ti: [B,T]   = t_n - t_i
    t_ti : [B,T]   = t   - t_i

    Returns
    int_lambd_t_s: [B]
    """
    prod_i = triggering_kernel(k_i, alpha_i, m_i, mag_use) # [B,T]
    int_t = time_integral(b_i, c_i, omega_i, tn_ti, t_ti, temporal_kernel_type)
    
    int_lambd_t = torch.sum(prod_i * int_t, dim=-1) #[B]
    
    delta_t = t_ti[:, -1] - tn_ti[:, -1]   # [B]  = inter-event time to target
    
    return (mu_area * delta_t) + int_lambd_t

def s_intensity(k_i, alpha_i, m_i, mag_use,
                b_i, c_i, omega_i, t_ti, temporal_kernel_type,
                s_diff, in_var, d_i, gamma_i, rho_i, spatial_kernel_type,
                mu_y, mu_area):
    """
    f(s | t, H_t) = lambda(t,s) / lambda*(t)
    Returns: [B]
    """
    lamb_ts = lambd_t_s(
        k_i, alpha_i, m_i, mag_use,
        b_i, c_i, omega_i, t_ti, temporal_kernel_type,
        s_diff, in_var, d_i, gamma_i, rho_i, spatial_kernel_type,
        mu_y
    )  # [B]

    lamb_t = lambd_t(
        k_i, alpha_i, m_i, mag_use,
        b_i, c_i, omega_i, t_ti, temporal_kernel_type,
        in_var, d_i, gamma_i, rho_i, spatial_kernel_type,
        mu_area
    )  # [B]

    return lamb_ts / (lamb_t)

class DeepSTPointProcess(nn.Module):
    def __init__(
            self, 
            config: DictConfig = None,
            ** kwargs
            ):
        super().__init__()

        self.ghost_use = config.model.ghost_use

        self.background_type = config.model.background_type
        self.num_points = config.model.num_points if self.ghost_use else 0

        self.event_latent_dim = config.model.enc.z_dim
        if self.ghost_use:
            self.ghost = nn.Parameter(torch.rand((self.num_points, 2)), requires_grad = True)
            self.ghost_z = nn.Parameter(torch.randn(self.num_points, self.event_latent_dim) * 0.01, requires_grad = True)
            self.ghost_dt_raw = nn.Parameter(torch.zeros(self.num_points), requires_grad = True)
            self.ghost_mag_raw = nn.Parameter(torch.zeros(self.num_points), requires_grad = True)
        else:
            self.ghost = None
            self.ghost_z = None
            self.ghost_dt_raw = None
            self.ghost_mag_raw = None

        self.enc = TransformerEncoder(**config.model.enc) # the key in the config must match the argument name of the TransformerEncoder
        self.k_dec = MLPDecoder(1, **config.model.k_dec)
        self.b_dec = MLPDecoder(1, **config.model.b_dec)
        self.s_dec = MLPDecoder(1*2, **config.model.s_dec)
        self.alpha_dec = MLPDecoder(1, **config.model.alpha_dec)
        self.c_dec = MLPDecoder(1, **config.model.c_dec)
        self.omega_dec = MLPDecoder(1, **config.model.omega_dec)
        self.d_dec = MLPDecoder(1, **config.model.d_dec)
        self.gamma_dec = MLPDecoder(1, **config.model.gamma_dec)
        self.rho_dec = MLPDecoder(1, **config.model.rho_dec)

        self.z_prior_m = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.z_prior_v = nn.Parameter(torch.ones(1), requires_grad=False)
        self.z_prior = (self.z_prior_m, self.z_prior_v)

        self.sample = config.model.sample
        self.beta = config.model.beta

        self.temporal_kernel_type = config.model.temporal_kernel_type
        self.spatial_kernel_type = config.model.spatial_kernel_type

        self.magnitude = config.data.magnitude
        self.mag_use = config.model.mag_use
        
        self.area = config.catalog.area_km
        self.boundary_km = kwargs["boundary_km"]
        self.spatial_scale = torch.sqrt(self.boundary_km)
        self.temporal_scale = kwargs["temporal_scale"]
        self.mag_scale = kwargs["mag_scale"]
        self.mag_min = kwargs.get("mag_min", None)
        self.mag_max = kwargs.get("mag_max", None)

        self.mu_param = None
        self.mu_dec = None
        self.mu_field = None
        self.mu_net = None
        self.mu_kde = None
        self.p_bg_head = None


        # Define the variable based on background type
        if self.background_type == 'no_bg':
            self.mu_param = nn.Parameter(torch.zeros(1), requires_grad=False) # mu = 0

        elif self.background_type == 'mu_constant':
            self.mu_param = nn.Parameter(torch.ones(1), requires_grad=True) # 标量

        elif self.background_type == 'mu_var':
            self.mu_dec = MLPDecoder(out_dim = 1, **config.model.mu_dec)  # z -> μ

        elif self.background_type == 'mu_spatial':
            grid_len = 1000
            self.mu_field = BackgroundMu(grid_len=grid_len)

        elif self.background_type == 'mu_kde':
            self.mu_param = nn.Parameter(torch.ones(1), requires_grad=True) # 标量
            prob_path = kwargs["prob_path"]
            sliding_train = kwargs["sliding_train"]

            centers_xy, weights_bg = build_kde_from_etas(prob_path,sliding_train)
            self.mu_kde = BackgroundMuKDE(centers_xy, weights_bg, np_k = 50, alpha= 1)

        elif self.background_type == 'mu_kde_deep':
            self.mu_param = nn.Parameter(torch.ones(1), requires_grad=True)
            target_coords = kwargs["target_coords"]
            if not torch.is_tensor(target_coords):
                target_coords = torch.tensor(target_coords, dtype=torch.float32)
            self.num_kde_events = target_coords.shape[0]
            self.p_bg_logits = nn.Parameter(torch.zeros(self.num_kde_events))

            self.mu_kde = BackgroundMuKDE(centers_xy=target_coords, p_bg=None)
            
        elif self.background_type == 'mu_net':
            self.mu_net = SpatialBackgroundNet(**config.model.mu_net_dec)

        else:
            raise ValueError("background_type must be one of {'mu_constant','mu_var','mu_spatial','mu_kde','mu_kde_deep','mu_net','ghost','no_bg'}")


    def project(self):
        pass 

    def encode(self, st_x):
        qm, qv = self.enc.encode(st_x)                          # [B, T, Z], [B, T, Z]
        if self.sample:
            z_hist = sample_gaussian(qm, qv)                    # [B, T, Z]
        else:
            z_hist = qm                                         # deterministic event-level latent
        
        summary_z = z_hist[:, -1, :]                            # [B, Z], last event summarizes full prefix
        
        if self.ghost_use and self.num_points > 0:
            ghost_z = self.ghost_z.unsqueeze(0).expand(st_x.shape[0], -1, -1)   # [B, G, Z]
            z_all = torch.cat([z_hist, ghost_z], dim = 1)       # [B, T+G, Z]
        else:
            z_all = z_hist                                      # [B, T, Z]

        mu = None
        if self.background_type == 'mu_var':
            mu = self.mu_dec.decode(summary_z).squeeze(-1)  # [B,Z] -> [B]
        
        k_i = self.k_dec.decode(z_all).squeeze(-1)              # [B, T] or [B, T+G]
        b_i = self.b_dec.decode(z_all).squeeze(-1)              
        s_i = self.s_dec.decode(z_all) + 1e-6 
        s_x, s_y = torch.split(s_i, s_i.size(-1) // 2, dim=-1)
        inv_var = torch.cat([1.0/s_x, 1.0/s_y], dim=-1)

        alpha_i = self.alpha_dec.decode(z_all).squeeze(-1)
        c_i = self.c_dec.decode(z_all).squeeze(-1)
        omega_i= self.omega_dec.decode(z_all).squeeze(-1)

        d_i = self.d_dec.decode(z_all).squeeze(-1)
        gamma_i = self.gamma_dec.decode(z_all).squeeze(-1)
        rho_i = self.rho_dec.decode(z_all).squeeze(-1)

        return [qm,qv], k_i, b_i, inv_var, alpha_i, c_i, omega_i, d_i, gamma_i, rho_i, mu

    def forward(self, st_x, st_y):
        """
        :param st_x: [batch, seq_len, 3] (lat, lon, time)
        :param st_y: [batch, 1, 3]
        """
        device = st_x.device
        batch = st_x.shape[0]

        if self.ghost_use and self.num_points > 0:
            ghost = self.ghost.unsqueeze(0).repeat(batch, 1, 1)

            s_diff = st_y[..., :2] - torch.cat([st_x[...,:2], ghost], dim = 1)  # [B, seq_len + num_points, 2]
            t_cum = time_cumsum(st_x[..., -1], dim=-1)             # [B,seq_len]
            tn_ti_hist = t_cum[..., -1:] - t_cum                   # [B,seq_len]  # delta(t_n - t_i)

            history_horizon = t_cum[..., -1:]                      # [B,1] 
            ghost_dt = torch.sigmoid(self.ghost_dt_raw).unsqueeze(0) * history_horizon

            tn_ti = torch.cat([tn_ti_hist, ghost_dt], dim = -1)  # [B, seq_len + num_points]
            t_ti = tn_ti + st_y[..., -1]  # [B, seq_len + num_points]  # t_i

            if self.magnitude and self.mag_use:
                data_mag_min = torch.as_tensor(self.mag_min, device=device, dtype=st_x.dtype)
                data_mag_max = torch.as_tensor(self.mag_max, device=device, dtype=st_x.dtype)
                ghost_mag_min = data_mag_min
                ghost_mag_max = torch.minimum(data_mag_min + 1.0, data_mag_max)

                ghost_mag_phys = ghost_mag_min + (ghost_mag_max - ghost_mag_min) * torch.sigmoid(self.ghost_mag_raw)
                ghost_mag_phys = ghost_mag_phys.unsqueeze(0).expand(batch, -1)  # [B, num_points]
                ghost_mag = (ghost_mag_phys - data_mag_min) / (data_mag_max - data_mag_min + 1e-8)
                m_i = torch.cat((st_x[..., -2], ghost_mag), dim = -1)
            else:
                m_i = torch.zeros_like(t_ti)

        else:
            s_diff  = st_y[..., :2] - st_x[...,:2] # [B, seq_len + num_points, 2]

            t_cum = time_cumsum(st_x[..., -1], dim=-1)             # [B,seq_len]
            tn_ti = t_cum[..., -1:] - t_cum                   # [B,seq_len]  # delta(t_i -t_n)
            tn_ti = tn_ti  # [B, seq_len]  

            t_ti = tn_ti + st_y[..., -1]  # [B, seq_len ]  # t_i

            if self.magnitude and self.mag_use:
                m_i = st_x[..., -2]
            else:
                m_i = torch.zeros_like(t_ti)

        # The S2 area 
        area = self.area / self.boundary_km

        [qm,qv], k_i, b_i, inv_var, alpha_i, c_i, omega_i, d_i, gamma_i, rho_i, mu_var = self.encode(st_x) 

        if self.background_type == 'no_bg':
            mu_y = torch.zeros(batch, device=device)
            mu_area = torch.tensor(0.0, device=device)
            mu = mu_y  #[B] (events/time*space)
            
        elif self.background_type == 'mu_constant':
            mu = F.softplus(self.mu_param)  + 1e-9  # scalar tensor (events/time*space)
            mu_y = mu.expand(batch)           # [B]
            mu_area = mu * area               # scalar tensor 

        elif self.background_type == 'mu_var':
            mu_y = mu_var # [B]
            mu_area = mu_y * area # [B]
            mu = mu_y       # [B] (events/time*space)

        elif self.background_type == 'mu_spatial':
            # u(s_y): mu for the target events
            mu_y = self.mu_field.query_mu(st_y[...,:2]).squeeze(-1) # [B]
            # u_area 
            mu_grid = self.mu_field.mu_grid()
            mu_area = mu_grid.mean() * area    # ∫ μ(s) ds ≈ Σ μ_grid * (area/ (grid_len * grid_len))   type: scalar tensor
            mu = mu_y # [B]

        elif self.background_type == 'mu_kde':
            mu_0 =  F.softplus(self.mu_param)  + 1e-9  # scalar
            mu_y, mu_area = self.mu_kde.query_mu(st_y[..., :2], mu_0, area)
            mu_y = mu_y.squeeze(-1) # [B] (events/time*space)
            mu = mu_y # [B] 

        elif self.background_type == 'mu_kde_deep':
            mu_0 =  F.softplus(self.mu_param)  + 1e-9  # scalar
            p_bg = torch.sigmoid(self.p_bg_logits)
            mu_y, mu_area = self.mu_kde.query_mu(st_y[..., :2], mu_0, area, weights=p_bg)
            mu_y = mu_y.squeeze(-1)
            mu = mu_y  # [B]  (events/time*space)

        elif self.background_type =='mu_net':
            mu_y = self.mu_net(st_y[..., :2]).squeeze(-1)              # [B]
            mu_area = self.mu_net.integrate_mu_net(area=area, grid_size=200, device=device)  # scalar
            mu = mu_y # [B] (events/time*space)

        lambda_ts = lambd_t_s(
                    k_i, alpha_i, m_i, self.mag_use,
                    b_i, c_i, omega_i, t_ti, self.temporal_kernel_type,
                    s_diff, inv_var, d_i, gamma_i, rho_i, self.spatial_kernel_type,
                    mu_y)

        lambda_t = lambd_t(
                    k_i, alpha_i, m_i, self.mag_use,
                    b_i, c_i, omega_i, t_ti, self.temporal_kernel_type,
                    inv_var, d_i, gamma_i, rho_i, self.spatial_kernel_type,
                    mu_area)
        int_lambd = int_lambd_t(
                    k_i, alpha_i, m_i, self.mag_use,
                    b_i, c_i, omega_i,
                    tn_ti, t_ti,
                    self.temporal_kernel_type,
                    inv_var, d_i, gamma_i, rho_i, self.spatial_kernel_type,
                    mu_area)
        f_s_t = torch.log(s_intensity( k_i, alpha_i, m_i, self.mag_use,
                            b_i, c_i, omega_i, t_ti, self.temporal_kernel_type,
                            s_diff, inv_var, d_i, gamma_i, rho_i, self.spatial_kernel_type,
                            mu_y, mu_area))
        
        ll = torch.log(lambda_ts) - int_lambd
        tll = torch.log(lambda_t) - int_lambd
        sll = f_s_t

        # KL divergence
        if self.sample:
            kl = kl_normal(qm, qv, self.z_prior[0], self.z_prior[1]).mean()
            nelbo = - (sll.mean() + tll.mean() - self.beta * kl)
        else:
            nelbo =  - (sll.mean() + tll.mean())

        # convert parameters
        converted_params = self.invert_parameters(mu, k_i, b_i, alpha_i, c_i, omega_i, d_i, gamma_i, rho_i)
        converted_summary = self.summarize_converted_params(converted_params)

        return nelbo, sll.mean(), tll.mean(), sll, tll, converted_summary, converted_params, int_lambd, inv_var, s_diff, st_x[..., :2],


    def invert_parameters(self, 
        mu, k_i, b_i, alpha_i, c_i, omega_i, d_i, gamma_i, rho_i):
        """
        Convert normalized DeepSTPP parameters to ETAS-comparable physical-scale parameters.

        Parameters:
        k_i, b_i, alpha_i, c_i, omega_i, d_i, gamma_i, rho_i : torch.Tensor
            Shape [B, T] or [B, T+ghost]
        mu : torch.Tensor or scalar, optional
            Background parameter in normalized space.

        Returns
        -------
        params : dict[str, torch.Tensor]
            Dictionary of converted parameters.
        """
        device = k_i.device
        dtype = k_i.dtype

        # scales 
        t_scale = torch.tensor(float(self.temporal_scale), device=device, dtype=dtype)
        s_scale = torch.tensor(float(self.spatial_scale), device=device, dtype=dtype)
        if self.mag_use:
            m_scale = torch.tensor(float(self.mag_scale), device=device, dtype=dtype)

        # trigger de-normalization
        if self.mag_use:
            k_real = k_i
            alpha_real = alpha_i / m_scale
        else:
            k_real = None
            alpha_real = None

        # time de-normalization 
        if self.temporal_kernel_type == 'power_law':
            c_real = c_i * t_scale
            omega_real = omega_i 
        else:
            c_real = None
            omega_real = None

        # space de-normalization
        if self.spatial_kernel_type == 'power_law' and self.mag_use:
            d_real = d_i * (s_scale **2)
            rho_real = rho_i
            gamma_real = gamma_i / m_scale
        else:
            d_real = None
            rho_real = None
            gamma_real = None
        
        out = {}
        if k_real is not None:
            out["k_real"] = k_real # compare to ETAS k * (pi/ (rho * (d ** rho))) * (S tmeporal kernel dt)
            out["alpha_real"] = alpha_real       # compare to ETAS alpha_eff = a - rho*gamma

        if c_real is not None:
            out["c_real"] = c_real
            out["omega_real"] = omega_real

        if d_real is not None:
            out["gamma_real"] = gamma_real  # compare to ETAS gamma
            out["rho_real"] = rho_real      # compare to ETAS rho
            out["d_real"] = d_real          # compare to ETAS d

        # ---- background ----
        if mu is not None:
            """
            mu can be:
                - scalar: constant background
                - [B]: event-wise queried background mu_y
            mu should be density: events / (time * area)
            """
            mu_real = mu / ((s_scale **2) * t_scale)
            out["mu_real"] = mu_real
            if self.background_type == 'no_bg':
                out["log10_mu_real"] = torch.zeros_like(mu_real)
            else:
                out["log10_mu_real"] = torch.log10(mu_real)

        return out

    def summarize_converted_params(self, converted_params):
        """
        Summarize converted parameter tensors for reporting / ETAS comparison.
        """
        summary = {}

        for k, v in converted_params.items():
            if v is None:
                continue
            if not torch.is_tensor(v):
                continue

            vv = v.detach().reshape(-1)
            summary[k] = {
                "min": vv.min().item(),
                "median": vv.quantile(0.50).item(),
                "mean": vv.mean().item(),
                "max": vv.max().item(),
            }

        return summary
