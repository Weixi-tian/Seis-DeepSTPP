import os
import pandas as pd
import numpy as np
import random 
import torch
from datetime import datetime
import argparse
import json

from scipy.spatial import cKDTree


def create_dataset(
    path: str, 
    lookback: int = 20,
    Mcut: float = 0.0,
    auxiliarystart = None,
    trainstart = None,
    valstart = None,
    teststart= None,
    testend = None,
    magnitude: bool = False,
    auxiliary: bool = False,
    ):
    """
    Create train/val/test dataset from a csv file
    The csv file should have columns: time, x, y, (magnitude)
    magnitude is optional
    auxiliary is optional (including auxiliary data into training dataset)

    :param path: path to the csv file
    :param lookback: number of lookback events for sliding window
    :param Mcut: magnitude cut-off
    """

    df = pd.read_csv(path)

    df['time'] = pd.to_datetime(df['time'])
    df =df.sort_values(by='time')

    df = df[df['magnitude'] >= Mcut]

    if magnitude:
        df = df[['time','x','y','magnitude']]
    else:
        df = df[['time','x','y']]
    
    # convert to datetime
    auxiliarystart = pd.to_datetime(auxiliarystart)
    trainstart = pd.to_datetime(trainstart)
    valstart = pd.to_datetime(valstart)
    teststart = pd.to_datetime(teststart)
    testend = pd.to_datetime(testend)

    df_all = df.copy()
    df_all = df[(df['time'] >= auxiliarystart) & (df['time'] <= testend)].reset_index(drop=True)

    # calculate the length of each period
    aux_num = len(df[(df['time']>=auxiliarystart) & (df['time']<trainstart)])
    train_num = len(df[(df['time']>=trainstart) & (df['time']<valstart)])
    val_num = len(df[(df['time']>=valstart) & (df['time']<teststart)])
    test_num = len(df[(df['time']>=teststart) & (df['time']<testend)])

    if auxiliary:
        #check if the events number is enough 
        counts = {"auxiliary": aux_num, "train": train_num, "val": val_num}
        too_small = [k for k, v in counts.items() if v < lookback]
        if too_small:
            raise ValueError(f"There are no {lookback} events in: {too_small}. "  '\n'
                  f"Total events are = {counts}")
        else:
            print(f"aux_num:{aux_num}",f"train_num:{train_num}",
                  f"val_num:{val_num}",f"test_num:{test_num}",)
            
            train_df = df_all[0 : aux_num + train_num].copy()
            val_df = df_all[aux_num + train_num - lookback: aux_num + train_num + val_num].copy()
            test_df = df_all[aux_num + train_num + val_num - lookback: aux_num + train_num + val_num + test_num].copy()

    elif not auxiliary: 
        #check if the events number is enough 
        counts = {"auxiliary": aux_num, "train": train_num, "val": val_num}
        too_small = [k for k, v in counts.items() if v < lookback]
        if too_small:
            raise ValueError(f"There are no {lookback} events in: {too_small}. "  '\n'
                  f"Total events are = {counts}")
        else:
            print(f"aux_num:{aux_num}",f"train_num:{train_num}",
                  f"val_num:{val_num}",f"test_num:{test_num}",)
            
            train_df = df_all[aux_num - lookback : aux_num + train_num].copy()
            val_df = df_all[aux_num + train_num - lookback: aux_num + train_num + val_num].copy()
            test_df = df_all[aux_num + train_num + val_num - lookback: aux_num + train_num + val_num + test_num].copy()

    # Convert datetime columns to floating-point days using explicit re-assignment
    # so pandas does not warn about replacing datetime64 with float in-place.
    train_time_days = ((train_df['time'] - train_df['time'].min()).dt.total_seconds() / (60 * 60 * 24)).astype(np.float64)
    val_time_days = ((val_df['time'] - val_df['time'].min()).dt.total_seconds() / (60 * 60 * 24)).astype(np.float64)
    test_time_days = ((test_df['time'] - test_df['time'].min()).dt.total_seconds() / (60 * 60 * 24)).astype(np.float64)

    train_df = train_df.assign(time=train_time_days)
    val_df = val_df.assign(time=val_time_days)
    test_df = test_df.assign(time=test_time_days)
    
    assert (np.ediff1d(train_df['time']) >= 0).all()
    assert (np.ediff1d(val_df['time']) >= 0).all()
    assert (np.ediff1d(test_df['time']) >= 0).all()

    train_ar = np.expand_dims(train_df.to_numpy(), axis=0)
    val_ar = np.expand_dims(val_df.to_numpy(), axis=0)
    test_ar = np.expand_dims(test_df.to_numpy(), axis=0)

    sequences= {'train':train_ar,'val':val_ar,'test':test_ar}

    return sequences


def build_kde_from_etas(path, train_loader, device="cuda"):

    ds = train_loader.dataset

    df = pd.read_csv(path)
    xy = df[['x', 'y']].to_numpy(dtype=np.float32)                # [M,2]
    w  = df['P_background'].to_numpy(dtype=np.float32)            # [M]

    min_xy = ds.min[:2].detach().cpu().numpy().astype(np.float32)
    max_xy = ds.max[:2].detach().cpu().numpy().astype(np.float32)

    demon = (max_xy - min_xy)

    xy = (xy - min_xy) / demon

    centers_xy = torch.tensor(xy, device=device, dtype=torch.float32)   # [M,2]
    weights    = torch.tensor(w,  device=device, dtype=torch.float32)   # [M]
    return centers_xy, weights

def knn_bandwidth(
        centers: torch.Tensor,
        np_k: int = 50,
        alpha: float = 1.0,
        h_min: float = 1e-3,
        h_max: float = 0.2,
        workers: int = -1,
):
    """
    Build fixed (no-grad) KNN-adaptive bandwidth for KDE centers.

    Parameters
    ----------
    centers : torch.Tensor
        Tensor of shape [M, 2] (x,y) centers.
    np_k : int
        Number of neighbors (k). Equivalent to n_p in the paper.
    alpha : float
        Scale factor: h_j = alpha * d_j
    h_min : float
        Minimum bandwidth (lower bound).
    h_max : float
        Maximum bandwidth (upper bound).
    workers : int
        cKDTree.query workers, -1 uses all cores (SciPy>=1.6).

    Returns
    -------
    h_centers : torch.Tensor
        Tensor of shape [M], dtype float32, on CPU.
        (You can .to(device) later.)
    """

    C = centers.detach().cpu().numpy().astype(np.float64, copy=False)  # [M,2]
    tree = cKDTree(C)

    dists, _ = tree.query(C, k = np_k+1, workers = workers)
    dj = dists[:, -1] # [M]

    hj = alpha * dj
    hj = np.clip(hj, h_min, h_max).astype(np.float32)

    return torch.from_numpy(hj)


def boundary_km(dataloader):
    """ 
    Calculate the boundary in km of the dataloader dataset

    :param dataloader: dataloader of a SlidingWindowWrapper (has `min` and `max` attribute)
    :return: boundary in km
    """
    assert hasattr(dataloader.dataset, 'max') and hasattr(dataloader.dataset, 'min')
    s0_scale, s1_scale, *_ = dataloader.dataset.max - dataloader.dataset.min
    return s0_scale * s1_scale

def temporal_scale(dataloader, magnitude):
    """ 
    Calculate the boundary in km of the dataloader dataset

    :param dataloader: dataloader of a SlidingWindowWrapper (has `min` and `max` attribute)
    :return: boundary in km
    """
    assert hasattr(dataloader.dataset, 'max') and hasattr(dataloader.dataset, 'min')

    min_vals = dataloader.dataset.min
    max_vals = dataloader.dataset.max

    if magnitude:
        s0_scale, s1_scale, _, t_scale = dataloader.dataset.max - dataloader.dataset.min
        s0_min, s1_min, m_min, t_min = min_vals
        s0_max, s1_max, m_max, t_max = max_vals
        print(f"Min values - s0: {s0_min.item():.4f}, s1: {s1_min.item():.4f}, m: {m_min.item():.4f}, t: {t_min.item():.4f}")
        print(f"Max values - s0: {s0_max.item():.4f}, s1: {s1_max.item():.4f}, m: {m_max.item():.4f}, t: {t_max.item():.4f}")
    else:
        s0_scale, s1_scale, t_scale = dataloader.dataset.max - dataloader.dataset.min
        s0_min, s1_min, t_min = min_vals
        s0_max, s1_max, t_max = max_vals
        print(f"Min values - s0: {s0_min.item():.4f}, s1: {s1_min.item():.4f}, t: {t_min.item():.4f}")
        print(f"Max values - s0: {s0_max.item():.4f}, s1: {s1_max.item():.4f}, t: {t_max.item():.4f}")
    return t_scale

def mag_scale(dataloader, magnitude):
    """ 
    Calculate the boundary in km of the dataloader dataset

    :param dataloader: dataloader of a SlidingWindowWrapper (has `min` and `max` attribute)
    :return: boundary in km
    """
    assert hasattr(dataloader.dataset, 'max') and hasattr(dataloader.dataset, 'min')
    if magnitude:
        s0_scale, s1_scale, m_scale, t_scale = dataloader.dataset.max - dataloader.dataset.min
        print("Magnitude scale: ", m_scale.item())
        return m_scale
    else:
        ValueError(f'There is no magnitude input')
        return None

def mag_min_max(dataloader, magnitude):
    """
    Get the minimum and maximum physical magnitude values from the dataloader dataset.

    :param dataloader: dataloader of a SlidingWindowWrapper (has `min` and `max` attribute)
    :param magnitude: whether magnitude exists in the dataset
    :return: (m_min, m_max)
    """
    assert hasattr(dataloader.dataset, 'max') and hasattr(dataloader.dataset, 'min')
    if magnitude:
        m_min = dataloader.dataset.min[2]
        m_max = dataloader.dataset.max[2]
        print("Magnitude min/max: ", m_min.item(), m_max.item())
        return m_min.item(), m_max.item()
    else:
        ValueError(f'There is no magnitude input')
        return None, None


def scale_ll(dataloader, nll, sll, tll, magnitude):
    """ 
    Scale the log-likelihoods to original scale

    :param dataloader: dataloader of a SlidingWindowWrapper (has `min` and `max` attribute)
    :param nll: negative total log-likelihood on normalized data
    :param sll: spatial log-likelihood on normalized data
    :param tll: temporal log-likelihood on normalized data
    :return: scaled nll, sll, tll
    """
    assert hasattr(dataloader.dataset, 'max') and hasattr(dataloader.dataset, 'min')
    if magnitude:
        s0_scale, s1_scale, m_scale, t_scale = dataloader.dataset.max - dataloader.dataset.min
    else:
        s0_scale, s1_scale, t_scale = dataloader.dataset.max - dataloader.dataset.min
    # print("Spatial scale: ", s0_scale.item(), s1_scale.item(), "Temporal scale: ", t_scale.item())
    # print("temporal min: ", dataloader.dataset.min[3].item(), "temporal max: ", dataloader.dataset.max[3].item())
    if type(t_scale) == torch.Tensor:
        t_scale = t_scale.item()
        s0_scale = s0_scale.item()
        s1_scale = s1_scale.item()
    t_scale = np.log(t_scale)
    scale = np.log(s0_scale *s1_scale)

    return nll + t_scale + scale, sll - scale, tll - t_scale

def scale_all(dataloader, nll, sll, tll, sll_all, tll_all,magnitude):
    assert hasattr(dataloader.dataset, 'max') and hasattr(dataloader.dataset, 'min')
    if magnitude:
        s0_scale, s1_scale, _, t_scale = dataloader.dataset.max - dataloader.dataset.min
    else:
        s0_scale, s1_scale, t_scale = dataloader.dataset.max - dataloader.dataset.min

    if type(t_scale) == torch.Tensor:
        t_scale = t_scale.item()
        s0_scale = s0_scale.item()
        s1_scale = s1_scale.item()
    t_scale = np.log(t_scale)
    s_scale = np.log(s0_scale *s1_scale)

    return nll + s_scale + t_scale, sll - s_scale, tll - t_scale, sll_all - s_scale, tll_all - t_scale


def build_forecast_extra(
    config,
    train_dataset,
    boundary_km,
    temporal_scale,
    mag_scale,
    mag_min,
    mag_max,
    target_coords,
):
    """Collect the training metadata needed by the next-day forecast loader."""
    from omegaconf import OmegaConf

    bias = train_dataset.min.detach().cpu()
    scale = train_dataset.max.detach().cpu() - bias

    def to_float_or_none(value):
        if value is None:
            return None
        if torch.is_tensor(value):
            return float(value.detach().cpu().item())
        return float(value)

    return {
        "config": OmegaConf.to_container(config, resolve=True),
        "normalization": {
            "feature_order": ["x", "y", "magnitude", "dt"] if config.data.magnitude else ["x", "y", "dt"],
            "bias": bias.tolist(),
            "scale": scale.tolist(),
        },
        "model_meta": {
            "boundary_km": to_float_or_none(boundary_km),
            "temporal_scale": to_float_or_none(temporal_scale),
            "mag_scale": to_float_or_none(mag_scale),
            "mag_min": to_float_or_none(mag_min),
            "mag_max": to_float_or_none(mag_max),
        },
        "target_coords": target_coords.detach().cpu(),
    }


def save_ckpt(path, epoch, model, optimizer, scheduler, best_val, extra=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ckpt = {
        "epoch": epoch, 
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "best_val": best_val
    }
    if extra is not None:
        ckpt.update(extra)
    torch.save(ckpt, path)


def load_ckpt(path, model, optimizer=None, scheduler=None, map_location="cpu"):
    try:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt: optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt and ckpt["scheduler"] is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt.get("epoch", 0), ckpt.get("best_val", float("inf"))

def set_seed(seed: int = 1553):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def make_worker_init_fn(base_seed: int):
    def _init_fn(worker_id: int):
        s = base_seed + worker_id
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
    return _init_fn

def now_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def parse_args():
    parser = argparse.ArgumentParser(description="For loading the config file")
    parser.add_argument("-c", "--config", type=str, default="config.yaml", required = True, help="Path to the config file.")
    parser.add_argument("--eval_only", action="store_true", help="Skip training and only evaluate a saved checkpoint.")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Optional checkpoint path used in eval_only mode.")
    parser.add_argument("--eval_output_dir", help="Write evaluation outputs to a separate directory.")
    args = parser.parse_args()
    if args.eval_output_dir and not args.eval_only:
        parser.error("--eval_output_dir requires --eval_only")
    return args

def save_results(path, results):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    
    with open(path, 'w') as f:
        json.dump(results, f, indent=4)
        print(f"Test log-likelihood values saved to {path}")


def plot_loss_curve(path, history):
    if not history:
        print("Training history is empty. Skip plotting.")
        return

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    best_idx = min(range(len(history)), key=lambda i: history[i]["val_nll"])
    best_epoch = history[best_idx]["epoch"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=200)

    train_nll = [row["train_nll"] for row in history]
    val_nll = [row["val_nll"] for row in history]
    train_t_loss = [row["train_t_loss"] for row in history]
    val_t_loss = [row["val_t_loss"] for row in history]
    train_s_loss = [row["train_s_loss"] for row in history]
    val_s_loss = [row["val_s_loss"] for row in history]

    axes[0].plot(epochs, train_nll, label="train", linewidth=2.0)
    axes[0].plot(epochs, val_nll, label="val", linewidth=2.0)
    axes[0].axvline(best_epoch, color="crimson", linestyle="--", linewidth=1.5, label=f"best val epoch = {best_epoch}")
    axes[0].scatter(best_epoch, val_nll[best_idx], color="crimson", s=45, zorder=5)
    axes[0].set_title("Total NLL")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_t_loss, label="train", linewidth=2.0)
    axes[1].plot(epochs, val_t_loss, label="val", linewidth=2.0)
    axes[1].axvline(best_epoch, color="crimson", linestyle="--", linewidth=1.5)
    axes[1].scatter(best_epoch, val_t_loss[best_idx], color="crimson", s=45, zorder=5)
    axes[1].set_title("Temporal Loss (-tll)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, train_s_loss, label="train", linewidth=2.0)
    axes[2].plot(epochs, val_s_loss, label="val", linewidth=2.0)
    axes[2].axvline(best_epoch, color="crimson", linestyle="--", linewidth=1.5)
    axes[2].scatter(best_epoch, val_s_loss[best_idx], color="crimson", s=45, zorder=5)
    axes[2].set_title("Spatial Loss (-sll)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Loss")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Training curves saved to {path}")

def to_numpy(x, dtype=np.float16):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().astype(dtype, copy=False)
    return np.asarray(x, dtype=dtype)


def crop_tensor_by_seq_len(x, seq_len):
    """
    Crop tensors for saving:
    - scalar: keep as is
    - [B]: keep as is
    - [B, T]: keep [:, :seq_len]
    - [B, T, ...]: keep [:, :seq_len, ...]
    """
    if x is None:
        return None

    if torch.is_tensor(x):
        if x.ndim == 1:
            return x
        elif x.ndim >= 2:
            return x[:, :seq_len, ...]
    else:
        x = np.asarray(x)
        if x.ndim == 1:
            return x
        elif x.ndim >= 2:
            return x[:, :seq_len, ...]

    return x


def output_params(
    model,
    loader,
    device,
    save_ll_path,
    save_params_path,
    seq_len,
    magnitude,
    scale_loader=None,
    array_dtype=np.float32,
):
    os.makedirs(os.path.dirname(save_ll_path), exist_ok=True)
    os.makedirs(os.path.dirname(save_params_path), exist_ok=True)

    ll_store = {
        "batch_id": [],
        "event_id": [],
        "sll_all_scaled": [],
        "tll_all_scaled": [],
        "int_lambda": [],
    }

    params_store = {
        "batch_id": [],
        "event_id": [],
        "inv_var": [],
        "s_diff": [],
        "his_location": [],
    }

    converted_param_keys = None
    event_offset = 0

    dataset_max = np.asarray(loader.dataset.max, dtype=np.float32)
    dataset_min = np.asarray(loader.dataset.min, dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for batch_idx, (st_x, st_y, _, _, _) in enumerate(loader):
            st_x = st_x.to(device)
            st_y = st_y.to(device)

            nll, sll_mean, tll_mean, sll_all, tll_all, converted_summary, converted_params, int_lambd, inv_var, s_diff, his_location, *_ = model(st_x, st_y)

            ref = scale_loader if scale_loader is not None else loader
            nll, sll_mean, tll_mean, sll_all, tll_all = scale_all(
                ref, nll, sll_mean, tll_mean, sll_all, tll_all, magnitude
            )

            batch_size = st_x.shape[0]
            # LL
            ll_store["batch_id"].append(np.full((batch_size,), batch_idx, dtype=np.int32))
            ll_store["event_id"].append(np.arange(event_offset, event_offset + batch_size, dtype=np.int64))
            ll_store["sll_all_scaled"].append(to_numpy(sll_all, array_dtype))
            ll_store["tll_all_scaled"].append(to_numpy(tll_all, array_dtype))
            ll_store["int_lambda"].append(to_numpy(int_lambd, array_dtype))

            # para
            params_store["batch_id"].append(np.full((batch_size,), batch_idx, dtype=np.int32))
            params_store["event_id"].append(np.arange(event_offset, event_offset + batch_size, dtype=np.int64))
            params_store["inv_var"].append(
                to_numpy(crop_tensor_by_seq_len(inv_var, seq_len), array_dtype)
            )
            params_store["s_diff"].append(
                to_numpy(crop_tensor_by_seq_len(s_diff, seq_len), array_dtype)
            )
            params_store["his_location"].append(
                to_numpy(crop_tensor_by_seq_len(his_location, seq_len), array_dtype)
            )

            if converted_param_keys is None:
                converted_param_keys = [k for k, v in converted_params.items() if v is not None]
                for k in converted_param_keys:
                    params_store[k] = []

            for k in converted_param_keys:
                v = converted_params[k]
                v = crop_tensor_by_seq_len(v, seq_len)
                params_store[k].append(to_numpy(v, array_dtype))

            event_offset += batch_size
                    
            # >>> Realse GPU tensor each batch
            del st_x, st_y
            del nll, sll_mean, tll_mean, sll_all, tll_all
            del converted_summary, converted_params, int_lambd, inv_var, s_diff, his_location


    # concatennate LL
    ll_final = {}
    for k, vlist in ll_store.items():
        if len(vlist) == 0:
            continue
        ll_final[k] = np.concatenate(vlist, axis=0)

    # concatennate para
    params_final = {}
    for k, vlist in params_store.items():
        if len(vlist) == 0:
            continue
        params_final[k] = np.concatenate(vlist, axis=0)

    params_final["scales"] = dataset_max
    params_final["bias"] = dataset_min
    params_final["seq_len"] = np.asarray([seq_len], dtype=np.int32)

    np.savez_compressed(save_ll_path, **ll_final)
    np.savez_compressed(save_params_path, **params_final)

    print(f"所有批次 log-likelihood 已保存到 {save_ll_path}")
    print(f"所有批次 parameters 已保存到 {save_params_path}")
