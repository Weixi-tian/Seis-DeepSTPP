# train.py
import os

# Set the cuBLAS workspace before importing PyTorch.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import math
import torch 
import torch.nn as nn
from tqdm.auto import tqdm
from omegaconf import OmegaConf
from tabulate import tabulate
from pprint import pprint
import uuid
import warnings
warnings.filterwarnings("ignore")

from utils import create_dataset,build_kde_from_etas, boundary_km, temporal_scale,mag_scale, mag_min_max, scale_ll, save_ckpt, load_ckpt,\
                    set_seed, make_worker_init_fn,now_time,parse_args, save_results,output_params, plot_loss_curve, build_forecast_extra
from data import make_loader
from layers import DeepSTPointProcess

def train_one_epoch(model, loader, optimizer, device, epoch,  scale_loader = None, magnitude = False, use_project = False):
    model.train()
    meter = {"loss": 0.0, "tll": 0.0, "sll": 0.0, "n": 0}

    pbar = tqdm(loader, desc=f"{now_time()}  Epoch {epoch:01d}", unit="batch",)
    for st_x, st_y, _, _, _ in pbar:
        st_x, st_y = st_x.to(device), st_y.to(device)
        optimizer.zero_grad() # clean the gradients
        nelbo, sll, tll, sll_all, tll_all, para_summary,*_  = model(st_x, st_y) 
        nelbo.backward() # backpropagation
        optimizer.step() # update the parameters

        if use_project:
            with torch.no_grad():
                model.project()
        
        # calculate the mean value by weight(batch_size)
        B = st_x.shape[0]
        meter["loss"] += float(nelbo.detach().cpu()) * B
        meter["tll"] += float(tll.detach().cpu()) * B
        meter["sll"] += float(sll.detach().cpu()) * B
        meter["n"] += B

    for k in ("loss", "tll", "sll"): 
        meter[k] /= max(1, meter["n"])

    # using scale_loader to compute the scaling factor
    ref = scale_loader if scale_loader is not None else loader
    meter["loss"], meter["sll"], meter["tll"] = scale_ll(ref, meter["loss"], meter["sll"], meter["tll"], magnitude)

    meter["para_summary"] = para_summary

    return meter


@torch.no_grad()
def evaluate(model, loader, device, epoch,  scale_loader = None, magnitude = False):
    model.eval()
    meter = {"loss": 0.0, "tll": 0.0, "sll": 0.0, "n": 0}

    for st_x, st_y, _, _, _ in loader:
        st_x, st_y = st_x.to(device), st_y.to(device)
        nelbo, sll, tll, sll_all, tll_all, para_summary, *_  = model(st_x, st_y) 

        B = st_x.shape[0]
        meter["loss"] += float(nelbo.detach().cpu()) * B
        meter["tll"] += float(tll.detach().cpu()) * B
        meter["sll"] += float(sll.detach().cpu()) * B
        meter["n"] += B

    for k in ("loss", "tll", "sll"): 
        meter[k] /= max(1, meter["n"])

    # using scale_loader to compute the scaling factor
    ref = scale_loader if scale_loader is not None else loader
    meter["loss"], meter["sll"], meter["tll"] = scale_ll(ref, meter["loss"], meter["sll"], meter["tll"], magnitude)

    meter["para_summary"] = para_summary

    return meter

def main():
    args = parse_args()

    # load config
    config = OmegaConf.load(f"{args.config}.yaml")
    config_name = os.path.splitext(os.path.basename(args.config))[0]
    
    # update checkpoint path with a unic number
    checkpoint_dir = config.train.checkpoint.path
    run_id = uuid.uuid4().hex
    new_path = (f"{checkpoint_dir}/{run_id}.pt")
    config.train.checkpoint.path = str(new_path)
    stable_ckpt_path = config.output.ll_value_path.replace(
        "outputs/loglikelihood_mean/", "outputs/checkpoints/"
    ).replace(".json", "_latest_best.pt")
    if args.eval_output_dir:
        for key, subdir in (
            ("ll_value_path", "loglikelihood_mean"),
            ("ll_value_each_event", "loglikelihood"),
            ("params_each_event", "params"),
        ):
            config.output[key] = os.path.join(
                args.eval_output_dir, subdir, os.path.basename(config.output[key])
            )

    # set random seed
    # config.seed_everything = 1553
    seed_everything =config.seed_everything
    set_seed(seed_everything)

    # ============== Reproduce the published results ==============
    # The published models were trained using non-deterministic operations.
    # Therefore, disable deterministic algorithms for evaluation.
    # For all other runs, enable deterministic algorithms.
    if args.eval_only:
        torch.use_deterministic_algorithms(False)

    #for dataloader workers
    g = torch.Generator(device='cpu')
    g.manual_seed(seed_everything)
    worker_init = make_worker_init_fn(seed_everything)

    # set device 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # load dataset
    datasets = create_dataset(
        path = config.catalog.path,
        Mcut = config.catalog.Mcut,
        lookback= config.data.seq_len,
        auxiliarystart = config.catalog.auxiliary_start,
        trainstart = config.catalog.train_nll_start,
        valstart = config.catalog.val_nll_start,
        teststart= config.catalog.test_nll_start,
        testend = config.catalog.test_nll_end,
        magnitude= config.data.magnitude,
        auxiliary = config.catalog.auxiliary,
    )

    # create train/val/test dataloader
    sliding_train = make_loader(
        datasets['train'],
        batch_size = config.data.batch_size,
        seq_len = config.data.seq_len,
        stride= config.data.stride,
        num_workers= config.data.num_workers,
        generator = g,
        worker_init_fn = worker_init,
        shuffle = True,
        )
    
    sliding_val = make_loader(
        datasets['val'],
        sliding_train.dataset.min,
        sliding_train.dataset.max,
        batch_size = config.data.batch_size,
        seq_len = config.data.seq_len,
        stride= config.data.stride,
        num_workers= config.data.num_workers,
        generator = g,
        worker_init_fn = worker_init,
        shuffle = False,
        )
    
    sliding_test = make_loader(
        datasets['test'],
        sliding_train.dataset.min,
        sliding_train.dataset.max,
        batch_size = config.data.batch_size,
        seq_len = config.data.seq_len,
        stride= config.data.stride,
        num_workers= config.data.num_workers,
        generator = g,
        worker_init_fn = worker_init,
        shuffle = False,
        )
    
    # compute boundary_km and temporal scales  for train dataset
    boundary_km_sliding_train = boundary_km(sliding_train)
    temporal_scale_sliding_train = temporal_scale(sliding_train, config.data.magnitude)
    mag_scale_sliding_train = mag_scale(sliding_train, config.data.magnitude)
    mag_min_sliding_train, mag_max_sliding_train = mag_min_max(sliding_train, config.data.magnitude)
    print(f"Boundary km (sliding train): {boundary_km_sliding_train:.4f}")
    print(f"Temporal scale (sliding train): {temporal_scale_sliding_train:.4f}")
    if mag_scale_sliding_train is not None:
        print(f"Mag scale (sliding train): {mag_scale_sliding_train:.4f}")
    else:
        print("Mag scale (sliding train): Not available (no magnitude dimension)")

    # input the st_Y location for kde 
    train_target_coords = sliding_train.dataset.st_Y[:,0,:2].clone().float()

    # Initialize model 
    model = DeepSTPointProcess(config,
                               boundary_km = boundary_km_sliding_train,
                               temporal_scale = temporal_scale_sliding_train, 
                               mag_scale = mag_scale_sliding_train, 
                               mag_min = mag_min_sliding_train,
                               mag_max = mag_max_sliding_train,
                               prob_path=config.data.kde_path,
                               sliding_train=sliding_train,
                               target_coords=train_target_coords).to(device)
    print("DeepSTPP Model Structure:\n", model)

    # optimizer and scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr = config.model.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size = config.model.step_size, gamma = config.model.gamma)
    
    # early stopping parameters
    best_val = float("inf")
    patience, bad  = config.train.early_stopping.patience, config.train.early_stopping.bad
    history = []

    if not args.eval_only:
        forecast_extra = build_forecast_extra(
            config,
            sliding_train.dataset,
            boundary_km_sliding_train,
            temporal_scale_sliding_train,
            mag_scale_sliding_train,
            mag_min_sliding_train,
            mag_max_sliding_train,
            train_target_coords,
        )
        for epoch in range(config.train.max_epochs):

            train = train_one_epoch(model, sliding_train, optimizer, device, epoch = epoch, 
                                     scale_loader = sliding_train, magnitude = config.data.magnitude, use_project = False)
            # —— 聚合整個 epoch 的統計 —— #
            model.eval()

            val = evaluate(model, sliding_val, device, epoch = epoch,
                           scale_loader = sliding_train, magnitude = config.data.magnitude)
            train_t_loss = -train["tll"]
            train_s_loss = -train["sll"]
            val_t_loss = -val["tll"]
            val_s_loss = -val["sll"]

            history.append({
                "epoch": int(epoch),
                "train_nll": float(train["loss"]),
                "val_nll": float(val["loss"]),
                "train_tll": float(train["tll"]),
                "val_tll": float(val["tll"]),
                "train_sll": float(train["sll"]),
                "val_sll": float(val["sll"]),
                "train_t_loss": float(train_t_loss),
                "val_t_loss": float(val_t_loss),
                "train_s_loss": float(train_s_loss),
                "val_s_loss": float(val_s_loss),
            })

            print(" " + "val para_summary:")
            pprint(val["para_summary"], sort_dicts=False, width=100)
            
            print(
                f"{' '}train nll={train['loss']:.4f} (tll={train['tll']:.4f}, sll={train['sll']:.4f}, "
                f"t_loss={train_t_loss:.4f}, s_loss={train_s_loss:.4f})\n"
                f"{' ' }val   nll={val['loss']:.4f} (tll={val['tll']:.4f}, sll={val['sll']:.4f}, "
                f"t_loss={val_t_loss:.4f}, s_loss={val_s_loss:.4f})")

            # early stopping
            if val["loss"] < best_val:
                best_val = val["loss"]
                bad = 0
                save_ckpt(config.train.checkpoint.path, epoch, model, optimizer, scheduler, best_val, extra=forecast_extra)
                save_ckpt(stable_ckpt_path, epoch, model, optimizer, scheduler, best_val, extra=forecast_extra)
            else:
                bad += 1

            if bad >= patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs).")
                break
            
            # optimizer step
            scheduler.step()

        load_path = stable_ckpt_path
        print(f"[Best checkpoint, random path] {config.train.checkpoint.path}")
        print(f"[Best checkpoint, stable path] {stable_ckpt_path}")

    else:
        load_path = args.ckpt_path if args.ckpt_path is not None else stable_ckpt_path
        print(f"[Eval only] loading checkpoint from {load_path}")
        if not os.path.exists(load_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {load_path}. "
                "Run training first, or pass --ckpt_path explicitly."
            )

    # testing (best model)
    best_epoch, best_val = load_ckpt(load_path, model, map_location = device)
    print(f"\n[Loaded best checkpoint] epoch={best_epoch}, best_val={best_val:.6f}")
    eval_epoch = best_epoch if args.eval_only else epoch
    val_stats = evaluate(model, sliding_val, device, epoch=eval_epoch, 
                              scale_loader = sliding_train, magnitude = config.data.magnitude)
    test_stats = evaluate(model, sliding_test, device, epoch=eval_epoch, 
                          scale_loader = sliding_train, magnitude = config.data.magnitude)

    # show val/test results 
    row = [{"split": "val", "best_epoch":best_epoch,"nll":val_stats["loss"], "tll": val_stats["tll"], "sll":val_stats["sll"]},
           {"split": "test", "best_epoch":best_epoch,"nll":test_stats["loss"], "tll": test_stats["tll"], "sll":test_stats["sll"]}]
    print("\n=========  Validation/Test Results =========")
    print(tabulate(row, headers="keys", tablefmt="github", floatfmt=".4f"),'\n')

    # save test log-likelihood results
    save_results(config.output.ll_value_path, row)

    # plot the loss curves
    plot_path = config.output.ll_value_path.replace(
        "outputs/loglikelihood_mean/", "outputs/loss_curves/"
    ).replace(".json", "_loss.png")

    if history:
        plot_loss_curve(plot_path, history)
    else:
        print("Skip plotting loss curve in eval_only mode because no training history was generated.")
    
    # save params and log-likelihood of each events (False for testing)
    output_param = True
    if output_param == True:
        output_params(model, sliding_train, device,
        config.output.ll_value_each_event + "_train.npz",
        config.output.params_each_event + "_train.npz",
        config.data.seq_len,
        config.data.magnitude,
        scale_loader=sliding_train)

        output_params(model, sliding_val,device,
        config.output.ll_value_each_event + "_val.npz",
        config.output.params_each_event + "_val.npz",
        config.data.seq_len,
        config.data.magnitude,
        scale_loader=sliding_train)

        output_params(model, sliding_test, device,
                    config.output.ll_value_each_event + "_test.npz",
                    config.output.params_each_event + "_test.npz",
                    config.data.seq_len, 
                    config.data.magnitude, 
                    scale_loader = sliding_train)

if __name__ == "__main__":
    main()
