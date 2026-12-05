"""Smoke test: run the full Scenario Dreamer generation path (sampling + AE decode +
visualization) with an untrained LDM, to validate the code path before the 12.4 GB
pretrained LDM checkpoint finishes downloading.

Usage (Windows, after scripts\\env_win.bat):
    python scripts/smoke_test_generate.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
torch.set_float32_matmul_precision('medium')

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from models.scenario_dreamer_ldm import ScenarioDreamerLDM
from utils.train_helpers import set_latent_stats
from cfgs.config import CONFIG_PATH

import pytorch_lightning as pl


def main():
    with initialize_config_dir(version_base=None, config_dir=CONFIG_PATH):
        cfg = compose(config_name="config",
                      overrides=["dataset_name=waymo", "model_name=ldm",
                                 "ldm.model.num_l2l_blocks=3"])
    dataset_name = cfg.dataset_name.name
    cfg_ae = cfg.ae
    cfg = cfg.ldm
    OmegaConf.set_struct(cfg, False)
    OmegaConf.set_struct(cfg_ae, False)
    cfg.dataset_name = dataset_name
    cfg_ae.dataset_name = dataset_name
    OmegaConf.set_struct(cfg, True)
    OmegaConf.set_struct(cfg_ae, True)

    pl.seed_everything(0, workers=True)
    cfg = set_latent_stats(cfg)

    print("building LDM (random weights) + loading pretrained autoencoder ...")
    model = ScenarioDreamerLDM(cfg, cfg_ae).to('cuda')
    n_params = sum(p.numel() for p in model.diff_model.parameters())
    print(f"diffusion model params: {n_params/1e6:.1f} M")

    viz_dir = os.path.join(os.environ.get("PROJECT_ROOT", "."), "viz_smoke_test")
    os.makedirs(viz_dir, exist_ok=True)
    model.eval()
    model.generate(
        mode='initial_scene',
        num_samples=2,
        batch_size=1,
        cache_samples=False,
        visualize=True,
        conditioning_path=None,
        cache_dir=tempfile.mkdtemp(),
        viz_dir=viz_dir,
        save_wandb=False,
        return_samples=False,
    )
    print("SMOKE TEST OK ->", viz_dir)


if __name__ == "__main__":
    main()
