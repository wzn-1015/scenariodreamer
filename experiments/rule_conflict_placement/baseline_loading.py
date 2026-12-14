"""Exact configuration/loading functions archived from the baseline driver.

No generation, evaluation, simulation or training entry point is included.
Only mmap/meta construction, strict full checkpoint assignment and published EMA
installation are performed when load_inference_ldm is explicitly called.
"""
import contextlib
import os
import warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for key in ('PROJECT_ROOT', 'SCRATCH_ROOT', 'DATASET_ROOT', 'PYTHONPATH'):
    os.environ[key] = ROOT.as_posix()
os.environ.update(MPLBACKEND='Agg', WANDB_MODE='disabled', PYTHONUTF8='1')
os.chdir(ROOT)

def config(overrides=()):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "cfgs")):
        cfg = compose(config_name="config", overrides=list(overrides))
    OmegaConf.resolve(cfg)
    return cfg

def load_inference_ldm(cfg):
    """Load exact published EMA weights with mmap, avoiding optimizer state.

    Meta construction avoids allocating a second 647M-parameter CPU model. Every
    parameter/buffer is then assigned from the full official state_dict with
    strict=True. The official generate() context normally substitutes these EMA
    tensors temporarily; here they are installed once for inference only.
    """
    import torch
    from models.scenario_dreamer_ldm import ScenarioDreamerLDM
    from models.scenario_dreamer_autoencoder import ScenarioDreamerAutoEncoder
    from utils.train_helpers import set_latent_stats
    from omegaconf import OmegaConf
    from unittest.mock import patch
    OmegaConf.set_struct(cfg.ldm, False)
    OmegaConf.set_struct(cfg.ae, False)
    cfg.ldm.dataset_name = cfg.ae.dataset_name = "waymo"
    cfg.ldm = set_latent_stats(cfg.ldm)
    path = ROOT / "checkpoints/scenario_dreamer_ldm_large_waymo/last.ckpt"
    checkpoint = torch.load(str(path), map_location="cpu", mmap=True, weights_only=False)
    # Keep diffusion schedule buffers on CPU: its constructor uses numpy.
    # Only neural-network parameters are initialized on meta.
    register_parameter = torch.nn.Module.register_parameter
    def register_meta(module, name, parameter):
        if parameter is not None:
            parameter = torch.nn.Parameter(parameter.to("meta"), requires_grad=parameter.requires_grad)
        return register_parameter(module, name, parameter)
    try:
        torch.nn.Module.register_parameter = register_meta
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
            # The complete LDM state_dict includes all autoencoder weights;
            # avoid Lightning trying to move an intermediate meta AE to CPU.
            with patch.object(ScenarioDreamerAutoEncoder, "load_from_checkpoint",
                              classmethod(lambda cls, path, cfg, **kwargs: cls(cfg))):
                model = ScenarioDreamerLDM(cfg=cfg.ldm, cfg_ae=cfg.ae)
    finally:
        torch.nn.Module.register_parameter = register_parameter
    model.load_state_dict(checkpoint["state_dict"], strict=True, assign=True)
    ema = checkpoint["ema_state_dict"]["shadow_params"]
    params = list(model.diff_model.parameters())
    if len(ema) != len(params):
        raise RuntimeError("EMA parameter count mismatch")
    for parameter, averaged in zip(params, ema):
        if parameter.shape != averaged.shape:
            raise RuntimeError("EMA parameter shape mismatch")
        parameter.data = averaged
    model.ema = type("InstalledEMA", (), {"average_parameters": lambda self: contextlib.nullcontext()})()
    if any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers()):
        raise RuntimeError("Uninitialized meta tensor remains")
    model = model.to("cuda").eval()
    print("Loaded full official state_dict strictly and installed official EMA parameters.", flush=True)
    return model
