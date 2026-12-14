# Road-prior L2O replacement pilot

This isolated experiment implements the user's proposed `A_new = A + S * A`
update in the **decoder's** two factorized attention blocks. The official
repository source, original checkpoints, previous 50k evaluation and 75-scene
closed-loop results are not overwritten.

## Architecture

1. Keep the pretrained L2L update, including lane-edge features.
2. Compress its 512-dimensional lane features to 8 channels. Use the frozen
   lane output head to obtain coarse intermediate polylines, and bilinearly
   splat those features onto a 64x64 map spanning the normalized 64m field.
   Include centerline coverage and two tangent channels.
3. Encode that raster with small deep/shallow CNN branches. Average channels,
   apply a 3x3 convolution, and apply sigmoid to obtain a one-channel prior.
4. Use the frozen agent output head to predict coarse agent positions from
   current hidden features. Bilinearly sample the prior there and compute
   `A_new = A + sampled_prior * A`. No lane-to-agent cross attention is used
   in the replacement decoder blocks. Keep the L2O slot's original FFN.
5. Keep the pretrained agent-to-agent attention and lane-edge update.

The coarse positions/polylines are internal predictions, not ground-truth
coordinates. The module consumes no target map or target agent position.
The encoder and LDM remain unchanged. The encoder's original L2O is retained
to keep the pretrained latent space fixed; only decoder L2O is replaced in
this first pilot.

The CNN widths, feature splatting and coarse-position query are our adaptation
of the map-prior idea. This does not reproduce MapDiffuser's complete MCDG,
teacher, diffusion-distillation objective, MASR or six HD-map semantic layers.

## Controlled experiment

- Deterministic SHA256 sample ranking, one regular frame per original scene.
- Train: 1024 scenes; validation: 128 other training-split scenes; test: 256
  scenes from the official test split.
- Frozen pretrained encoder; cache posterior **means** (not fresh diffusion
  samples, and not stochastic posterior training).
- B0: pretrained decoder without fine-tuning.
- B1/control: fine-tune its original L2O layers only.
- B2/prior: fine-tune new map-prior branches and retained L2O FFNs only.
- Seeds 0, 1, 2; 200 optimizer steps each; batch size 4; AdamW lr 1e-4.
- Same batch order per seed across variants. Checkpoint selection uses only
  held-out validation normalized agent L1 + agent type cross entropy.
- Different trainable parameter counts are explicitly reported.
- Hash all frozen decoder parameters before/after training. Check the lane
  reconstruction metric against the pretrained decoder for every test scene.

## Metrics and scope

Scene-weighted vehicle position error (Euclidean MAE and RMSE, metres), heading
MAE (degrees), speed MAE (m/s), distance to reconstructed lane segments, fraction
with distance over 1.5m, all-agent type accuracy, and lane coordinate MAE.

Centerline distance is a proxy diagnostic, not road-boundary violation or a
traffic-law checker. Predictions are not clipped to improve regression errors.
The original preprocessing is used, including its normalized speed scale.

This experiment answers whether a literal multiplicative map-prior replacement
can preserve/improve decoder reconstruction. It cannot establish improvements
in diffusion generation, future dangerous interactions, or closed-loop safety.
Reusing the old fixed 75 environments would not test this generator change.

## Run and outputs

From the repository root:

```powershell
& D:\download_software\3anaconda\envs\scenario-dreamer\python.exe -u experiments\road_prior_l2o\study.py
```

`manifest.json` fixes selected source files. `encoded_cache.pt` fixes inputs.
`protocol.json` records the run settings. `progress.json` records current stage.
Each `{control,prior}_seedN` folder contains training history, the best decoder
checkpoint, validation/test metrics and per-scene test CSV.
`RESULTS.md`, `results.json`, and `comparison.csv` summarize completed runs.
`error.json`, if present, records an actual exception; an in-progress stage is
not itself a failure.
