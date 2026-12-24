# Experiment notes

## What was measured

The unit of comparison is a track. Seeds 8000 through 8011 were set aside for testing. The controls, camera observations and rewards all come from Gymnasium CarRacing-v3. The input is a bicubic resize from 96 × 96 to 64 × 64 with RGB intensities divided by 255. Simulated time advances by 20 ms per control.

The saved epoch-10 VAE and five-epoch deterministic LSTM loaded with strict parameter matching. Re-encoding all 1,000 frames of archived episode 99 reproduced the stored means within 0.000001. The saved LSTM had 308,256 parameters. Its one-step error on that episode with observed states supplied throughout was 0.0000331. The historical training split is unverified, so this is a compatibility check. Final results use newly simulated tracks.

The [saved archive diagnostic](results/archive_summary.json) explains the two evaluation conditions. Across 100 original episodes, the average squared change in the VAE means was 0.02153 across the first 49 transitions and 0.00001486 from frame 100 onward. The opening camera zoom and largely stationary random drives could distort a single pooled score.

## Forecast protocol

- Each test track has a random drive and a moving drive from a geometric steering rule. Each has 30 anchors at frames 100, 130, …, 970. For each anchor, the recurrent state starts at zero. Thirty-one observed transitions warm it up. Starting with the last observed state, the model uses ten known actions and feeds back its own predictions. Predictions are scored at steps 1, 5 and 10.
- The stored errors average squared differences over the 32 latent coordinates or all normalized RGB channels. The VAE reconstruction of the real future is a diagnostic that uses future information. The two image panels use windows near the 50th and 90th percentiles of actual ten-step latent change, ranked independently of model error.
- The shifted-action check rotates the 30 future control sequences by 15 windows within the same drive while preserving each history. It measures sensitivity against recorded outcomes. Estimating a causal response to steering would require branching the simulator from the same state.
- The MDN uses a 256-unit LSTM, five independent Gaussian mixture components per coordinate and training-only input and increment scales. It optimizes negative log likelihood of the next latent mean. Forecasts recursively use the mixture mean. Sampling is available in [mixture.py](src/wm2018/mixture.py). [Likelihood](results/likelihood.csv) is reported per latent dimension, in nats, with the scale correction included.
- The frozen VAE predates this study. The MDN saw archived episodes 0–89 and 20 new perturbed drives, seeds 1000–1019. Validation used episodes 90–99 and seeds 1020–1023. There were 109,890 available training transitions. Training used contiguous 32-transition chunks with changing offsets, batches of 96, seed 1224, Adam and gradient clipping at 1. The rate was 0.002 for nine epochs and 0.0006 for five. Epoch 13 minimized the equally weighted validation losses of the two groups.

## Controller protocol

The [demonstrator](src/wm2018/tracks.py) uses track geometry, orientation and velocity. Its clean action labels supervise the controllers on 20,000 frames from the 20 perturbed training drives. Each label is computed before the perturbation. The hidden state is updated with the executed action, so the inputs to the next control reflect what really happened.

At evaluation, an affine map predicts three controls from pixels encoded by the frozen VAE, optionally concatenated with the previous recurrent output. Steering is clipped to [−1, 1], gas and brake to [0, 1]. Each episode starts with zero memory. The random-memory model uses the same 256 hidden units and input normalization, with fresh weights from seed 1337. Only the readout is trained for that comparison.

The ridge penalty minimizes mean normalized action RMSE across the four validation drives. The selected values were 30 for vision and learned memory and 3 for random memory. [Fit errors](results/controller_fit.csv) and [short development runs](results/driving_dev.csv) use separate logs. Seeds 2000–2003 were used for 500-step development runs. Final returns are undiscounted sums over complete test episodes. Intervals resample the 12 paired track differences 10,000 times using seed 22124. Variation across training seeds remains unmeasured.

## Reproducing the work

The public evaluation runs without the original Drive archive. See [the quick start](README.md#run-locally). The full benchmark creates 24 trajectories and drives three agents on 12 tracks each. Allow about 500 MB of local scratch space. Use a fresh output directory for each run. CPU math and simulator differences can change trajectories across machines.

The original training archive stays private. The following commands generate a fresh set with seeded controls, reuse the published VAE and fit new dynamics and policies. Different collected actions will change the fitted weights. Run from the repository root in a fresh working directory for outputs.

```bash
python -c "from src.data.collect import collect_dataset; collect_dataset(100, 'run/fresh/data', workers=3)"
python -c "from src.data.encode_dataset import encode_dataset; encode_dataset('run/fresh/data','weights/vae_epoch_10.pt','run/fresh/latent')"
python -m src.training.train_rnn --archive run/fresh/latent --output run/fresh/models/rnn_epoch_5.pt
python -m src.wm2018.tracks --run run/fresh --workers 3
python -m src.wm2018.train --run run/fresh --archive run/fresh/latent --vae weights/vae_epoch_10.pt
python -m src.wm2018.controller --run run/fresh
python -m src.wm2018.drive --run run/fresh --vae weights/vae_epoch_10.pt --workers 3
```

For the fresh forecast comparison, copy the two published VAE parts into the new models directory and evaluate the new checkpoints together.

```bash
python -c "from pathlib import Path; import shutil; [shutil.copy(p,'run/fresh/models') for p in Path('weights').glob('vae_epoch_10.pt.*')]"
python -m src.wm2018.evaluate --run run/fresh --checkpoints run/fresh/models
python -m src.wm2018.summary --run run/fresh
python -c "from src.wm2018.figures import publish; publish('run/fresh','run/fresh/figures')"
```

The original [VAE notebook](notebooks/VAE_final.ipynb) is preserved for historical training context. It uses personal Drive paths. Use the [forecast notebook](notebooks/Drive_and_predict.ipynb) for the standalone release. The published checkpoints contain inference tensors and model metadata. Optimizer state has been removed. Use [SHA256SUMS](weights/SHA256SUMS) to verify the files.

## References

- Ha and Schmidhuber, [World Models](https://worldmodels.github.io/), 2018.
- Farama Foundation, [CarRacing environment and action space](https://gymnasium.farama.org/environments/box2d/car_racing/).
