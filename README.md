# IDL Fall 2026 - Guided Project: Diffusion

**Midterm report:** October 23, 2026  
**Final report:** TBD

There is no Kaggle competition or CSV submission this semester. Evaluate locally and include FID and IS results in your report.

# Setup and scaffold checks

Use Python 3.12 and create an isolated environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_provided_components.py' -v
python -m unittest discover -s tests -p 'test_vae_checkpoint.py' -v
```

The tests use small synthetic inputs on CPU. They need no dataset, pretrained weights, GPU, or W&B login. They check the provided code and command-line setup; they do not implement or grade DDPM, DDIM, VAE, CFG, or FID/IS exercises.

For setup help, run `python train.py --help` or `python inference.py --help`. Some checks in `test_entrypoints.py` target the original unfinished scaffold and expect the completed entrypoints to stop at old TODO boundaries.

# Starter Code Usage

The commands below apply **after completing the relevant TODOs**. CUDA is selected when available; use `--device cpu` for small debugging runs. Full training is intended for a GPU. Set `WANDB_MODE=disabled` to run without a W&B account.

**Training**

```
python train.py --config configs/ddpm.yaml
```

**Inference and Evaluating**

```
python inference.py --config configs/ddpm.yaml --ckpt /path/to/checkpoint
```

# 1. Download the data

Please first download the data from here: https://drive.google.com/drive/u/0/folders/1Hr8LU7HHPEad8ALmMo5cvisazsm6zE8Z

Create the data directory and extract the archive with

```
mkdir -p data
tar -xvf imagenet100_128x128.tar.gz -C data
```

# 2. Implementing DDPM from Scratch

This homework will start from implementing DDPM from scratch.

We provide the basic code structure for you and you will be implementing the following modules (by filling all TODOs):

```
1. pipelines/ddpm.py
2. schedulers/scheduling_ddpm.py
3. train.py
4. configs/ddpm.yaml
```

A very basic U-Net architecture is provided to you, and you will need to improve the architecture for better performance.

# 3. Implementing DDIM

Implement the DDIM from scratch:

```
1. schedulers/scheduling_ddim.py
2. create a config with ddim by setting use_ddim to True
```

**NOTE: you need to set use_ddim to TRUE**

Pass `--use_ddim true` to `inference.py` with the same trained checkpoint used for DDPM. Use equal step counts to compare the samplers at matched cost, and try fewer DDIM steps to measure speed versus quality.

# 4. Implementing Latent DDPM

Implement the Latent DDPM.

The VAE modules are provided. The pretrained VAE checkpoint is an external prerequisite.

[Download the pretrained VAE checkpoint](https://drive.google.com/file/d/1KSdtgHVOADazaZE2XflA61zw97iTKiRe/view) and save it as `pretrained/model.ckpt` (create the `pretrained` directory if needed). The checkpoint is not included in this package. Latent DDPM training and inference require it.

If the download is named `Model.ckpt`, rename it to lowercase `model.ckpt` when placing it in `pretrained/`.

You need to implement:

```
1. models/vae.py
2. train.py with vae related stuff
3. pipelines/ddpm.py with vae related stuff
```

**NOTE: you need to set latent_ddpm to TRUE**

# 5. Implementing CFG

Implement CFG

```
1. models/class_embedder.py
2. train.py with cfg related stuff
3. pipelines/ddpm.py with cfg related stuff
```

**NOTE: you need to set use_cfg to TRUE**

# 6. Evaluation

Complete the evaluation TODOs in `inference.py`, then run:

```bash
python inference.py --config configs/ddpm.yaml --ckpt /path/to/checkpoint
```

Generate 5,000 images. With classifier-free guidance, generate 50 images for each of the 100 classes. Without classifier-free guidance, generate 5,000 unconditional images.

Use `torchmetrics` to compute FID against the validation images and IS on the generated images. Include results for DDPM, DDPM + DDIM, latent DDPM, latent DDPM with CFG, and your advanced techniques in the report.

# Final experiment runs

Run these commands from the project root on approved project compute. The VAE checkpoint is needed before starting the latent runs. Each run writes a reusable `config.yaml` and its checkpoints under `outputs/`.

```bash
export WANDB_MODE=disabled
python train.py --device cuda --output_dir outputs --run_name pixel
python train.py --device cuda --output_dir outputs --run_name latent --latent_ddpm true
python train.py --device cuda --output_dir outputs --run_name latent-cfg --latent_ddpm true --use_cfg true
python train.py --device cuda --output_dir outputs --run_name latent-cfg-cosine --latent_ddpm true --use_cfg true --beta_schedule cosine
```

For each run, set `run_dir` to its actual output folder and `checkpoint` to the checkpoint you want to evaluate. Use the run's config so the model and scheduler settings match the checkpoint.

```bash
python inference.py --device cuda --config "$run_dir/config.yaml" --ckpt "$checkpoint" \
  --num_inference_steps 200 --sample_grid "$run_dir/ddpm.png" 2>&1 | tee "$run_dir/ddpm.log"
python inference.py --device cuda --config "$run_dir/config.yaml" --ckpt "$checkpoint" \
  --use_ddim true --num_inference_steps 50 --sample_grid "$run_dir/ddim.png" 2>&1 | tee "$run_dir/ddim.log"
```

Evaluate the pixel checkpoint with both samplers and evaluate the three latent variants with matching sampler settings. Match the seeds, image resolution, data split, and optimization budget for the linear versus cosine comparison. Record step count, 5,000-image FID, IS mean and standard deviation, and generation time. Generation time excludes metric computation. The optional CFG grid shows one image from every tenth class. Compare the existing 64×64 baseline results separately from 128×128 runs.

The cosine schedule follows [Nichol and Dhariwal (2021), Section 3.2](https://proceedings.mlr.press/v139/nichol21a.html). It changes the forward noise levels used during training, so train it from scratch and evaluate its own checkpoint.

# 7. Deliverables

Submit your report and code, including local evaluation results. The midterm report is due **October 23, 2026** and covers DDPM and DDIM implementation and results. The final report is due **TBD** and covers all components and exploration. See the project writeup for the full requirements.
