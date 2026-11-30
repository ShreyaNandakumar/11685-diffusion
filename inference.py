import os 
import sys 
import argparse
import time
import numpy as np
import ruamel.yaml as yaml
import torch
import wandb 
import logging 
from logging import getLogger as get_logger
from tqdm import tqdm 
from PIL import Image
import torch.nn.functional as F

from torchvision import datasets, transforms
from torchvision.utils  import make_grid

from models import UNet, VAE, ClassEmbedder
from schedulers import DDPMScheduler, DDIMScheduler
from pipelines import DDPMPipeline
from utils import seed_everything, load_checkpoint

from train import parse_args

logger = get_logger(__name__)


def main():
    # parse arguments
    args = parse_args()
    
    # seed everything
    seed_everything(args.seed)
    device = torch.device(args.device)
    generator = torch.Generator(device="cpu" if device.type == "mps" else device)
    generator.manual_seed(args.seed)
    
    # setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    
    if args.ckpt is None:
        raise ValueError("Provide a trained checkpoint with --ckpt /path/to/checkpoint.")
    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    scheduler_class = DDIMScheduler if args.use_ddim else DDPMScheduler
    # TODO: instantiate scheduler_class using the configuration arguments.
    scheduler = scheduler_class(
        num_train_timesteps=args.num_train_timesteps,
        num_inference_steps=args.num_inference_steps,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        beta_schedule=args.beta_schedule,
        variance_type=args.variance_type,
        prediction_type=args.prediction_type,
        clip_sample=args.clip_sample,
        clip_sample_range=args.clip_sample_range,
    )
    scheduler = scheduler.to(device)
    
    # setup model
    logger.info("Creating model")
    # unet
    unet = UNet(input_size=args.unet_in_size, input_ch=args.unet_in_ch, T=args.num_train_timesteps, ch=args.unet_ch, ch_mult=args.unet_ch_mult, attn=args.unet_attn, num_res_blocks=args.unet_num_res_blocks, dropout=args.unet_dropout, conditional=args.use_cfg, c_dim=args.unet_ch)
    # preint number of parameters
    num_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    logger.info(f"Number of parameters: {num_params / 10 ** 6:.2f}M")
    
    # vae 
    vae = None
    if args.latent_ddpm:        
        vae = VAE()
        vae.init_from_ckpt('pretrained/model.ckpt')
        vae.requires_grad_(False).eval()
    # cfg
    class_embedder = None
    if args.use_cfg:
        # TODO: class embeder
        class_embedder = ClassEmbedder(args.unet_ch, n_classes=args.num_classes)
        
    # send to device
    unet = unet.to(device)
    if vae:
        vae = vae.to(device)
    if class_embedder:
        class_embedder = class_embedder.to(device)
        
    # load checkpoint
    load_checkpoint(unet, scheduler, vae=vae, class_embedder=class_embedder, checkpoint_path=args.ckpt)
    unet.eval()
    if class_embedder is not None:
        class_embedder.eval()
    
    # TODO: pipeline
    pipeline = DDPMPipeline(
        unet,
        scheduler,
        vae=vae,
        class_embedder=class_embedder,
    )
    pipeline._progress_bar_config = {"disable": True}

    
    logger.info("***** Running Infrence *****")

    # TODO: load validation images as reference batch
    validation_dir = os.path.join(
        os.path.dirname(os.path.normpath(args.data_dir)), "validation"
    )
    if not os.path.isdir(validation_dir):
        raise FileNotFoundError(f"Validation directory not found: {validation_dir}")
    pil_to_tensor = transforms.PILToTensor()
    validation_dataset = datasets.ImageFolder(
        validation_dir,
        transform=transforms.Compose([
            transforms.Resize((args.image_size, args.image_size)),
            pil_to_tensor,
        ]),
    )
    validation_loader = torch.utils.data.DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    if args.use_cfg and args.num_classes != 100:
        raise ValueError("CFG evaluation requires 100 classes and 50 images per class.")

    # TODO: using torchmetrics for evaluation, check the documents of torchmetrics
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.inception import InceptionScore

    # Keep metric networks on CUDA when available. CPU is more broadly supported
    # for evaluation when sampling with MPS.
    metric_device = device if device.type == "cuda" else torch.device("cpu")
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(metric_device)
    inception = InceptionScore(normalize=False).to(metric_device)
    
    # TODO: we run inference to generation 5000 images
    # TODO: with cfg, we generate 50 images per class 
    num_generated = 0
    sampling_seconds = 0.0
    preview = []
    if args.use_cfg:
        # generate 50 images per class
        batches = ((i, min(args.batch_size, 50 - start))
                   for i in range(args.num_classes)
                   for start in range(0, 50, args.batch_size))
    else:
        # generate 5000 images
        batches = ((None, min(args.batch_size, 5000 - start))
                   for start in range(0, 5000, args.batch_size))

    with tqdm(total=5000, desc="Generating images", unit="image") as progress:
        for label, batch_size in batches:
            sampling_start = time.perf_counter()
            gen_images = pipeline(
                batch_size=batch_size,
                num_inference_steps=args.num_inference_steps,
                classes=label,
                guidance_scale=args.cfg_guidance_scale if label is not None else None,
                generator=generator,
                device=device,
            )
            sampling_seconds += time.perf_counter() - sampling_start
            fake_images = torch.stack([pil_to_tensor(image) for image in gen_images])
            if args.sample_grid:
                if label is None:
                    preview.extend(fake_images[:16 - len(preview)])
                elif label == 10 * len(preview):
                    preview.append(fake_images[0])
            fake_images = fake_images.to(metric_device)
            fid.update(fake_images, real=False)
            inception.update(fake_images)
            num_generated += len(gen_images)
            progress.update(len(gen_images))

    if num_generated != 5000:
        raise RuntimeError(f"Expected 5000 generated images, got {num_generated}.")
    if preview:
        grid = make_grid(preview, nrow=4)
        transforms.ToPILImage()(grid).save(args.sample_grid)

    for real_images, _ in tqdm(validation_loader, desc="Validation features"):
        fid.update(real_images.to(metric_device), real=True)
    
    # TODO: compute FID and IS
    fid_score = fid.compute().item()
    is_mean, is_std = inception.compute()
    logger.info(f"Sampler: {scheduler_class.__name__}, steps: {args.num_inference_steps}, seed: {args.seed}")
    logger.info(f"Generated images: {num_generated}")
    logger.info(f"Reference images: {len(validation_dataset)}")
    logger.info(f"Sampling time: {sampling_seconds:.2f} seconds")
    logger.info(f"Sampling throughput: {num_generated / sampling_seconds:.4f} images/second")
    logger.info(f"FID: {fid_score:.6f}")
    logger.info(f"IS: {is_mean.item():.6f} +/- {is_std.item():.6f}")
    
        
    


if __name__ == '__main__':
    main()
