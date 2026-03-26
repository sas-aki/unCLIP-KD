"""
Sampling functions for unCLIP image generation.
Provides the core unclip_sampling function used to generate synthetic
training images conditioned on CLIP image embeddings.
"""

import torch
from torch import Tensor
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm

from sampling_functions import encode, encode_image, encode_prompt, prepare_latents


CLIP_IMAGE_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_IMAGE_STD = [0.26862954, 0.26130258, 0.27577711]


def denormalize_clip_image(tensor_image: torch.Tensor, mean, std) -> torch.Tensor:
    """
    Reverse CLIP image normalization, mapping tensor values back to approximately [0, 1].

    Args:
        tensor_image: (B, C, H, W) or (C, H, W) tensor
        mean: normalization mean values
        std: normalization std values
    """
    if not isinstance(mean, torch.Tensor):
        mean = torch.tensor(mean, device=tensor_image.device)
    if not isinstance(std, torch.Tensor):
        std = torch.tensor(std, device=tensor_image.device)

    if tensor_image.ndim == 4:
        mean = mean.view(1, -1, 1, 1)
        std = std.view(1, -1, 1, 1)
    elif tensor_image.ndim == 3:
        mean = mean.view(-1, 1, 1)
        std = std.view(-1, 1, 1)
    else:
        raise ValueError("Input tensor must have 3 or 4 dimensions")

    denormalized_image = tensor_image * std + mean
    denormalized_image = torch.clamp(denormalized_image, 0.0, 1.0)
    return denormalized_image


@torch.no_grad()
def unclip_sampling(
    pipe,
    images: Tensor,
    prompt: str,
    num_inference_steps: int,
    batch_size: int,
    device: str,
    num_samples: int = 1,
    guidance_scale: float = 3.5,
    noise_level: int = 0,
    output_type: str = "image",
    prefix="",
    height: int = None,
    width: int = None,
    strength: float = 1.0,
) -> np.ndarray:
    """
    Generate images using Stable unCLIP (image-conditioned generation).

    Encodes input images via CLIP image encoder, applies noise conditioning,
    and generates new images through the diffusion process.

    Args:
        pipe: StableUnCLIPImg2ImgPipeline instance
        images: Input image tensor (B, C, H, W)
        prompt: Text prompt (usually empty string)
        num_inference_steps: Number of diffusion steps
        batch_size: Batch size
        device: Device string
        num_samples: Number of samples per image
        guidance_scale: Classifier-free guidance scale
        noise_level: Noise level for image embeddings
        output_type: Output format ("image" or "latent")
        prefix: Prefix for progress logging
        height: Output image height
        width: Output image width
        strength: Strength of generation (1.0 = full generation, 0.0 = no change)

    Returns:
        Tuple of (generated_images, conditional_image_embeddings)
    """
    do_classifier_free_guidance = guidance_scale > 0.0
    height = height or pipe.unet.config.sample_size * pipe.vae_scale_factor
    width = width or pipe.unet.config.sample_size * pipe.vae_scale_factor

    if batch_size != images.shape[0]:
        print(f"Warning: batch_size {batch_size} does not match images shape {images.shape[0]}. "
              f"Using images shape as batch size.")
        batch_size = images.shape[0]

    # Encode text prompt
    prompt_embeds, uncond_prompt_embeds = encode_prompt(
        pipe, prompt, batch_size, device, num_samples, do_classifier_free_guidance)
    if do_classifier_free_guidance:
        prompt_embeds = torch.cat([prompt_embeds, uncond_prompt_embeds])

    # Encode image to CLIP embedding
    image_embeds = encode_image(
        pipe, images, device, batch_size, num_samples,
        do_classifier_free_guidance, noise_level, None)
    image_embeds = image_embeds.to(device, dtype=prompt_embeds.dtype)

    # Set up scheduler
    pipe.scheduler.set_timesteps(num_inference_steps=num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps

    # Calculate start step based on strength
    start_step = int(num_inference_steps * (1.0 - strength))
    start_timestep = timesteps[start_step]
    loop_timesteps = timesteps[start_step:]

    model_dtype = pipe.unet.dtype

    # Prepare initial latents from source image (img2img approach)
    image_structure_latent = denormalize_clip_image(images, CLIP_IMAGE_MEAN, CLIP_IMAGE_STD)
    if images.shape[2] != height or images.shape[3] != 768:
        image_structure_latent = F.interpolate(
            image_structure_latent, size=(768, 768), mode='bicubic', align_corners=False
        )
    image_structure_latent = image_structure_latent.to(device, dtype=model_dtype)
    init_latents = encode(pipe, image_structure_latent, device)
    if num_samples > 1:
        init_latents = init_latents.repeat_interleave(num_samples, dim=0)
    noise = torch.randn_like(init_latents)
    latents = pipe.scheduler.add_noise(init_latents, noise, start_timestep)

    # Denoising loop
    print(f"{prefix}: Sampling Images for {num_inference_steps} steps...")
    for i, t in enumerate(pipe.progress_bar(loop_timesteps)):
        latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
        latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

        with torch.no_grad():
            noise_pred = pipe.unet(
                latent_model_input, t,
                encoder_hidden_states=prompt_embeds,
                class_labels=image_embeds,
                return_dict=False
            )[0]

        if do_classifier_free_guidance:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    # Decode latents to images
    if not output_type == "latent":
        images = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
    else:
        images = latents

    images = images.cpu().detach()
    images = pipe.image_processor.postprocess(images, output_type=output_type)

    # Extract conditional embeddings
    conditional_image_embeds = None
    if guidance_scale > 1.0:
        conditional_image_embeds = image_embeds[batch_size:]
        # Slice to get only the image feature part (exclude noise level features)
        embedding_dim = pipe.image_encoder.config.projection_dim
        conditional_image_embeds = conditional_image_embeds[:, :embedding_dim]

    return images, conditional_image_embeds
