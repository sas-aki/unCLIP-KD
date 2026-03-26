"""
Low-level sampling functions for diffusion models.
Used internally by the generation pipeline.
"""

import torch
from torch import Tensor
import tqdm
from typing import Optional
from diffusers.models.embeddings import get_timestep_embedding
from PIL import Image


@torch.no_grad()
def encode(pipe, images: Tensor, device):
    """Encode images to VAE latent space."""
    images_scaled = images.to(device) * 2 - 1  # scale to [-1, 1]
    latents = pipe.vae.encode(images_scaled)
    l = 0.18215 * latents.latent_dist.sample()
    return l


@torch.no_grad()
def sample(
    pipe,
    prompt,
    start_step=0,
    start_latents=None,
    guidance_scale=3.5,
    num_inference_steps=30,
    num_images_per_prompt=1,
    do_classifier_free_guidance=True,
    negative_prompt="",
    device="cuda",
    prefix="",
):
    """Sample images from diffusion model given start latents."""
    batch_size = num_images_per_prompt if start_latents is None else start_latents.shape[0]
    text_emb = pipe._encode_prompt(
        prompt, device, batch_size, do_classifier_free_guidance, negative_prompt
    )

    pipe.scheduler.set_timesteps(num_inference_steps, device=device)

    if start_latents is None:
        start_latents = torch.randn(batch_size, 4, 64, 64, device=device)
        start_latents *= pipe.scheduler.init_noise_sigma

    latents = start_latents.clone()

    if prefix is not None:
        print(f"{prefix}: Sampling Images for {num_inference_steps} steps...")

    for i in tqdm.tqdm(range(start_step, num_inference_steps)):
        t = pipe.scheduler.timesteps[i]
        latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
        latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

        noise_pred = pipe.unet(latent_model_input, t, encoder_hidden_states=text_emb).sample

        if do_classifier_free_guidance:
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2, dim=0)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

        prev_t = pipe.scheduler.timesteps[i + 1] if i + 1 < num_inference_steps else pipe.scheduler.timesteps[-1]
        alpha_t = pipe.scheduler.alphas_cumprod[t.item()]
        alpha_t_prev = pipe.scheduler.alphas_cumprod[prev_t]
        predicted_x0 = (latents - (1 - alpha_t).sqrt() * noise_pred) / alpha_t.sqrt()
        direction_pointing_to_xt = (1 - alpha_t_prev).sqrt() * noise_pred
        latents = alpha_t_prev.sqrt() * predicted_x0 + direction_pointing_to_xt

    images = pipe.decode_latents(latents)
    return images


@torch.no_grad()
def invert(
    pipe,
    start_latents,
    prompt,
    guidance_scale=3.5,
    num_inference_steps=80,
    num_images_per_prompt=1,
    do_classifier_free_guidance=True,
    negative_prompt="",
    device="cuda",
    prefix="",
):
    """DDIM inversion: encode images back to noise space."""
    batch_size = start_latents.shape[0]
    text_emb = pipe._encode_prompt(
        prompt, device, batch_size, do_classifier_free_guidance, negative_prompt
    )

    latents = start_latents.clone()
    intermediate_latents = []

    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = reversed(pipe.scheduler.timesteps)

    if prefix is not None:
        print(f"{prefix}: Encoding Images for {num_inference_steps} steps...")

    for i in tqdm.tqdm(range(1, num_inference_steps), total=num_inference_steps - 1):
        if i >= num_inference_steps - 1:
            continue

        t = timesteps[i]
        latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
        latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)

        noise_pred = pipe.unet(latent_model_input, t, encoder_hidden_states=text_emb).sample

        if do_classifier_free_guidance:
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2, dim=0)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

        current_t = max(0, t.item() - (1000 // num_inference_steps))
        next_t = t
        alpha_t = pipe.scheduler.alphas_cumprod[current_t]
        alpha_t_next = pipe.scheduler.alphas_cumprod[next_t]

        latents = (latents - (1 - alpha_t).sqrt() * noise_pred) * (alpha_t_next.sqrt() / alpha_t.sqrt()) + \
                  (1 - alpha_t_next).sqrt() * noise_pred

        intermediate_latents.append(latents)

    return intermediate_latents


def encode_prompt(
    pipe,
    prompt,
    batch_size,
    device,
    num_images_per_prompt,
    do_classifier_free_guidance,
    prompt_embeds: Optional[torch.Tensor] = None,
):
    """Encode text prompt into text encoder hidden states."""
    if prompt_embeds is None:
        text_inputs = pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids

        if hasattr(pipe.text_encoder.config, "use_attention_mask") and pipe.text_encoder.config.use_attention_mask:
            attention_mask = text_inputs.attention_mask.to(device)
        else:
            attention_mask = None

        prompt_embeds = pipe.text_encoder(text_input_ids.to(device), attention_mask=attention_mask)
        prompt_embeds = prompt_embeds[0]

    if pipe.text_encoder is not None:
        prompt_embeds_dtype = pipe.text_encoder.dtype
    elif pipe.unet is not None:
        prompt_embeds_dtype = pipe.unet.dtype
    else:
        prompt_embeds_dtype = prompt_embeds.dtype

    prompt_embeds = prompt_embeds.to(dtype=prompt_embeds_dtype, device=device)

    bs_embed, seq_len, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(batch_size * num_images_per_prompt, 1, 1)

    if do_classifier_free_guidance:
        uncond_tokens = [""] * batch_size
        max_length = prompt_embeds.shape[1]
        uncond_input = pipe.tokenizer(
            uncond_tokens,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )

        if hasattr(pipe.text_encoder.config, "use_attention_mask") and pipe.text_encoder.config.use_attention_mask:
            attention_mask = uncond_input.attention_mask.to(device)
        else:
            attention_mask = None

        uncond_prompt_embeds = pipe.text_encoder(
            uncond_input.input_ids.to(device),
            attention_mask=attention_mask,
        )
        uncond_prompt_embeds = uncond_prompt_embeds[0]

    if do_classifier_free_guidance:
        seq_len = uncond_prompt_embeds.shape[1]
        uncond_prompt_embeds = uncond_prompt_embeds.to(dtype=prompt_embeds_dtype, device=device)
        uncond_prompt_embeds = uncond_prompt_embeds.repeat(1, num_images_per_prompt, 1)
        uncond_prompt_embeds = uncond_prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

    return prompt_embeds, uncond_prompt_embeds


def noise_image_embeddings(pipe, image_embeds, noise_level, noise=None):
    """Add noise to image embeddings for unCLIP conditioning."""
    if noise is None:
        noise = torch.randn_like(image_embeds, device=image_embeds.device, dtype=image_embeds.dtype)

    noise_level = torch.tensor([noise_level] * image_embeds.shape[0], device=image_embeds.device)
    pipe.image_normalizer.to(image_embeds.device)

    image_embeds = pipe.image_normalizer.scale(image_embeds)
    image_embeds = pipe.image_noising_scheduler.add_noise(image_embeds, timesteps=noise_level, noise=noise)
    image_embeds = pipe.image_normalizer.unscale(image_embeds)

    noise_level = get_timestep_embedding(
        timesteps=noise_level, embedding_dim=image_embeds.shape[-1], flip_sin_to_cos=True, downscale_freq_shift=0
    ).to(image_embeds.device)

    image_embeds = torch.cat([image_embeds, noise_level], dim=1)
    return image_embeds


def encode_image(pipe, image, device, batch_size, num_images_per_prompt, do_classifier_guidance, noise_level,
                 image_embeds):
    """Encode image using CLIP image encoder and add noise."""
    dtype = next(pipe.image_encoder.parameters()).dtype
    if isinstance(image, Image.Image):
        repeat_by = batch_size
    else:
        repeat_by = num_images_per_prompt

    if image_embeds is None:
        if not isinstance(image, torch.Tensor):
            image = pipe.feature_extractor(images=image, return_tensors="pt").pixel_values
        image = image.to(device, dtype=dtype)
        image_embeds = pipe.image_encoder(image).image_embeds

    image_embeds = noise_image_embeddings(pipe, image_embeds, noise_level)

    image_embeds = image_embeds.unsqueeze(1)
    bs_embed, seq_len, _ = image_embeds.shape
    image_embeds = image_embeds.repeat(1, repeat_by, 1)
    image_embeds = image_embeds.view(bs_embed * repeat_by, seq_len, -1)
    image_embeds = image_embeds.squeeze(1)

    if do_classifier_guidance:
        uncond_image_embeds = torch.zeros_like(image_embeds)
        image_embeds = torch.cat([uncond_image_embeds, image_embeds])
    return image_embeds


def prepare_latents(pipe, batch_size, num_channels_latents, height, width, dtype, device, latents=None):
    """Prepare random latents for image generation."""
    shape = (
        batch_size,
        num_channels_latents,
        int(height) // pipe.vae_scale_factor,
        int(width) // pipe.vae_scale_factor,
    )
    if latents is None:
        latents = torch.randn(shape, dtype=dtype, device=device)
    else:
        latents = latents.to(dtype=dtype, device=device)

    latents = latents * pipe.scheduler.init_noise_sigma
    return latents
