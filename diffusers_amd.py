#!/usr/bin/env python3
"""Stable Diffusion XL pipeline for AMD ROCm."""
import torch
import time

def generate_image(prompt, model="stabilityai/stable-diffusion-xl-base-1.0", steps=30):
    print(f"Loading {model} on AMD ROCm...")
    from diffusers import StableDiffusionXLPipeline
    
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model, torch_dtype=torch.float16, variant="fp16"
    ).to("cuda")
    
    # ROCm optimizations
    pipe.enable_attention_slicing()
    
    print(f"Generating: '{prompt}'")
    start = time.time()
    image = pipe(prompt, num_inference_steps=steps, guidance_scale=7.5).images[0]
    elapsed = time.time() - start
    
    image.save("output.png")
    print(f"Generated in {elapsed:.2f}s -> output.png")
    return image

if __name__ == "__main__":
    generate_image("A beautiful sunset over mountains, photorealistic")
