# src/model_runner.py
import os
import json
from PIL import Image
import torch
from diffusers import DiffusionPipeline  # type: ignore # <-- changed from StableDiffusionPipeline

def load_pipeline(model_id="runwayml/stable-diffusion-v1-5", device="cpu"):
    """
    Load the Stable Diffusion pipeline.
    CPU/GPU auto-handled.
    """
    pipe = DiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32  # CPU safe
    )
    pipe = pipe.to(device)
    return pipe

def generate_images(pipe, prompt, negative_prompt="", num_images=1, guidance_scale=7.5,
                    num_inference_steps=50, height=512, width=512, device="cpu"):
    """
    Generate images from a text prompt.
    Returns a list of PIL Images.
    """
    images = []
    for _ in range(num_images):
        output = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps
        )
        images.append(output.images[0])
    return images

def save_image_with_metadata(image: Image.Image, outdir: str, filename: str, metadata: dict):
    """
    Save an image with metadata as JSON.
    """
    os.makedirs(outdir, exist_ok=True)
    image_path = os.path.join(outdir, f"{filename}.png")
    meta_path = os.path.join(outdir, f"{filename}.json")

    # Save image
    image.save(image_path)

    # Save metadata
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)
