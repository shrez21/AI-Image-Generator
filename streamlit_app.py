# app/streamlit_app.py
import sys
import os
import streamlit as st
import torch

# Add src folder to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from model_runner import load_pipeline, generate_images, save_image_with_metadata

# ==========================
# Prompt utilities
# ==========================

DEFAULT_NEGATIVE = "low quality, blurry, text"

def build_prompt(prompt, style):
    return f"{prompt}, {style}"

def check_prompt(prompt):
    banned_words = ["nsfw", "violence"]
    for word in banned_words:
        if word in prompt.lower():
            return False, word
    return True, None

def watermark_image(image):
    # Optional placeholder for watermark
    return image

# ==========================
# Streamlit App
# ==========================

st.set_page_config(page_title="Local Text→Image Generator", layout='centered')
st.title("Local Text → Image Generator")

with st.sidebar:
    st.header("Model Settings")
    model_id = st.text_input("HuggingFace Model ID", "runwayml/stable-diffusion-v1-5")
    
    # CPU-only safe
    use_gpu = st.checkbox("Use GPU (if available)", False)
    device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
    st.write(f"Device: **{device}**")
    
    load_btn = st.button("Load Model")

# User input
prompt = st.text_area("Enter your prompt", "a futuristic city at sunset, cinematic lighting")
style = st.selectbox("Style", ["photorealistic", "artistic", "cartoon", "Van Gogh", "cyberpunk"])
num_images = st.slider("Number of images", 1, 4, 1)
steps = st.slider("Inference steps", 10, 70, 30)
guidance = st.slider("Guidance scale", 1.0, 15.0, 7.5)
height = st.selectbox("Height", [256, 384, 512], index=2)
width = st.selectbox("Width", [256, 384, 512], index=2)
neg = st.text_input("Negative prompt", DEFAULT_NEGATIVE)
filename_base = st.text_input("Filename base", "generated")

# Session state
if "pipe" not in st.session_state:
    st.session_state["pipe"] = None

# Load model
if load_btn:
    try:
        with st.spinner("Loading model..."):
            st.session_state["pipe"] = load_pipeline(model_id, device)
        st.success("Model loaded!")
    except Exception as e:
        st.error(f"Error: {e}")

# Generate images
if st.button("Generate"):
    pipe = st.session_state["pipe"]
    if pipe is None:
        st.error("Please load the model first.")
    else:
        ok, banned = check_prompt(prompt)
        if not ok:
            st.error(f"Prompt rejected due to banned word: {banned}")
        else:
            final_prompt = build_prompt(prompt, style)
            progress = st.progress(0)
            images = generate_images(
                pipe, final_prompt, neg,
                num_images, guidance, steps, height, width, device
            )
            outdir = "outputs"
            os.makedirs(outdir, exist_ok=True)

            for i, img in enumerate(images, 1):
                img = watermark_image(img)
                st.image(img, caption=f"Image {i}")
                meta = {
                    "prompt": prompt,
                    "final_prompt": final_prompt,
                    "style": style
                }
                save_image_with_metadata(img, outdir, f"{filename_base}_{i}", meta)
                progress.progress(int(i / len(images) * 100))

            st.success("Done! Images saved in outputs/")
