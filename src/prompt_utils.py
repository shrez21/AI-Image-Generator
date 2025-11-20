DEFAULT_QUALITY_TAGS = ["highly detailed", "ultra-detailed", "8k", "photorealistic"]
DEFAULT_NEGATIVE = "low quality, blurry, distorted, watermark, text, extra limbs"

def build_prompt(base_prompt, style=None, quality_tags=None):
    tags = quality_tags or DEFAULT_QUALITY_TAGS
    style_text = f", {style}" if style else ""
    tag_text = ", ".join(tags)
    return f"{base_prompt}{style_text}, {tag_text}"
