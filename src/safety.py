from PIL import Image, ImageDraw, ImageFont

BANNED = ["nsfw", "porn", "kill", "violence", "illegal", "child"]

def check_prompt(prompt):
    p = prompt.lower()
    for word in BANNED:
        if word in p:
            return False, word
    return True, None

def watermark_image(img, text="AI-generated"):
    img = img.copy()
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    width, height = img.size
    draw.text((10, height - 20), text, font=font)

    return img
