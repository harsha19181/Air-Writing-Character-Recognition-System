import random
import io
import base64
from PIL import Image, ImageDraw, ImageFont

def generate_numeric_captcha():
    """Generates a 6-digit numeric captcha and returns its base64 image and text."""
    # Generate random 6-digit text avoiding confusing pairs
    captcha_text = ""
    forbidden = set()
    
    for i in range(6):
        possible_digits = [str(d) for d in range(10) if str(d) not in forbidden]
        if i == 0 and '0' in possible_digits:
            possible_digits.remove('0')
            
        chosen = random.choice(possible_digits)
        captcha_text += chosen
        
        # Forbid confusing counterparts for the rest of the OTP
        if chosen == '1':
            forbidden.update(['7', '2'])
        elif chosen == '7':
            forbidden.update(['1', '2'])
        elif chosen == '2':
            forbidden.update(['1', '7'])
        elif chosen == '3':
            forbidden.update(['8'])
        elif chosen == '8':
            forbidden.update(['3'])
        elif chosen == '0':
            forbidden.update(['6', '9'])
        elif chosen == '6':
            forbidden.update(['0', '9'])
        elif chosen == '9':
            forbidden.update(['0', '6'])
    
    # Dynamic template settings
    bg_colors = [(30, 41, 59), (45, 20, 44), (15, 52, 96), (26, 26, 46)] # Dark modern backgrounds
    text_colors = [(56, 239, 125), (255, 107, 107), (77, 213, 255), (249, 212, 35)] # Neon colors
    noise_line_colors = [(102, 126, 234), (255, 159, 67), (16, 172, 132), (238, 82, 83)]
    
    bg_color = random.choice(bg_colors)
    text_color = random.choice(text_colors)
    line_color = random.choice(noise_line_colors)
    
    # Create image
    width, height = 160, 60
    image = Image.new('RGB', (width, height), color=bg_color)
    draw = ImageDraw.Draw(image)
    
    # Try multiple fonts or fallback to default
    font_choices = ["arial.ttf", "tahoma.ttf", "verdana.ttf", "comic.ttf"]
    font = ImageFont.load_default()
    for f_name in random.sample(font_choices, len(font_choices)):
        try:
            font = ImageFont.truetype(f_name, random.randint(32, 40))
            break
        except IOError:
            pass
            
    # Add dynamic noise lines
    for _ in range(random.randint(2, 5)):
        x1 = random.randint(0, width)
        y1 = random.randint(0, height)
        x2 = random.randint(0, width)
        y2 = random.randint(0, height)
        draw.line([(x1, y1), (x2, y2)], fill=line_color, width=random.randint(1, 3))
        
    # Basic math to center the text
    bbox = draw.textbbox((0, 0), captcha_text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Add slight random offset to text position
    x = (width - text_width) / 2 + random.randint(-5, 5)
    y = (height - text_height) / 2 - 10 + random.randint(-5, 5)
    
    draw.text((x, y), captcha_text, fill=text_color, font=font)
    
    # Add some dynamic noise dots
    for _ in range(random.randint(30, 80)):
        dot_color = random.choice([(255, 255, 255), line_color, text_color])
        draw.point((random.randint(0, width), random.randint(0, height)), fill=dot_color)
        
    # Convert to base64
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
    return captcha_text, f"data:image/png;base64,{img_str}"
