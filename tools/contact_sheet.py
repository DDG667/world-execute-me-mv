#!/usr/bin/env python3
"""Build labeled review sheets from docs/screenshots PNG frames."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]
files=sorted([*((ROOT/'docs/screenshots').glob('*.png')),*((ROOT/'docs/screenshots').glob('*.jpg'))])
try: font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',16)
except OSError: font=ImageFont.load_default()
for sheet,start in enumerate(range(0,len(files),12),1):
    group=files[start:start+12]
    canvas=Image.new('RGB',(1920,3*310),(8,10,14));draw=ImageDraw.Draw(canvas)
    for i,path in enumerate(group):
        im=Image.open(path).convert('RGB');im.thumbnail((480,270),Image.Resampling.LANCZOS)
        x=(i%4)*480;y=(i//4)*310
        canvas.paste(im,(x,y));draw.text((x+10,y+278),path.stem+' s',font=font,fill=(230,181,46))
    canvas.save(ROOT/f'docs/contact-sheet-{sheet:02d}.jpg',quality=91)
print(f'Built {(len(files)+11)//12} contact sheets from {len(files)} frames')
