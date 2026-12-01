"""Light editorial version of the animated bigram explainer."""
import runpy
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFilter

source = Path(__file__).with_name('render_bigram_premium.py')
ns = runpy.run_path(str(source))
g = ns['make'].__globals__
g.update(BG='#FAFBFE', WHITE='#142541', GRAY='#596B84', CYAN='#087F8C',
         BLUE='#2563EB', GOLD='#9A6217', GRID='#E3E9F2',
         PARTICLE='#C4D4E7', RULE='#DDE5F0')

original_text = g['tx']
original_centered = g['centered']

def light_text(d,x,y,s,n=32,c='#142541',b=False):
    if isinstance(c, tuple):
        c = '#8B97AA'
    original_text(d,x,y,s,n,c,b)

def light_centered(d,x,y,s,n=40,c='#142541',b=True):
    original_centered(d,x,y,s,n,c,b)

def light_box(d,b,fill='#FFFFFF',outline='#DFE6F0',r=24):
    colors = {'#121F36':'#FFFFFF', '#0D192C':'#EEF4FC',
              '#142138':'#F0F4FA', '#173C49':'#E3F4F3',
              '#263A58':'#DDE5F0', '#31435E':'#D2DCEB'}
    fill=colors.get(fill,fill)
    outline=colors.get(outline,outline)
    # Layered, soft shadows give cards depth without heavy outlines.
    canvas=d._image
    shadow=Image.new('RGBA',canvas.size,(0,0,0,0))
    sd=ImageDraw.Draw(shadow)
    x0,y0,x1,y1=b
    sd.rounded_rectangle((x0,y0+7,x1,y1+7),radius=r,fill=(32,63,105,15))
    shadow=shadow.filter(ImageFilter.GaussianBlur(11))
    canvas.paste(shadow,(0,0),shadow)
    d.rounded_rectangle(b,radius=r,fill=fill,outline=outline,width=2)

g.update(tx=light_text,centered=light_centered,box=light_box)
OUT=ns['OUT']

def frame(t):
    im=ns['make'](t)
    # Convert the decorative dark grid to pale blue on the light canvas.
    # Content colors are set directly above; this only touches grid pixels.
    return im

if __name__=='__main__':
    dest=OUT/'bigram-part04-light-premium.mp4'
    writer=imageio_ffmpeg.write_frames(str(dest),(1080,1350),fps=24,
        codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',macro_block_size=2,
        output_params=['-crf','19','-movflags','+faststart'])
    writer.send(None)
    try:
        for i in range(35*24):writer.send(frame(i/24).tobytes())
    finally:writer.close()
    frame(4).save(OUT/'light-premium-cover.png')
    print(dest)
