"""Render a silent, captioned teaching video for the Part 04 post."""
from pathlib import Path
import math

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "bigram-part04"
OUT.mkdir(parents=True, exist_ok=True)
W, H, FPS = 1080, 1350, 24
NAVY, BLUE, MUTED = "#102340", "#0866FF", "#516078"
FONT = Path("C:/Windows/Fonts")

def font(size, bold=False):
    return ImageFont.truetype(str(FONT / ("segoeuib.ttf" if bold else "segoeui.ttf")), size)

def text(d, xy, value, size=32, fill=NAVY, bold=False):
    d.text(xy, value, font=font(size, bold), fill=fill)

def card(d, box, fill="#EDF6FF", outline=None):
    d.rounded_rectangle(box, radius=24, fill=fill, outline=outline, width=3)

def arrow(d, x, y, end):
    d.line((x, y, x, end), fill=BLUE, width=6)
    d.polygon([(x-11, end-14), (x+11, end-14), (x, end)], fill=BLUE)

def base(scene, local):
    im = Image.new("RGB", (W, H), "#FFFFFF")
    d = ImageDraw.Draw(im)
    text(d, (64, 48), "BUILDING AN LLM FROM SCRATCH", 25, BLUE, True)
    text(d, (860, 48), "PART 04", 25, BLUE, True)
    d.line((64, 104, 1016, 104), fill="#DFE8F2", width=2)
    text(d, (64, 1220), "PyTorch  /  TinyShakespeare  /  Bigram model", 25, MUTED)
    for i in range(4):
        x = 64 + i * 244
        d.rounded_rectangle((x, 1280, x+220, 1287), radius=3, fill="#E5EDF6")
        if i < scene:
            d.rounded_rectangle((x, 1280, x+220, 1287), radius=3, fill=BLUE)
        elif i == scene:
            d.rounded_rectangle((x, 1280, x+max(1, int(220*local/7)), 1287), radius=3, fill=BLUE)
    return im, d

def frame(t):
    scene = min(3, int(t // 7))
    s = t - scene * 7
    im, d = base(scene, s)
    if scene == 0:
        text(d, (64, 156), "Lower loss.", 76, bold=True)
        text(d, (64, 245), "Still nonsense?", 76, bold=True)
        text(d, (64, 366), "A small experiment in language modeling", 35, MUTED)
        card(d, (64, 468, 1016, 655))
        text(d, (96, 494), "3,000 training steps", 45, bold=True)
        text(d, (96, 565), "2.51 average validation loss", 40, BLUE, True)
        text(d, (64, 712), "GENERATED SAMPLE", 25, MUTED, True)
        card(d, (64, 765, 1016, 903), NAVY)
        sample = "chacorre ourd d halde"
        n = min(len(sample), max(0, int((s-1.3)*9)))
        text(d, (97, 805), sample[:n], 46, "#FFFFFF")
        text(d, (64, 970), "It learned character patterns.", 39, bold=True)
        text(d, (64, 1035), "It did not learn sentence structure.", 35, MUTED)
    elif scene == 1:
        text(d, (64, 156), "What can it see?", 69, bold=True)
        text(d, (64, 270), "Only the final character drives the next prediction.", 32, MUTED)
        for y, prefix in [(420, "the ca"), (610, "a ha")]:
            card(d, (130, y, 950, y+145))
            fade = int(50 + min(1, max(0, (s-1)/2))*140)
            text(d, (210, y+25), prefix, 64, (fade, fade, fade))
            card(d, (748, y+18, 838, y+123), "#FFE0A0")
            text(d, (770, y+22), "t", 66, bold=True)
        arrow(d, 540, 780, 855)
        card(d, (95, 875, 985, 1005), NAVY)
        text(d, (136, 911), "Same next-token probabilities", 42, "#FFFFFF", True)
        text(d, (105, 1060), "Earlier characters do not affect this lookup.", 33, MUTED)
    elif scene == 2:
        text(d, (64, 156), "How do we choose?", 67, bold=True)
        text(d, (64, 265), "Illustrative probabilities, not measured results", 30, MUTED)
        for j, (label, p) in enumerate([("a", .7), ("b", .2), ("c", .1)]):
            y = 375 + j*115
            text(d, (80, y), label, 45, bold=True)
            card(d, (150, y+4, 850, y+63), "#EDF2F8")
            progress = min(1, s/1.3)
            card(d, (150, y+4, 150+max(1, int(700*p*progress)), y+63), BLUE)
            text(d, (880, y+3), f"{int(p*100)}%", 34)
        card(d, (64, 790, 1016, 935))
        text(d, (95, 810), "GREEDY: choose a every time", 38, bold=True)
        text(d, (95, 868), "Always take the highest probability.", 31, MUTED)
        card(d, (64, 965, 1016, 1140))
        text(d, (95, 987), "SAMPLING: a, b, or c can be chosen", 37, bold=True)
        text(d, (95, 1047), "a is more likely, but not guaranteed.", 32, MUTED)
    else:
        text(d, (64, 156), "The engineering lesson", 63, bold=True)
        items = [
            ("01", "Training improves the weights.", "Learn which character pairs are likely."),
            ("02", "Sampling changes the selection.", "It does not add context or knowledge."),
            ("03", "Context needs architecture.", "Attention can combine earlier token information."),
        ]
        for j, (number, title, sub) in enumerate(items):
            y = 340+j*220
            card(d, (64, y, 1016, y+184))
            text(d, (90, y+24), number, 32, BLUE, True)
            text(d, (163, y+25), title, 37, bold=True)
            text(d, (163, y+90), sub, 29, MUTED)
        text(d, (64, 1067), "NEXT: CAUSAL ATTENTION", 43, BLUE, True)
        text(d, (64, 1130), "Use earlier tokens. Keep future answers hidden.", 31, MUTED)
    return im

if __name__ == "__main__":
    destination = OUT / "bigram-part04.mp4"
    writer = imageio_ffmpeg.write_frames(str(destination), (W, H), fps=FPS,
        codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        output_params=["-crf", "20", "-movflags", "+faststart"], macro_block_size=2)
    writer.send(None)
    try:
        for i in range(28*FPS):
            writer.send(frame(i/FPS).tobytes())
    finally:
        writer.close()
    frame(4).save(OUT / "cover.png")
    print(destination)
