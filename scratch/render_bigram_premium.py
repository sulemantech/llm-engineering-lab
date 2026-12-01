"""Animated editorial explainer; all illustrative values are labeled."""
from pathlib import Path
import math
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUT = Path(__file__).resolve().parents[1] / 'output/bigram-part04'
OUT.mkdir(parents=True, exist_ok=True)
W,H,FPS=1080,1350,24
BG='#080F20'; WHITE='#F1F6FF'; GRAY='#95A8C4'; CYAN='#43E5DF'; BLUE='#648AFF'; GOLD='#FFC879'
GRID='#1B2A40'; PARTICLE='#34536D'; RULE='#26354B'

def ft(n,b=False):
    return ImageFont.truetype('C:/Windows/Fonts/'+('segoeuib.ttf' if b else 'segoeui.ttf'),n)
def tx(d,x,y,s,n=32,c=WHITE,b=False):
    d.text((x,y),s,font=ft(n,b),fill=c)
def box(d,b,fill='#121F36',outline='#263A58',r=24):
    d.rounded_rectangle(b,radius=r,fill=fill,outline=outline,width=2)
def ease(x):
    x=max(0,min(1,x)); return x*x*(3-2*x)
def centered(d,x,y,s,n=40,c=WHITE,b=True):
    f=ft(n,b); width=d.textlength(s,font=f); d.text((x-width/2,y),s,font=f,fill=c)
def token(d,x,y,s,active=False):
    box(d,(x,y,x+106,y+110),'#173C49' if active else '#142138',CYAN if active else '#31435E',18)
    centered(d,x+53,y+20,s,47,CYAN if active else WHITE)

def make(t):
    scene=min(4,int(t/7)); s=t-scene*7
    im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im)
    # Subtle moving technical grid.
    for x in range(0,W,60):
        for y in range(120,H,60):
            d.ellipse((x,y,x+2,y+2),fill=GRID)
    for j in range(7):
        x=int((j*173+t*12)%W);y=int(210+j*143+12*math.sin(t+j))
        d.ellipse((x,y,x+4,y+4),fill=PARTICLE)
    tx(d,64,48,'THE LANGUAGE MODEL LAB',24,CYAN,True)
    tx(d,840,48,'PART 04',24,BLUE,True)
    d.line((64,104,1016,104),fill=RULE,width=2)
    titles=['THE RESULT','THE MECHANISM','THE LIMIT','THE DECODING','THE NEXT STEP']
    tx(d,64,145,f'0{scene+1} / {titles[scene]}',24,GOLD,True)
    if scene==0:
        tx(d,64,215,'It learned patterns.',67,WHITE,True)
        tx(d,64,301,'Not language. Yet.',67,CYAN,True)
        tx(d,64,416,'A character-level bigram, trained locally in PyTorch.',30,GRAY)
        for x,num,label in [(64,'3,000','training steps'),(554,'2.51','validation loss')]:
            box(d,(x,510,x+462,710))
            centered(d,x+231,530,num,85,CYAN)
            centered(d,x+231,642,label,27,GRAY,False)
        tx(d,64,766,'ACTUAL GENERATED OUTPUT',23,GOLD,True)
        box(d,(64,818,1016,995),'#0D192C')
        sample='chacorre ourd d halde'; n=min(len(sample),max(0,int((s-.8)*7)))
        tx(d,94,875,sample[:n]+('|' if int(t*3)%2==0 else ''),44,WHITE)
        tx(d,64,1065,'TinyShakespeare · 100 validation batches',29,GRAY)
    elif scene==1:
        tx(d,64,215,'One token in.',75,WHITE,True)
        tx(d,64,307,'A row of scores out.',70,CYAN,True)
        token(d,110,510,'c',True)
        d.line((235,565,410,565),fill=CYAN,width=4)
        px=235+int((s*.6%1)*175)
        d.ellipse((px-8,557,px+8,573),fill=CYAN)
        tx(d,95,650,'INPUT',23,GRAY,True)
        box(d,(430,455,1000,800))
        tx(d,464,485,'LEARNED LOOKUP TABLE',25,GOLD,True)
        for j,row in enumerate([[.2,.9,.1],[.3,.1,.8],[.7,.2,.1]]):
            y=560+j*64
            if j==0: box(d,(452,y-4,975,y+54),'#173C49',CYAN,10)
            tx(d,470,y,' '.join(f'{v:0.1f}' for v in row),34,CYAN if j==0 else GRAY)
        tx(d,64,895,'Input ID selects a row.',43,WHITE,True)
        tx(d,64,965,'Each column scores a possible next token.',33,GRAY)
        tx(d,64,1070,'Illustrative scores · simplified three-token vocabulary',25,GRAY)
    elif scene==2:
        tx(d,64,215,'Different history.',72,WHITE,True)
        tx(d,64,307,'Same last token.',72,CYAN,True)
        for y,prefix in [(500,'the ca'),(700,'a ha')]:
            box(d,(100,y,980,y+145))
            f=int(210-120*ease((s-1)/2))
            tx(d,150,y+29,prefix,62,(f,f+5,min(255,f+20)),True)
            token(d,810,y+17,'t',True)
        # Moving information packets converge onto the output.
        for start in [350,750]:
            d.line((start,870,540,955),fill='#2D7585',width=3)
            p=(s*.5)%1;x=start+(540-start)*p;y=870+85*p
            d.ellipse((x-7,y-7,x+7,y+7),fill=CYAN)
        box(d,(100,975,980,1090),'#173C49',CYAN)
        centered(d,540,1007,'SAME NEXT-TOKEN PROBABILITIES',33,CYAN)
        tx(d,100,1135,'Earlier characters do not affect a bigram lookup.',29,GRAY)
    elif scene==3:
        tx(d,64,215,'Choosing is a',74,WHITE,True)
        tx(d,64,307,'separate decision.',74,CYAN,True)
        for j,(a,p) in enumerate([('a',.7),('b',.2),('c',.1)]):
            y=470+j*88;tx(d,80,y,a,38,WHITE,True)
            box(d,(150,y+5,850,y+51),'#142138',r=9)
            width=max(2,int(700*p*ease(s/1.2)))
            box(d,(150,y+5,150+width,y+51),CYAN,CYAN,9)
            tx(d,880,y,f'{int(p*100)}%',32,CYAN)
        tx(d,64,765,'ILLUSTRATIVE PROBABILITIES',22,GRAY)
        box(d,(64,830,1016,959));tx(d,90,848,'GREEDY',25,GOLD,True)
        tx(d,90,895,'Highest score → a every time',36,WHITE,True)
        box(d,(64,985,1016,1150));tx(d,90,1001,'SAMPLING',25,CYAN,True)
        choices=['a','a','b','a','c','a','b'];count=min(7,max(0,int((s-1)*2)))
        for j,c in enumerate(choices[:count]):
            centered(d,135+j*120,1054,c,44,CYAN if c=='a' else GOLD)
    else:
        tx(d,64,215,'Better context.',75,WHITE,True)
        tx(d,64,307,'Different architecture.',65,CYAN,True)
        xs=[130,285,440,595,750]
        # Explicitly label a conceptual transition, not implemented results.
        for j,c in enumerate(['t','h','e','c','a']):
            token(d,xs[j],540,c)
            d.line((xs[j]+53,660,540,850),fill='#31566B',width=3)
            p=(s*.35+j*.16)%1
            x=xs[j]+53+(540-xs[j]-53)*p;y=660+190*p
            d.ellipse((x-6,y-6,x+6,y+6),fill=CYAN)
        centered(d,540,465,'EARLIER TOKEN INFORMATION',25,GRAY)
        box(d,(260,870,820,985),'#173C49',CYAN)
        centered(d,540,900,'CAUSAL ATTENTION',42,CYAN)
        tx(d,90,1043,'Use earlier tokens.',43,WHITE,True)
        tx(d,90,1105,'Keep future answers hidden.',36,GRAY)
    # Editorial footer and animated timeline.
    tx(d,64,1228,'EXPERIMENT 04',22,GRAY,True)
    tx(d,765,1228,f'{int(t):02d} / 35 SEC',22,GRAY)
    d.rounded_rectangle((64,1290,1016,1296),radius=3,fill=RULE)
    d.rounded_rectangle((64,1290,64+max(1,int(952*t/35)),1296),radius=3,fill=CYAN)
    # Fade in and out each scene to avoid abrupt slide cuts.
    alpha=min(ease(s/.45),ease((7-s)/.45))
    if alpha<1: im=Image.blend(Image.new('RGB',(W,H),BG),im,alpha)
    return im

if __name__=='__main__':
    writer=imageio_ffmpeg.write_frames(str(OUT/'bigram-part04-premium.mp4'),(W,H),fps=FPS,
        codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',macro_block_size=2,
        output_params=['-crf','19','-movflags','+faststart'])
    writer.send(None)
    try:
        for i in range(35*FPS):writer.send(make(i/FPS).tobytes())
    finally:writer.close()
    make(4).save(OUT/'premium-cover.png')
    print(OUT/'bigram-part04-premium.mp4')
