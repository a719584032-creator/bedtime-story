"""狐狸 B（油嘴滑舌）。输入去除多余静音的云希干声，输出 48 kHz 单声道 WAV。
依赖 numpy、scipy、soundfile、praat-parselmouth、FFmpeg。
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy import signal, ndimage
import soundfile as sf
import parselmouth as pm
from parselmouth.praat import call, run

SR = 24000
SHORT = [0,.15,.28,.43,.61,.87,1.]
PRAISE = [0,.11,.23,.34,.45,.55,.62,.70,.81,.92,1.]
COAX = [0,.10,.23,.32,.41,.53,.60,.70,.79,.89,1.]
AXES = [SHORT,PRAISE,COAX]
# 各句在对应位置的相对音高（半音）、时长系数、局部增益（分贝）。
# formant 控制音色位置，span 控制保留的原调起伏。gaps 是句间额外留白。
PROFILE = dict(id='B', title='油嘴滑舌', note='亮一点，鼻音靠前，夸奖接得快，“您就”两个字一滑就带过去。',
      formant=1.105, span=1.005, gaps=[.045,.065], levels=[-1.7,0.,.3],
      air=.015, rasp=.02, eq=[(290,.78,-2.),(1070,1.38,3.4),(1920,1.2,1.4),(4950,.72,-1.9)],
      semis=[[1.3,1.5,2.4,1.3,.9,.3,0],
             [.8,.5,1.45,1.25,1.6,1.,2.0,.65,.3,.4,.4],
             [1.4,2.4,2.05,1.3,.7,.35,1.1,2.5,2.35,3.6,3.6]],
      lengths=[[.92,.82,.91,1.,.75,.80,.83],
               [.92,.99,.88,.88,.95,.87,1.08,1.13,.94,.9,.9],
               [.89,.91,.86,.95,1.03,1.,.85,.92,1.07,1.16,1.]],
      gain=[[0,.2,1.,.7,.4,0,0],
            [0,.8,-1.5,.3,.8,.3,2.1,1.3,2.4,1.,0],
            [0,.1,-.7,-.5,1.25,1.25,1.4,2.1,3.3,3.7,1.]])

def db(n): return 10**(n/20.)
def blank(seconds): return np.zeros(round(seconds*SR))
def band(x,freq,mode):
    sos=signal.butter(2,freq,btype=mode,fs=SR,output="sos")
    return signal.sosfilt(sos,x)
def envelope(x,ms):
    return np.sqrt(np.maximum(1e-14,ndimage.uniform_filter1d(x*x,max(1,int(SR*ms/1000)))))
def bell(x,hz,q,g):
    w=2*np.pi*hz/SR
    k=-2*np.cos(w)
    a=np.sin(w)/(2*q)
    v=10**(g/40)
    return signal.lfilter([1+a*v,k,1-a*v],[1+a/v,k,1-a/v],x)

def phrase(x,i,pr):
    # 固定清辅音重合成的随机性，避免相同干声反复处理时飘移。
    seed = (15, 7, 8)[i]
    run(f'random_initializeWithSeedUnsafelyButPredictably ({seed})')
    axis=AXES[i]
    assert len(axis)==len(pr['lengths'][i])==len(pr['semis'][i])==len(pr['gain'][i])
    scale=pr['formant']
    y=pm.Sound(x,sampling_frequency=SR*scale)
    m=call(y,'To Manipulation',.005,82*scale,345*scale)
    pt=call(m,'Extract pitch tier')
    points=[(call(pt,'Get time from index',j),call(pt,'Get value at index',j)) for j in range(1,1+call(pt,'Get number of points'))]
    if not points:
        raise ValueError("未找到可调整的浊音，请检查干声，或改用含完整词句的片段。")
    call(pt,'Remove points between',0,y.duration)
    for t,f in points:
        u=t/y.duration
        shift=np.interp(u,axis,pr['semis'][i])
        target=165*(f/(165*scale))**pr['span'] * 2**(shift/12)
        call(pt,'Add point',t,float(np.clip(target,86,340)))
    call([m,pt],'Replace pitch tier')
    dt=call(m,'Extract duration tier')
    for u,v in zip(axis,pr['lengths'][i]):
        call(dt,'Add point',u*y.duration,v*scale)
    call([m,dt],'Replace duration tier')
    z=call(m,'Get resynthesis (overlap-add)').resample(SR,40).values[0]
    ls=np.array(pr['lengths'][i])
    pos=np.r_[0,np.cumsum(np.diff(axis)*(ls[1:]+ls[:-1])*.5)]
    pos/=pos[-1]
    z=band(z,72,'highpass')
    z*=db(np.interp(np.linspace(0,1,len(z)),pos,pr['gain'][i]))
    for eq in pr['eq']:
        z=bell(z,*eq)
    # 保留原对白的气息，限制突出齿音。
    u=np.arange(len(z))/SR
    core=band(z,[140,1770],'bandpass')
    e=envelope(core,12)
    rng=np.random.default_rng(5050+ord(pr['id'])+i)
    air=band(rng.normal(size=len(z)),[1200,6200],'bandpass')
    uneven=np.sin(2*np.pi*(37*u+.085*np.sin(u*52)))+.38*np.sin(2*np.pi*48.6*u)
    z+=air*e*pr['air']+uneven*core*pr['rasp']
    s=band(z,4880,'highpass')
    z-=s*.36*np.clip((envelope(s,8)/(envelope(z,12)+.0002)-.32)*1.55,0,1)
    n=round(SR*.014)
    z[:n]*=np.sin(np.linspace(0,np.pi/2,n))**2
    z[-n:]*=np.cos(np.linspace(0,np.pi/2,n))**2
    weighted=bell(z,3200,.65,3.8)
    active=envelope(weighted,32)
    level=np.sqrt(np.mean(weighted[active>active.max()*.105]**2))
    return z/level*db(-19+pr['levels'][i])

def measure(x):
    proc=subprocess.run(['ffmpeg','-hide_banner','-nostdin','-f','f32le','-ar',str(SR),'-ac','1','-i','pipe:0','-af','loudnorm=I=-19:TP=-3:LRA=7:print_format=json','-f','null','-'],input=np.asarray(x,dtype='<f4').tobytes(),capture_output=True,check=True)
    d=json.loads(re.search(rb'\{\s*"input_i"[^}]*\}',proc.stderr).group())
    return float(d['input_i']),float(d['input_tp'])

def master(x):
    for _ in range(3):
        x=x*db(-19-measure(x)[0])
        peaks=ndimage.maximum_filter1d(abs(x),int(SR*.014))
        vol=ndimage.gaussian_filter1d(np.minimum(1,.624/(peaks+1e-9)),int(SR*.0019))
        x=x*vol
    l,tp=measure(x)
    return x*db(min(-19-l,-3.1-tp))


def load_clip(path):
    samples, rate = sf.read(path, always_2d=True)
    x = samples.mean(axis=1)
    if rate != SR:
        from math import gcd
        g = gcd(SR, rate)
        x = signal.resample_poly(x, SR // g, rate // g)
    if len(x) < .09*SR or not np.isfinite(x).all() or max(abs(x)) < .0001:
        raise ValueError(f"干声过短、无声或数据异常 {path}")
    return x


def render(parts):
    chunks = [blank(.065)]
    for n, (mode, path) in enumerate(parts):
        if n:
            chunks.append(blank(PROFILE["gaps"][mode-1]))
        chunks.append(phrase(load_clip(path), mode, PROFILE))
    chunks.append(blank(.15))
    x = np.concatenate(chunks)
    y = master(np.pad(x, (0, max(0, SR-len(x)))))[:len(x)]
    if not np.isfinite(y).all():
        raise ValueError("无法测量语音响度，请检查干声。")
    return signal.resample_poly(y, 2, 1, window=("kaiser", 9))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("style", choices=["B"])
    p.add_argument("input", type=Path, help="一般对白或称赞句的干声")
    p.add_argument("output", type=Path, help="新的 WAV 文件")
    p.add_argument("--tone", choices=["normal", "intro", "coax"], default="normal",
                   help="单句可选 normal 日常、intro 感叹、coax 哄劝")
    p.add_argument("--intro", type=Path, help="可选，前置感叹句干声")
    p.add_argument("--coax", type=Path, help="可选，后接哄劝句干声")
    a = p.parse_args()
    if a.output.suffix.lower() != ".wav" or a.output.exists():
        p.error("请选择尚未使用的 WAV 输出文件")
    if a.tone != "normal" and (a.intro or a.coax):
        p.error("--tone 用于单句。多句请直接使用 --intro 和 --coax。")
    clips = [(0, a.intro)] if a.intro else []
    clips.append(({"normal":1, "intro":0, "coax":2}[a.tone], a.input))
    if a.coax:
        clips.append((2, a.coax))
    result = render(clips)
    with a.output.open("xb") as out:
        sf.write(out, result, SR*2, format="WAV", subtype="PCM_16")


if __name__ == "__main__":
    main()
