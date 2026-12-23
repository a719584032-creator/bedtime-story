"""将云健的无配乐干声处理为大灰狼 A 或 E。输入单句，或以 --second 追加强调句。
依赖 Python、numpy、scipy、soundfile、FFmpeg。输出 48 kHz 单声道 WAV。
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal, ndimage, interpolate

rate = 24000
def integral(x): return np.arange(len(x))/rate
def db(x): return 10.**(x/20)
def seconds(s): return np.zeros(round(s*rate))
def filt(z,f,kind,order=2):
    return signal.sosfilt(signal.butter(order,f,btype=kind,fs=rate,output='sos'),z)
def env(x,ms=10):
    return np.sqrt(np.maximum(1e-14,ndimage.uniform_filter1d(x*x,round(ms*rate/1000))))
def bell(z,f,q,g):
    w=2*np.pi*f/rate
    c=-2*np.cos(w)
    a=np.sin(w)/(2*q)
    v=10**(g/40)
    return signal.lfilter([1+a*v,c,1-a*v],[1+a/v,c,1-a/v],z)
def warp(x,curve):
    # 对本身带有沙音的低声素材保留不规则的声门脉冲。
    speed=np.interp(np.linspace(0,1,len(x)),*zip(*curve))
    times=np.cumsum(1./speed)
    return interpolate.CubicSpline(times,x)(np.arange(1,times[-1]))
def texture(x,rough,air,sat,eqs,seed):
    rng=np.random.default_rng(seed)
    t=integral(x)
    x=filt(x,58,'highpass')
    rms=env(x,32)
    x=x*np.minimum(1.62,(.058/(rms+.0008))**.30)
    # 用对白自身的中频纹理做不规则的喉音起伏。轻微气声跟随元音包络。
    wiggle=np.interp(t,np.arange(0,t[-1]+.035,.035),rng.normal(0,4,len(np.arange(0,t[-1]+.035,.035))))
    phase=np.cumsum((39+wiggle+3.8*np.sin(2*np.pi*4.3*t))*2*np.pi/rate)
    mid=filt(x,[185,2700],'bandpass')
    low=filt(x,[95,1550],'bandpass')
    grain=(np.sin(phase)+.46*np.sin(phase*1.54+.45)+.26*np.sin(phase*.73+1.4))
    airband=filt(rng.standard_normal(len(x)),[620,4150],'bandpass')
    x=x+rough*grain*(.70*mid+.30*low)+air*airband*env(low,9)
    x=.52*x+.48*np.tanh(sat*x)/sat
    for f,q,g in eqs: x=bell(x,f,q,g)
    x=filt(x,63,'highpass')
    n=round(.016*rate)
    x[:n]*=np.linspace(0,1,n)**2
    x[-n:]*=np.linspace(1,0,n)**2
    return x
def level(x):
    # 让非常短的两句分别按有声区对齐响度。
    y=bell(filt(x,60,'highpass'),3200,.62,3.8)
    r=env(y,45)
    return np.sqrt(np.mean(y[r>r.max()*.12]**2))
def measure(z):
    result=subprocess.run(['ffmpeg','-hide_banner','-nostdin','-loglevel','info','-f','f32le','-ar',str(rate),'-ac','1','-i','pipe:0','-af','loudnorm=I=-19:TP=-2.5:LRA=7:print_format=json','-f','null','-'],input=np.asarray(z,dtype='<f4').tobytes(),capture_output=True,check=True)
    m=json.loads(re.search(rb'\{\s*"input_i"[^}]*\}',result.stderr).group())
    return float(m['input_i']),float(m['input_tp'])
def finish(z):
    gain,tp=measure(z)
    z=z*db(-19-gain)
    # 仅当需要时轻压极短的峰值。
    for _ in range(2):
        mx=ndimage.maximum_filter1d(abs(z),int(.012*rate))
        g=np.minimum(1.,.645/(mx+1e-9))
        z*=ndimage.gaussian_filter1d(g,rate*.0017)
        gain,tp=measure(z)
        z*=db(min(-19-gain,-2.5-tp))
    return z
def emphasis(x,points):
    return x*db(np.interp(np.linspace(0,1,len(x)),*zip(*points)))

# 前句、重音句的变速曲线，以及分句间隔、增益、喉音、均衡和重音曲线。
PROFILES = {'A': {'first': [(0, 0.95), (0.35, 0.93), (0.77, 0.88), (1, 0.87)],
       'second': [(0, 0.98), (0.16, 0.94), (0.36, 0.92), (0.75, 0.907), (1, 0.84)],
       'gap': 0.175,
       'boost': 2.2,
       'tone': (0.28, 0.053, 5.5, [(152, 0.87, 2.7), (435, 1, -1.8), (1420, 0.87, 1.6), (2560, 1.0, 1.4)]),
       'accent': [(0, 1.2), (0.2, 1.6), (0.3, 0), (0.59, 1.1), (0.76, 0.3), (0.94, -1)],
       'seed': 1},
 'E': {'first': [(0, 0.845), (0.3, 0.81), (0.69, 0.78), (1, 0.79)],
       'second': [(0, 0.96), (0.14, 0.9), (0.28, 0.854), (0.5, 0.79), (0.85, 0.77), (1, 0.765)],
       'gap': 0.135,
       'boost': 2.7,
       'tone': (0.56,
                0.115,
                9.5,
                [(104, 0.74, 3.2), (300, 0.85, 1), (610, 1.3, -2.1), (1570, 0.85, 2.5), (3250, 0.9, 2.2)]),
       'accent': [(0, 2.0), (0.15, 2.1), (0.32, 0), (0.52, 0.9), (0.75, 2.1), (0.93, -0.9)],
       'seed': 5}}

def read_phrase(path):
    data, sr = sf.read(path, always_2d=True)
    x = data.mean(axis=1)
    if sr != rate:
        from math import gcd
        d = gcd(sr, rate)
        x = signal.resample_poly(x, rate // d, sr // d)
    if len(x) < rate * .065 or not np.isfinite(x).all() or np.max(abs(x)) < .0001:
        raise ValueError(f"请检查干声时长和音量 {path}")
    return x


def process(first, style, second=None):
    profile = PROFILES[style]
    n = profile['seed']
    a = texture(warp(first, profile['first']), *profile['tone'], 90 + n)
    parts = [seconds(.105), a / level(a) * .086]
    if second is not None:
        b = texture(warp(second, profile['second']), *profile['tone'], 180 + n)
        b = emphasis(b, profile['accent'])
        parts.extend([seconds(profile['gap']), b / level(b) * .086 * db(profile['boost'])])
    parts.append(seconds(.145))
    x = np.concatenate(parts)
    # 超短感叹词另补测量用静音，导出时恢复实际时长。
    y = finish(np.pad(x, (0, max(0, rate - len(x)))))[:len(x)]
    if not np.isfinite(y).all():
        raise ValueError("干声响度不足，无法归一化")
    return signal.resample_poly(y, 2, 1, window=('kaiser', 9.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('style', choices=PROFILES)
    parser.add_argument('input', type=Path, help='一条已剪掉多余首尾静音的干声')
    parser.add_argument('output', type=Path, help='新 WAV 文件')
    parser.add_argument('--second', type=Path, help='可选，单独录制或剪出的后半句')
    args = parser.parse_args()
    if args.output.suffix.lower() != '.wav' or args.output.exists():
        parser.error("请选择尚未使用的 WAV 输出路径")
    y = process(read_phrase(args.input), args.style, read_phrase(args.second) if args.second else None)
    with args.output.open('xb') as f:
        sf.write(f, y, rate * 2, format='WAV', subtype='PCM_16')


if __name__ == '__main__':
    main()
