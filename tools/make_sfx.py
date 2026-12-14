import numpy as np, wave
SR=44100; D=10.0; n=int(SR*D); t=np.arange(n)/SR
rng=np.random.default_rng(3)
def env(a,b,c,d):  # trapezoid a..b rise, c..d fall
    return np.clip(np.minimum((t-a)/max(b-a,1e-3),(d-t)/max(d-c,1e-3)),0,1)
def lp(x,a):  # one-pole lowpass, a in (0,1)
    y=np.empty_like(x); s=0.0
    for i in range(len(x)): s+=a*(x[i]-s); y[i]=s
    return y
def lp_fast(x,k):  # moving average lowpass
    return np.convolve(x,np.ones(k)/k,'same')
noise=rng.standard_normal(n)
out=np.zeros(n)
# drone bed
out+=0.10*np.sin(2*np.pi*41*t+0.5*np.sin(2*np.pi*0.3*t))*env(0,1.5,9.0,10)
out+=0.05*np.sin(2*np.pi*55.5*t)*env(2.5,4.5,8.5,9.8)
# crawling squelches: rhythmic wet bursts
sq=lp_fast(noise,30)*np.clip(np.sin(2*np.pi*3.5*t),0,1)**3
wob=np.sin(2*np.pi*(180+120*np.sin(2*np.pi*7*t))*t)
out+=0.9*sq*env(0.2,0.6,2.6,3.1)+0.06*wob*np.clip(np.sin(2*np.pi*3.5*t),0,1)**4*env(0.2,0.6,2.6,3.1)
# writhing growl
gr=lp_fast(noise,60)*(0.6+0.4*np.sin(2*np.pi*9*t))
out+=1.2*gr*env(3.0,3.8,4.8,5.3)+0.12*np.sin(2*np.pi*(70+20*np.sin(2*np.pi*2*t))*t)*env(3.2,4,4.8,5.3)
# tension riser into dome
f=60+200*np.clip((t-4.9)/1.0,0,1)**2
out+=0.10*np.sin(2*np.pi*np.cumsum(f)/SR)*env(4.9,5.8,5.85,5.95)
out+=0.5*lp_fast(noise,8)*np.clip((t-4.9)/1.0,0,1)**2*env(4.9,5.8,5.85,5.95)
# splash impact
k=(t>=5.9)
out+=k*0.9*np.sin(2*np.pi*(45+60*np.exp(-(t-5.9)*12))*(t-5.9))*np.exp(-np.maximum(t-5.9,0)*4)
out+=k*1.4*lp_fast(noise,6)*np.exp(-np.maximum(t-5.9,0)*7)
# metallic clanks while the bike forms
for i,tc in enumerate([6.4,6.65,6.85,7.1,7.3,7.55,7.8,8.05]):
    dt=t-tc; m=dt>=0; e=np.exp(-np.maximum(dt,0)*14)*m
    fr=[420,680,1130,1630][i%4]*(1+0.07*i)
    out+=0.22*e*(np.sin(2*np.pi*fr*dt)+0.6*np.sin(2*np.pi*fr*2.76*dt)+0.4*np.sin(2*np.pi*fr*5.4*dt))
    out+=0.25*e*lp_fast(noise,3)
# wet retreat hiss
out+=0.35*(noise-lp_fast(noise,4))*env(8.0,8.5,9.1,9.5)
# single-cylinder idle thump at the end
ph=(t*12.5)%1.0
thump=np.exp(-ph*9)*np.sin(2*np.pi*48*ph/12.5*12.5)
out+=0.55*thump*env(9.0,9.3,9.85,10)
out+=0.15*lp_fast(noise,25)*np.exp(-ph*6)*env(9.0,9.3,9.85,10)
out/=np.max(np.abs(out))*1.12
st=np.stack([out,out*0.97],1)
with wave.open('sfx.wav','wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((st*32767).astype(np.int16).tobytes())
