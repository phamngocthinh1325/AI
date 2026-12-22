"""Vietnamese cue sheets, local speech synthesis and alignment to a recording."""
from dataclasses import dataclass
from math import ceil
from pathlib import Path
import re
import subprocess
import unicodedata

import numpy as np

from speech import Speech, narrate, envelope, caption_cues
import cinema
from runtime_support import retry_io

LIMIT = 120
AUDIO_BYTES = 64*1024**2
FORMATS = {".wav":"wav",".mp3":"mp3",".m4a":"mov",".mp4":"mov",".aac":"aac"}
CLOCK = r"(\d{1,2}):([0-5]\d):([0-5]\d)[,.](\d{1,3})"
BOUNDARY = re.compile(CLOCK+r"\s*-->\s*"+CLOCK)


@dataclass(frozen=True)
class Timeline:
    cues: tuple
    audio: bytes | None = None
    suffix: str = ""


def seconds(parts):
    h,m,s,ms=parts
    return int(h)*3600+int(m)*60+int(s)+int(ms.ljust(3,"0"))/1000


def parse_srt(data):
    if not data or len(data)>131072:
        raise ValueError("SRT trống hoặc vượt 128 KB.")
    try:
        codec = "utf-16" if data.startswith((b'\xff\xfe',b'\xfe\xff')) else "utf-8-sig"
        text = unicodedata.normalize("NFC",data.decode(codec)).replace("\r\n","\n").replace("\r","\n")
    except UnicodeError as exc:
        raise ValueError("Hãy lưu tệp SRT theo UTF-8 hoặc UTF-16 có BOM.") from exc
    cues=[]
    for n,block in enumerate(re.split(r"\n[ \t]*\n+",text.strip()),1):
        rows=[r.strip() for r in block.splitlines()]
        if rows and rows[0].isdigit():
            rows=rows[1:]
        match = BOUNDARY.fullmatch(rows[0]) if rows else None
        if not match or any("-->" in r for r in rows[1:]):
            raise ValueError(f"SRT sai định dạng ở đoạn {n}. Kiểm tra mốc thời gian và dòng trống.")
        a,b=seconds(match.groups()[:4]),seconds(match.groups()[4:])
        line = re.sub(r"</?(?:b|i|u|font)(?:\s[^>]*)?>","", " ".join(rows[1:]),flags=re.I)
        line = " ".join(line.split())
        if not any(c.isalnum() for c in line) or "\x00" in line or max(map(len,line.split()))>34:
            raise ValueError(f"Kiểm tra lời đọc ở đoạn SRT {n}.")
        if cues and a<cues[-1][1]:
            raise ValueError(f"Đoạn SRT {n} chồng thời gian với đoạn trước.")
        if b-a<.08 or b-a<.046*len(line.split()):
            raise ValueError(f"Thời lượng đoạn SRT {n} quá ngắn.")
        if b>LIMIT or n>200 or len(line)>400:
            raise ValueError("Hỗ trợ SRT tối đa 120 giây, 200 đoạn và 400 ký tự mỗi đoạn.")
        cues.append((a,b,line))
    if not cues or cues[-1][1]<.5:
        raise ValueError("Cần ít nhất nửa giây lời thoại.")
    return tuple(cues)


def inputs(files):
    subs,recording=files.get("srt"),files.get("voice")
    if not subs:
        if recording:
            raise ValueError("Hãy chọn thêm SRT khớp với bản thu.")
        return None
    if Path(subs.filename).suffix.lower()!=".srt":
        raise ValueError("Hãy chọn tệp phụ đề .srt.")
    cues=parse_srt(subs.read(131073))
    if not recording:
        return Timeline(cues)
    suffix = Path(recording.filename).suffix.lower()
    if suffix not in FORMATS:
        raise ValueError("Giọng đọc hỗ trợ WAV, MP3, AAC, M4A hoặc MP4.")
    audio=recording.read(AUDIO_BYTES+1)
    if not 32<=len(audio)<=AUDIO_BYTES:
        raise ValueError("Bản thu trống hoặc vượt giới hạn 64 MB.")
    return Timeline(cues,audio,suffix)


def pcm(args,data=None):
    try:
        result=subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror",*args,
                               "-f","f32le","pipe:1"],input=data,capture_output=True,timeout=40)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Không đọc được âm thanh trong thời gian cho phép.") from exc
    if result.returncode or not result.stdout:
        raise ValueError("Không đọc được âm thanh. Kiểm tra tệp hoặc xuất lại dạng WAV.")
    values=np.frombuffer(result.stdout,dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError("Bản thu có dữ liệu không hợp lệ.")
    return values


def recording(timeline,folder):
    # Seekable input for MP4/M4A. The filename and demuxer never come from a path
    # embedded in the upload. Only decode the first audio track, locally.
    source=folder/("recording"+timeline.suffix)
    try:
        source.write_bytes(timeline.audio)
        audio=pcm(["-protocol_whitelist","file","-f",FORMATS[timeline.suffix],"-i",str(source),
                   "-map","0:a:0","-vn","-sn","-dn","-ac","1","-ar","48000","-t",str(LIMIT+1)])
        if timeline.suffix in (".m4a",".mp4",".aac"):
            info=subprocess.run(["ffprobe","-v","error","-protocol_whitelist","file","-f",FORMATS[timeline.suffix],
                  "-select_streams","a:0","-show_entries","stream=duration","-of","csv=p=0",str(source)],
                  capture_output=True,timeout=12)
            try:
                target=round(float(info.stdout)*48000)
                if 0<len(audio)-target<=2048:
                    audio=audio[:target]
            except (ValueError,OverflowError):
                pass
    finally:
        retry_io(lambda: source.unlink(missing_ok=True))
    if len(audio)>(LIMIT+.035)*48000:
        raise ValueError("Bản thu dài quá 120 giây.")
    end=round(timeline.cues[-1][1]*48000)
    if end-len(audio)>2400:
        raise ValueError("SRT kết thúc sau bản thu. Hãy kiểm tra hai tệp có cùng thời lượng.")
    if len(audio)<end:
        audio=np.pad(audio,(0,end-len(audio)))
    return audio


def stretch(audio,rate,n):
    # Keep a small reserve for the final phoneme. atempo emits variable-size
    # windows and can otherwise shave the release off a plosive.
    reserve=min(round(.053*rate),round(.062*n))
    speed=len(audio)/(n-reserve)
    if not .52<=speed<=2.:
        raise ValueError("Tốc độ tổng hợp không tự nhiên.")
    # atempo retains pitch. Pad the FFT tail to avoid cutting the last consonant.
    padded=np.pad(audio,(0,round(.12*rate))).astype("<f4")
    samples=pcm(["-f","f32le","-ar",str(rate),"-ac","1","-i","pipe:0",
                 "-af",f"atempo={speed:.8f}"],padded.tobytes())
    active=np.flatnonzero(envelope(samples,rate)>.002)
    if len(active) and (active[-1]+1)*rate/100>n:
        end=min(len(samples),round((active[-1]+2)*rate/100))
        excess=end-n
        start=min(round(active[0]*rate/100),excess)
        samples=samples[start:end]
        if len(samples)>n:
            samples=np.interp(np.linspace(0,len(samples)-1,n),np.arange(len(samples)),samples)
    return np.pad(samples[:n],(0,max(0,n-len(samples))))


def fingerprint(audio,rate):
    # Log-band shape and change over 20 ms. Normalize each band to reduce
    # sensitivity to voice identity and recording gain.
    n=ceil(len(audio)*100/rate)
    half=round(.016*rate)
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(audio,half),half*2)
    window=frames[np.arange(n)*rate//100]
    hz=np.fft.rfftfreq(half*2,1/rate)
    power=np.abs(np.fft.rfft(window*np.hanning(half*2),axis=1))
    bins=np.searchsorted(hz,np.geomspace(95,7400,17))
    log=np.log(.003+np.stack([power[:,a:max(a+1,b)].sum(1) for a,b in zip(bins,bins[1:])],1))
    log=(log-log.mean(0))/np.maximum(.6,log.std(0))
    return np.column_stack((log,.7*(log[2:]-log[:-2])[np.arange(n).clip(1,n-2)-1])) if n>2 else np.c_[log,log*0]


def warp(reference,actual,rate):
    """Map each 10 ms of recorded speech to one location in the Piper template."""
    x,y=fingerprint(reference,rate),fingerprint(actual,rate)
    m,n=len(x),len(y)
    if min(m,n)<5:
        return np.linspace(0,m-1,n)
    # Compress long cues before DTW to bound CPU and memory.
    step=max(1,ceil(max(m,n)/440))
    x,y=x[::step],y[::step]
    if min(len(x),len(y)) < 2:
        return np.linspace(0,m-1,n)
    r,c=len(y),len(x)
    delta=(np.sum(y*y,axis=1)[:,None]+np.sum(x*x,axis=1)-2*y@x.T)/x.shape[1]
    cost=np.full((r+1,c+1),np.inf)
    cost[0,0]=0.
    prev=np.zeros((r,c),np.uint8)
    for i in range(r):
        center=i*(c-1)/(r-1)
        band=max(5,min(36/step,.28*c),2*c/r)
        for j in range(max(0,int(center-band)),min(c,int(center+band)+1)):
            choices=(cost[i,j],cost[i,j+1]+.25,cost[i+1,j]+.25)
            best=min(choices)
            prev[i,j]=choices.index(best)
            cost[i+1,j+1]=best+max(0.,delta[i,j])+.4*((j-center)/band)**2
    idx=np.zeros(r)
    count=np.zeros(r)
    i,j=r-1,c-1
    while i>=0 and j>=0:
        idx[i]+=j
        count[i]+=1
        choice=prev[i,j]
        i-=int(choice!=2)
        j-=int(choice!=1)
    path=np.interp(np.arange(n),np.arange(r)*step,idx*step/np.maximum(count,1))
    return .87*cinema.smooth(path,1.2)+.13*np.linspace(0,m-1,n)


def groups(cues):
    # A subtitle line break is not a breath. Synthesize connected phrases
    # together and split at matched word boundaries, not at equal intervals.
    segment=[]
    for cue in cues:
        if segment and (cue[0]-segment[-1][1]>.075 or segment[-1][2].endswith((".","?","!"))
                        or cue[1]-segment[0][0]>9 or sum(len(c[2]) for c in segment)>230):
            yield segment
            segment=[]
        segment.append(cue)
    if segment:
        yield segment


def speech_from_timeline(timeline,tone,delivery,folder,notices,update=lambda *a:None):
    cues=timeline.cues
    recorded=timeline.audio is not None
    rate=48000 if recorded else 22050
    samples=recording(timeline,folder) if recorded else np.zeros(round(cues[-1][1]*rate),"f4")
    levels=envelope(samples,rate)
    if recorded and np.max(levels)<.002:
        raise ValueError("Bản thu không có tiếng nói đủ rõ.")
    threshold=max(.002,float(np.percentile(levels,94))*.055)
    if recorded:
        if (abs(samples)>.998).mean()>.0005:
            notices.append("Bản thu gốc có đỉnh bị cắt. Nên thu lại ở âm lượng thấp hơn.")
        notices.append("Đã căn theo bản thu. Kiểm tra lại các âm ngắn nếu lời khác SRT hoặc có nhạc lẫn trong giọng.")
    gate=np.zeros(len(levels),bool)
    lips=np.zeros((len(levels),6),dtype="f4")
    words=[]
    cuts=[0.]
    number=0
    quiet=[]
    for segment in groups(cues):
        if number:
            cuts.append(segment[0][0])
        update(14+int(number*12/len(cues)),f"Căn lời thoại {number+1}/{len(cues)}")
        codes=[]
        ref=narrate([" ".join(c[2] for c in segment)],tone,delivery,phone_events=codes)
        ref_ids=np.zeros(len(ref.lips),dtype=np.int32)
        for start,values in codes:
            n=min(len(ref_ids)-start,len(values))
            if n>0:
                ref_ids[start:start+n]=values[:n]
        cursor=0
        for a,b,text in segment:
            number+=1
            k=len(text.split())
            part=ref.words[cursor:cursor+k]
            cursor+=k
            ra,rb=part[0][0],part[-1][1]
            left,right=round(ra*ref.rate),round(rb*ref.rate)
            guide=ref.samples[left:right]
            if not len(guide):
                raise ValueError(f"Không đọc được đoạn {number} trong SRT.")
            start,stop=round(a*rate),round(b*rate)
            lo,hi=round(a*100),round(b*100)
            gate[lo:hi]=True
            slots=np.arange(hi-lo)
            if recorded:
                energy=levels[lo:hi]
                active=np.flatnonzero(energy>threshold)
                if len(active)<3:
                    quiet.append(str(number))
                p=max(0,active[0]-2) if len(active) else 0
                q=min(len(energy),active[-1]+4) if len(active) else len(energy)
                # Analyze at the training rate while keeping the original PCM
                # on a separate 48 kHz clock for delivery.
                fragment=samples[start:stop]
                x=np.arange(ceil(len(fragment)*ref.rate/rate))*rate/ref.rate
                at=np.interp(x,np.arange(len(fragment)),fragment).astype("f4")
                w=at[round(p*ref.rate/100):round(q*ref.rate/100)]
                path=warp(guide,w,ref.rate)
                loc=np.interp(slots-p,np.arange(len(path)),path)
            else:
                natural=len(guide)/ref.rate
                length=stop-start
                taken=min(length,round(natural*rate/.87))
                if natural*rate/taken>1.84:
                    raise ValueError(f"Đoạn SRT {number} quá nhanh để đọc rõ. Kéo dài mốc hoặc dùng bản thu.")
                if natural*rate/taken>1.42:
                    notices.append(f"Đoạn {number} cần đọc nhanh. Kiểm tra phát âm.")
                sound=stretch(guide,ref.rate,taken)
                edge=min(round(rate*.004),len(sound)//2)
                sound[:edge]*=np.linspace(0,1,edge)
                sound[-edge:]*=np.linspace(1,0,edge)
                samples[start:start+taken]=sound
                path=warp(guide,sound,rate)
                loc=np.interp(slots,np.arange(len(path)),path)
            source=loc+ra*100
            anchors=np.arange(len(ref.lips))
            pose=np.column_stack([np.interp(source,anchors,z) for z in ref.lips.T])
            if recorded:
                phones=ref_ids[np.minimum(len(ref_ids)-1,source.round().astype(int))]
                at=np.pad(at,(0,max(0,ceil(len(phones)*ref.rate/100)-len(at))))
                gain=np.clip(.105/max(.002,np.percentile(energy,80)),.35,6.)
                observed=cinema.from_audio(at*gain,ref.rate,phones,tone)
                observed*=np.array({"soft":[.78,.83,.83,1,.66,1],"natural":[1]*6,
                                    "clear":[1.14,1.1,1.1,1,1.08,1]}[delivery])
                pose=.72*observed+.28*pose
                pose[phones==2,0]=0
            lips[lo:hi]=pose
            # Invert the same alignment for word emphasis and target selection.
            splits=[a]
            for i,(_,end,_) in enumerate(part[:-1],1):
                estimate=a+np.interp(end*100,source,slots)/100
                splits.append(float(np.clip(estimate,splits[-1]+.025,b-(k-i)*.025)))
            splits.append(b)
            words.extend((u,v,word) for u,v,word in zip(splits,splits[1:],text.split()))
    if quiet:
        notices.append("Chưa nghe rõ giọng ở đoạn "+", ".join(quiet[:8])+".")
    levels=envelope(samples,rate)
    if recorded and np.sum((levels>threshold*3)&~gate)>15:
        notices.append("Có âm thanh ngoài mốc SRT. Đã giữ tiếng gốc và đóng môi ngoài các mốc.")
    active=(levels>threshold)&gate
    gain=np.clip(cinema.smooth(active.astype(float),1.75)*1.6,0,1)*gate
    lips*=gain[:,None]
    lips[~gate] = 0.
    for side in (lips,lips[::-1]):
        for i in range(1,len(side)):
            side[i,0]=min(side[i,0],side[i-1,0]+.07)
    if not np.any(lips[:,0]>.045):
        raise ValueError("Không có giọng khớp mốc SRT. Hãy kiểm tra bản thu.")
    return Speech(samples,rate,list(cues),cuts,np.clip(lips,0.,1.),words)


def display_cues(speech):
    offset=0
    for start,stop,text in speech.captions:
        k=len(text.split())
        yield from caption_cues(text,start,stop,[w[1] for w in speech.words[offset:offset+k-1]])
        offset+=k
