"""Preflight of the timeline and independent checks on decoded delivery media."""
import json
import subprocess

import numpy as np
from PIL import Image

from speech import envelope
from runtime_support import retry_io


PROFILES = {"standard": ((1080,1920),10), "high": ((1080,1920),11), "draft": ((720,1280),5)}


def preflight(speech, lines, shots, cuts, images, mode, sample):
    notices = []
    def normal(text):
        return " ".join(text.split())
    script = normal(" ".join(lines))
    if script!=normal(" ".join(c[2] for c in speech.captions)) or script!=normal(" ".join(w[2] for w in speech.words)):
        raise ValueError("Phụ đề bị thiếu từ so với lời đọc.")
    for spans in (speech.captions,speech.words):
        prev = 0.
        for a,b,_ in spans:
            if not (prev-.0001<=a<b<=speech.duration+.001):
                raise ValueError("Mốc phụ đề trùng hoặc nằm ngoài giọng đọc.")
            prev = b
    if not np.isfinite(speech.lips).all() or not np.isfinite(speech.samples).all():
        raise ValueError("Âm thanh hoặc dữ liệu môi không hợp lệ.")
    energy = envelope(speech.samples,speech.rate)
    if not len(energy) or energy.max() < .002:
        raise ValueError("Không nghe thấy giọng nói. Kiểm tra bản thu trước khi dựng.")
    if (np.abs(speech.samples) >= .999).mean() > .001:
        notices.append("Tín hiệu giọng có nhiều đỉnh sát ngưỡng. Kiểm tra tiếng rè ở bản gốc.")
    jaw = speech.lips[:,0]
    if len(energy)!=len(jaw) or jaw.max()<.045:
        raise ValueError("Không có dữ liệu khẩu hình phù hợp với giọng đọc.")
    # Compare the actual interpolated jaw curve with acoustic activity.
    ticks = np.arange(len(jaw))/100
    moving = np.interp(ticks+.025,ticks,jaw)>.09
    near = np.convolve(np.pad((energy>.002).astype(float),8),np.ones(17),"valid")
    silent_mouth = int((moving & (near==0)).sum())
    if silent_mouth>4:
        notices.append("Có đoạn môi cử động trong khoảng nghỉ. Kiểm tra lại lời đọc.")
    if mode!="flow" and max(np.diff(cuts))>5.5:
        notices.append("Có cảnh dài hơn 5,5 giây. Có thể thêm ảnh ở góc khác.")
    if any(b-a<.32 for a,b in zip(cuts,cuts[1:])):
        notices.append("Một số góc ảnh hiện quá nhanh. Hãy dùng lời đọc dài hơn.")
    hosts = [s for s in shots if s.mouth[2]]
    if not hosts or any((s.portrait,s.surface)!=(hosts[0].portrait,hosts[0].surface) for s in hosts):
        notices.append("Góc mặt nhân vật thay đổi. Hãy kiểm tra nhận diện giữa các cảnh.")
    if hosts and hosts[-1].image is not hosts[0].image and not hosts[-1].interaction and hosts[-1].source_id!=id(hosts[0].image):
        notices.append("Kiểm tra lại tóc và trang phục ở cảnh cuối.")
    if mode=="wear":
        notices.append("Ướm thử có thể làm thay đổi tỷ lệ hoặc che một phần họa tiết. Đối chiếu với ảnh gốc.")
    if mode=="sample":
        notices.append("Cảnh mặc hoặc đeo trong bộ mẫu chỉ minh họa. Xem ảnh gốc ở cảnh giữa.")
    if mode in ("palm","table","floor") and "product_alpha" not in images[0].info:
        notices.append("Đã tự tách nền. Kiểm tra chi tiết mảnh và viền sản phẩm trên ảnh ghép.")
    if min(min(im.size) for im in images)<480:
        notices.append("Ảnh nguồn nhỏ có thể mờ khi quay cận.")
    if len(images)>1:
        notices.append("Đối chiếu logo và màu ở các góc ảnh đã tải lên.")
    if mode!="flow" and len(shots)<4 and images:
        notices.append("Lời đọc ngắn nên một số góc sản phẩm đã được lược bớt.")
    return {"warnings":notices,"cuts":[round(float(t),3) for t in cuts],
            "words":len(speech.words),"silent_mouth_ms":10*silent_mouth,
            "host_surfaces":sorted({s.surface or s.portrait or "front" for s in hosts})}


def read_media(command, timeout):
    result = retry_io(lambda: subprocess.run(command, capture_output=True, timeout=timeout),
                      attempts=2, timeout_retry=True)
    if result.returncode or not result.stdout:
        raise RuntimeError("Không giải mã được bản xuất. Kiểm tra FFmpeg và các luồng hình, tiếng.")
    return result.stdout


def probe(path):
    raw = read_media(["ffprobe","-v","error","-show_streams","-of","json",str(path)], 15)
    streams = json.loads(raw).get("streams", [])
    video = [s for s in streams if s.get("codec_type") == "video"]
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    if len(video) != 1 or len(audio) != 1:
        raise RuntimeError("Bản xuất cần đúng một luồng hình và một luồng tiếng.")
    return video[0], audio[0]


def decode(path, *args):
    return read_media(["ffmpeg","-v","error","-xerror","-nostdin","-i",str(path),*args,"pipe:1"], 90)


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return int(np.max(edges[1::2]-edges[::2],initial=0))


def visual_check(frames, fps, cuts, notices):
    # Use every decoded frame, ignore ordinary brightness jumps at planned cuts.
    y = frames.mean(axis=3,dtype=np.float32)
    light = y.mean(axis=(1,2))
    if np.any(y.max(axis=(1,2))<7):
        raise RuntimeError("Phát hiện khung hình đen. Hãy kiểm tra ảnh nguồn hoặc bộ dựng.")
    # Limit scratch memory for long 1080p reviews decoded at inspection size.
    delta = np.empty(len(y)-1, dtype=np.float32)
    for start in range(0, len(delta), 90):
        block = np.diff(y[start:start+91],axis=0)
        delta[start:start+90] = np.abs(block,out=block).mean(axis=(1,2))
    steady = longest(delta<.042)
    if steady>fps*.92:
        notices.append("Có đoạn gần như đứng hình trên 0,9 giây.")
    interior = np.ones(len(y),bool)
    for cut in cuts[1:-1]:
        i = round(cut*fps)
        interior[max(0,i-5):i+6] = False
    flash = (abs(light[1:-1]-(light[2:]+light[:-2])*.5)>18)&interior[1:-1]
    if np.any(flash) or np.any((delta>24)&interior[1:]):
        notices.append("Có thay đổi hình ảnh đột ngột ngoài điểm cắt. Kiểm tra nhấp nháy.")
    # A local jump followed by immediate return can indicate a torn mesh.
    blocks = y.reshape(len(y),16,8,9,8).mean(axis=(2,4))
    spike = abs(blocks[1:-1]-(blocks[:-2]+blocks[2:])*.5)
    if np.any((spike.max(axis=(1,2))>48)&interior[1:-1]):
        notices.append("Một vùng ảnh đổi nhanh giữa hai khung. Kiểm tra mặt, tay và viền vật.")
    repeated = 0
    for lag in (fps,2*fps,3*fps):
        if len(y)>lag+fps:
            repeated = max(repeated,longest(abs(blocks[lag:]-blocks[:-lag]).mean(axis=(1,2))<.15))
    if repeated>fps:
        notices.append("Có chuỗi khung hình gần trùng nhau dài hơn một giây.")
    return steady


def verify_pickup(frames, fps, start, end, shot):
    """Check decoded colours against the source, independent of OpenGL buffers."""
    from pickup import geometry,pose
    from PIL import ImageFilter
    item=shot.overlay
    geo=geometry(item,shot.pickup)
    ref=item.resize((round(geo[0]/10),round(geo[1]/10)),Image.Resampling.BOX)
    opaque=np.asarray(ref.getchannel("A").filter(ImageFilter.MinFilter(3)))>=241
    rgb=np.asarray(ref,dtype=np.float32)[:,:,:3]
    # Pixel centres at the same reduced resolution as the post-encode scan.
    yy,xx=np.mgrid[5:935:10,5:720:10]
    residual=[]
    for i in range(int(np.ceil(start*fps))+3,int(np.ceil(end*fps))-1):
        u=(i/fps-start)/(end-start)
        x,y,w,h,pivot,yaw,roll,*_=pose(shot.pickup,geo,u,shot.grasp)
        dx,dy=xx-x,yy-y
        px=np.cos(roll)*dx+np.sin(roll)*dy
        py=-np.sin(roll)*dx+np.cos(roll)*dy
        obj_x=px/(np.cos(yaw)+px*np.sin(yaw)/2100.)
        obj_y=py*(1.-obj_x*np.sin(yaw)/2100.)
        col=np.floor((.5+obj_x/w)*ref.width).astype(int)
        row=np.floor((pivot+obj_y/h)*ref.height).astype(int)
        valid=(col>=1)&(col<ref.width-1)&(row>=1)&(row<ref.height-1)
        r,c=row[valid],col[valid]
        mask=opaque[r,c]
        if mask.sum()<24:
            continue
        # Median suppresses the thumb's local occlusion without ignoring
        # disappearance of the entire product or a large colour change.
        actual=frames[i,:len(yy)][valid]
        residual.append(float(np.median(np.abs(actual-rgb[r,c])[mask].mean(axis=1))))
    if not residual:
        return {"samples":0}
    if longest(np.array(residual)>50.)>=max(2,round(fps*.16)):
        raise RuntimeError("Hình sản phẩm trong MP4 khác ảnh gốc nhiều khung liên tiếp. Hãy chọn ảnh rõ hơn.")
    return {"samples":len(residual),"median":round(float(np.median(residual)),2),
            "max":round(max(residual),2)}


def verify(path, expected, fps, size, mbps, report, speech, shots):
    video,audio = probe(path)
    if video.get("nb_frames") not in (None, "N/A", str(expected)):
        raise RuntimeError("Số khung hình trong MP4 khác với lịch dựng.")
    if (video["width"],video["height"])!=size or video["pix_fmt"]!="yuv420p" or (
            video["r_frame_rate"]!=f"{fps}/1" or video["codec_name"]!="h264" or
            audio["codec_name"]!="aac" or int(audio["sample_rate"])!=48000):
        raise RuntimeError("Tệp xuất không đúng cấu hình hình ảnh hoặc âm thanh.")
    drift = max(abs(float(video["duration"])-float(audio["duration"])),
                abs(float(video.get("start_time",0))-float(audio.get("start_time",0))))
    if drift>.05 or abs(float(audio["duration"])-speech.duration)>.05:
        raise RuntimeError("Âm thanh bị lệch quá 50 mili giây.")
    notices = report["warnings"]
    bitrate = int(video.get("bit_rate",0))/1e6
    if (size[0]==720 and not 4<=bitrate<=6.5) or (size[0]==1080 and not 8<=bitrate<=12):
        notices.append(f"Tốc độ bit trung bình đo được là {bitrate:.2f} Mbps.")
    pixels = decode(path,"-an","-vf","scale=72:128:flags=area","-pix_fmt","rgb24","-f","rawvideo")
    frames = np.frombuffer(pixels,np.uint8).reshape(-1,128,72,3)
    if len(frames)!=expected:
        raise RuntimeError("Số khung hình sau mã hóa không đúng.")
    steady = visual_check(frames,fps,report["cuts"],notices)
    # The central region of each clean insert is unaffected by caption and hand.
    # Compare it with the source composition after the planned camera zoom.
    errors = []
    for i,shot in enumerate(shots):
        if shot.pickup:
            stats=verify_pickup(frames,fps,*report["cuts"][i:i+2],shot)
            report["pickup_pixels"]=stats
            if stats["samples"]<fps or stats.get("max",0)>23.:
                notices.append("Khó kiểm chứng màu sản phẩm khi cầm. Hãy xem lại vùng tay che và đường viền.")
        if shot.gesture or shot.interaction or shot.pickup:
            continue
        a,b = report["cuts"][i:i+2]
        index = min(len(frames)-1,round((a+b)*fps*.5))
        w,h = shot.image.size
        trim = .128/2.1/2
        target = shot.image.resize((72,128),Image.Resampling.LANCZOS,
                                   box=(trim*w,trim*h,(1-trim)*w,(1-trim)*h))
        error = abs(np.asarray(target,float)[20:80,10:62]-frames[index,20:80,10:62]).mean()
        errors.append(round(float(error),2))
    if max(errors,default=0)>9:
        notices.append("Màu hoặc hình dạng ở cảnh ảnh gốc có sai khác. Vui lòng xem lại.")
    if len(shots)==1 and shots[0].gesture==12:
        # Check opaque product pixels across the full take, separately from
        # the moving host and captions. Ignore antialiased edge pixels.
        overlay=np.asarray(shots[0].overlay.resize((72,128),Image.Resampling.BOX))
        mask=overlay[:,:,3]>=254
        mask[94:]=False
        count=int(mask.sum())
        if count<12:
            notices.append("Vùng sản phẩm quá nhỏ để tự kiểm tra độ ổn định.")
        else:
            target=overlay[mask,:3].astype(np.float32)
            errors_over_time=[
                abs(batch[:,mask,:].astype(np.float32)-target).mean(axis=(1,2))
                for batch in np.array_split(frames,(len(frames)+89)//90)
                if len(batch)]
            err=np.concatenate(errors_over_time)
            report["product_pixels"]=count
            report["product_mae_max"]=round(float(err.max()),2)
            if err.max()>9 or np.ptp(err)>4.:
                notices.append("Vùng sản phẩm đổi màu hoặc bị che. Kiểm tra lại hình xuất.")
    del frames, pixels
    track = np.frombuffer(decode(path,"-vn","-ac","1","-f","f32le"),"<f4")
    if not np.all(np.isfinite(track)) or np.max(abs(track))<.005:
        raise RuntimeError("Không có âm thanh trong tệp xuất.")
    if (abs(track)>.995).sum()>3:
        notices.append("Có đỉnh âm lượng quá cao. Kiểm tra tiếng rè khi phát.")
    actual = envelope(track,48000)
    reference = envelope(speech.samples,speech.rate)
    n = min(len(actual),len(reference))
    if longest((actual[:n]<.002)&(reference[:n]>.012))>5:
        raise RuntimeError("Giọng đọc bị ngắt sau khi mã hóa.")
    if longest(reference<.001)>85:
        notices.append("Có khoảng nghỉ dài trong lời đọc.")
    report.update(width=size[0],height=size[1],fps=fps,frames=expected,mbps=round(bitrate,2),
                  audio_hz=48000,av_ms=round(drift*1000),peak_db=round(float(20*np.log10(abs(track).max())),2),
                  still_frames=steady,photo_mae=errors)
