"""Fit the offline articulation network. Training uses locally synthesized, aligned Vietnamese."""
import argparse
import json
from pathlib import Path
import numpy as np

from cinema import WEIGHTS, features, PHONES, align, smooth


def sentences():
    from products import TIPS
    native = """Ba mẹ mua bánh mì, bơ mềm và một bó hoa.
Môi mình mím một chút, rồi mới mỉm cười.
Bé Bông bỏ bút màu vào ba lô.
Màu hồng phấn, màu xanh ngọc và màu nâu nhạt.
Một bông hoa vừa nở bên cửa sổ.
Phía bên phải là chiếc ví màu vàng.
Vải có mềm không, mình cùng xem nào.
Ồ, hôm nay trời có gió mát quá.
Ô cửa nhỏ đón nắng sớm vào phòng.
Từ từ thôi, để mình thử thêm một lần.
Áo cổ tròn này phối với váy dài rất xinh.
Tối nay bạn đi đâu thế?
Gần hơn một chút, bạn đã thấy rõ chưa?
Bạn nghĩ sao về hai kiểu dáng này?
Được rồi, đến lượt mình nhé.
Thích quá, đúng màu mình tìm đây rồi!
Chiếc nơ be bé được buộc bên trái.
Có ba ngăn nhỏ và một ngăn lớn.
Khoan đã, còn một chi tiết ở phía sau nữa.
Nhìn này, đường chỉ chạy dọc theo viền túi.
Lúc nói chuyện mình hay nhìn thẳng vào ống kính.
Bạn có nghe rõ giọng mình không?
Mùa đông ở đây thật ấm áp.
Hàng cúc màu kem trông rất hợp với cổ áo.
Mắt kính hình bầu dục và phần gọng nhỏ.
Đo thử chiều cao từ mặt đất đến tay vịn.
Chiếc ghế cạnh bàn làm việc của mình.
Một chút ánh sáng là đủ rồi.
Trên bàn có bình hoa, đĩa quả và một cuốn sổ.
Bạn sẽ chọn mẫu nào trong ba mẫu này?
Rất vui vì được gặp lại mọi người.
Linh muốn giới thiệu với bạn một món đồ nhỏ.
Chiếc áo len này có màu gì vậy?
Bây giờ mình xem kỹ cạnh bên của sản phẩm nhé.
Mình chưa mở hộp, cùng chờ một chút nào.
Hãy ghé lại gần và nhìn vào góc này.
Bạn vừa nói gì cơ?
Vòng tay bạc, mặt tròn, nhỏ vừa xinh.
Lúc ở nhà mình thường chọn những bộ đồ rộng.
Mình có thể đổi góc nhìn để bạn xem rõ hơn.
Nào, bắt đầu từ phần đế nhé.
Món này để trên bàn thì có vừa không?
Hơi khó thấy, nên mình sẽ đưa lại gần.
Chỉ cần nhìn qua là thấy sự khác nhau.
Giữa hai màu ấy, mình thích màu thứ hai hơn.
Bạn đặt máy sát bên cửa sổ hay trên kệ?
Nhẹ tay một chút để tránh làm xô lệch.
Thử ngắm từ phía trước xem có gì đặc biệt.
Màu xanh lam và màu ghi trông thật dịu.
Ngày mai mình sẽ quay lại với một món mới."""
    return native.splitlines() + [line for pair in TIPS.values() for line in pair]


def generate(path):
    from speech import voice, SynthesisConfig
    speaker = voice()
    rows = {}
    for i, text in enumerate(sentences()):
        for style, scale in enumerate((1.22, 1.12, 1.0)):
            conf = SynthesisConfig(length_scale=scale, noise_scale=.48, noise_w_scale=.28)
            for n, part in enumerate(speaker.synthesize(text, syn_config=conf, include_alignments=True)):
                codes, marks = align(part)
                x = features(part.audio_float_array, part.sample_rate, codes, style-1)
                y = targets(codes, marks, x, style-1)
                rows[f"line_{i}_{style}_{n}"] = np.column_stack((x,y)).astype("f4")
        if i % 15 == 0:
            print("Sentences", i+1, flush=True)
    np.savez_compressed(path, **rows)


# Animator targets for jaw, protrusion, spread, seal, tooth exposure and lower-lip tuck.
# These are authored labels, not motion capture. Interpolate across syllables using
# different lead times for the lips and the heavier jaw.
KEYS = np.array([
    [0,0,0,0,0,0], [.10,.04,.07,0,.02,0], [.015,0,.05,1,0,0],
    [.14,.01,.14,0,.68,1], [.19,.07,.34,0,.82,.09], [.21,.04,.23,0,.41,.05],
    [.26,.08,.13,0,.13,0], [.84,.03,.20,0,.26,0], [.48,.02,.63,0,.46,0],
    [.26,.00,.91,0,.66,0], [.67,.66,.00,0,.08,0], [.47,.85,0,0,.04,0],
    [.28,1.,.00,0,.00,0], [.41,.12,.20,0,.11,0], [.24,.21,.25,0,.21,0]
],dtype="f4")


def targets(codes, marks, x, style):
    from cinema import CONTEXT
    energy = x[:,CONTEXT.index(0)*(len(PHONES)+8)]
    local = smooth(energy, 2.4)
    emphasis = np.clip(local-smooth(energy,15),-.22,.25)
    t = KEYS[codes].copy()
    # Lip rounding starts before the nucleus, and decays as the next word begins.
    t[:,1] = np.maximum(t[:,1], .74*t[np.minimum(np.arange(len(t))+4,len(t)-1),1])
    t[:,0] *= np.clip(.53+.48*local+.35*emphasis+.056*style+.15*smooth(marks,4),.48,1.12)
    t[:,2] *= 1.+.07*style
    t[:,4] *= .89+.10*style
    y = np.stack([smooth(v,s) for v,s in zip(t.T,(2.6,3.3,2.9,1.55,2.5,2.2))],1)
    y[:,3] = np.minimum(1.,1.45*y[:,3])
    y[:,0] *= 1.-.55*y[:,3]
    y[:,2] *= 1.-.67*y[:,1]
    y[:,4] *= 1.-.76*y[:,1]
    y *= np.clip((smooth(energy,3)-.035)*3.1,0,1)[:,None]
    return np.clip(y,0,1)


def fit(data, dest):
    from sklearn.neural_network import MLPRegressor
    from threadpoolctl import threadpool_limits
    from cinema import forward
    with np.load(data, allow_pickle=False) as archive:
        train, valid = [], []
        for name in archive.files:
            # All three readings of a sentence always belong to one partition.
            (valid if int(name.split("_")[1])%8 == 0 else train).append(archive[name])
    tr, va = np.vstack(train), np.vstack(valid)
    x, y = tr[:,:-6], tr[:,-6:]
    xv, yv = va[:,:-6], va[:,-6:]
    model = MLPRegressor(hidden_layer_sizes=(96,48), activation="relu", solver="adam",
                         batch_size=384, learning_rate_init=.0022, random_state=29, alpha=.001)
    best, stale = np.inf, 0
    with threadpool_limits(limits=1):
        for i in range(42):
            model.partial_fit(x,y)
            layers = list(zip(model.coefs_, model.intercepts_))
            pred = forward(xv, layers)
            mae = np.abs(yv-pred).mean(0)
            if i%5==0:
                print("epoch",i+1,"validation MAE",mae,flush=True)
            if float(mae.mean()) < best-.00001:
                best, stale = float(mae.mean()), 0
                saved = [(w.copy(), b.copy()) for w,b in layers]
                metrics = dict(epoch=i+1, train_frames=len(tr), test_frames=len(va),
                               test_mae=mae.tolist(), constant_mae=np.abs(yv-y.mean(0)).mean(0).tolist(),
                               sentences=len(sentences()), recordings=len(train)+len(valid))
            else:
                stale += 1
                if stale>=6:
                    break
    if not np.isfinite(best) or best >= np.mean(metrics["constant_mae"]):
        raise ValueError("Validation failed, keeping previous model")
    params = {f"w{i}":w for i,(w,b) in enumerate(saved)}
    params.update({f"b{i}":b for i,(w,b) in enumerate(saved)})
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, version=1, metrics=json.dumps(metrics), **params)
    tmp.replace(dest)
    print(json.dumps(metrics,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("tmp/voice_training.npz"))
    parser.add_argument("--output",type=Path,default=WEIGHTS)
    args=parser.parse_args()
    args.data.parent.mkdir(parents=True,exist_ok=True)
    if not args.data.exists():
        generate(args.data)
    fit(args.data,args.output)
