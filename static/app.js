"use strict";
const $ = id => document.getElementById(id);
const player = $("player");
const intro = new Audio("/static/hello.mp3");
const sampleButtons = document.querySelectorAll("[data-sample]");
let files = [], urls = [], sample = "", working = false, current = null;
let quietPreview = false;
let pending = null;
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
function uploadState(state = "", label = "", retry = false) {
  const box = $("uploadState");
  box.hidden = !state;
  box.setAttribute("data-state", state);
  box.textContent = label;
  $("retry").hidden = !retry;
  $("retry").textContent = pending?.interrupted ? "Tiếp tục dựng" : pending?.id ? "Xem tiếp tiến độ" : "Thử lại";
}
function clearPending() {
  pending = null;
  uploadState();
  message();
}
const icon = (id, name) => $(id).querySelector("use").setAttribute("href", "#" + name);
const clock = n => Math.floor(n / 60) + ":" + String(Math.floor(n % 60)).padStart(2, "0");
const message = (s = "") => {
  $("error").textContent = s;
  $("error").hidden = !s;
};
function source(path) {
  player.pause();
  if (quietPreview) player.muted = false;
  quietPreview = false;
  $("unmute").hidden = true;
  const version = path.startsWith("/static/") ? "?v=14" : "";
  player.poster = path + ".jpg" + version;
  player.src = path + ".mp4" + version;
  player.load();
  $("center").hidden = false;
}
async function autoplay() {
  // Some browsers allow playback before the first click only with sound off.
  try { await player.play(); }
  catch (e) {
    if (e.name !== "NotAllowedError") return;
    quietPreview = true;
    player.muted = true;
    try { await player.play(); } catch { $("center").hidden = false; }
  }
}
function play() {
  if (!player.paused) return player.pause();
  intro.pause();
  if (quietPreview) {
    quietPreview = false;
    player.muted = false;
  }
  player.play().catch(() => message("Trình duyệt chưa phát được video. Bạn có thể tải tệp MP4 về máy."));
}
for (const id of ["toggle", "center", "player"]) $(id).onclick = play;
for (const event of ["play", "pause", "ended"]) player.addEventListener(event, () => {
  icon("toggle", player.paused ? "play" : "pause");
  $("center").hidden = !player.paused;
});
function timing() {
  const position = clock(player.currentTime);
  const length = clock(player.duration || 0);
  if ($("time").textContent !== position) $("time").textContent = position;
  if ($("length").textContent !== length) $("length").textContent = length;
  const percent = player.duration ? 100 * player.currentTime / player.duration : 0;
  $("seek").value = percent;
  $("seek").style.background = "linear-gradient(to right, var(--accent) " + percent + "%, #e7e2e5 " + percent + "%)";
}
player.ontimeupdate = player.onloadedmetadata = timing;
// Keep the playhead in step with presented video frames, including after seeking.
if (player.requestVideoFrameCallback) {
  let pendingFrame;
  const followFrame = () => {
    timing();
    if (!player.paused) pendingFrame = player.requestVideoFrameCallback(followFrame);
  };
  player.addEventListener("play", followFrame);
  player.addEventListener("pause", () => player.cancelVideoFrameCallback(pendingFrame));
}
$("seek").oninput = () => { if (player.duration) player.currentTime = player.duration * $("seek").value / 100; };
player.onvolumechange = () => {
  icon("volume", player.muted ? "mute" : "sound");
  $("unmute").hidden = !player.muted;
};
$("volume").onclick = () => {
  quietPreview = false;
  player.muted = !player.muted;
};
$("unmute").onclick = () => {
  player.muted = false;
  if (quietPreview || player.ended) player.currentTime = 0;
  quietPreview = false;
  if (player.paused) play();
};
$("fullscreen").onclick = async () => {
  player.controls = true;
  try {
    if (player.requestFullscreen) await player.requestFullscreen();
    else player.webkitEnterFullscreen();
  } catch { player.controls = false; message("Trình duyệt chưa hỗ trợ chế độ toàn màn hình."); }
};
document.onfullscreenchange = () => { player.controls = !!document.fullscreenElement; };
$("listen").onclick = () => {
  if (!intro.paused) return intro.pause();
  player.pause();
  intro.currentTime = 0;
  intro.play().catch(() => message("Không mở được tệp giọng mẫu."));
};
intro.onpause = intro.onplay = () => {
  $("listen").querySelector("span").textContent = intro.paused ? "Nghe thử" : "Dừng";
  icon("listen", intro.paused ? "wave" : "pause");
};

const isMinh = () => $("actor").value === "minh";
const isFlow = () => !isMinh() && $("flow").checked;
const multi = () => isFlow() && $("direction").value === "demo";
const fixed = () => isFlow() && !multi();
const enhanced = () => multi() && $("motionQuality").value === "enhanced";
function canTryOn() {
  return !sample && !isMinh() && (isFlow() || $("presentation").value === "auto") &&
    (!enhanced() || ["auto","demonstrate"].includes($("productInteraction").value));
}
function updateMotion() {
  $("tryOnPanel").hidden = !canTryOn();
  $("motionPanel").hidden = !multi();
  $("motionQuality").disabled = !multi();
  $("motionSettings").hidden = $("motionSettings").disabled = !enhanced();
  const hints = {
    hold: "Ưu tiên cầm sản phẩm. Nếu ảnh thiếu góc nhìn hoặc khó xác định điểm cầm, Linh sẽ chọn cảnh an toàn hơn.",
    demonstrate: "Ưu tiên minh họa theo lời thoại nếu hình dáng sản phẩm phù hợp.",
    table: "Linh giới thiệu sản phẩm trên bàn. Hãy chọn ảnh rõ phần chân hoặc đáy sản phẩm.",
    none: "Linh giới thiệu sản phẩm mà không chạm tay vào sản phẩm."
  };
  $("motionHint").textContent = enhanced()
    ? hints[$("productInteraction").value] || "Linh chọn cách tương tác theo ảnh và lời thoại. Bạn có thể xem giải thích dưới video."
    : "Chọn Nâng cao để chỉnh phong cách, cử chỉ và cách giới thiệu sản phẩm.";
}
$("motionQuality").onchange = $("productInteraction").onchange = updateMotion;
const track = id => $(id).files?.[0];
let beforeVoice;
function updateTracks() {
  const sub = track("srt"), audio = track("voice");
  const live = isFlow();
  $("flowPanel").hidden = isMinh();
  $("soundInputs").hidden = !live;
  $("flowHint").hidden = live;
  updateMotion();
  $("automatic").hidden = live;
  $("files").multiple = !fixed();
  $("exampleTrack").href = multi() ? "/static/linh-demo.srt" : "/static/linh-flow.srt";
  $("angleHint").textContent = multi()
    ? "Chọn 1–5 ảnh cùng sản phẩm, ảnh đầu tiên cần thấy trọn vật. Tỷ lệ chỉ mang tính minh họa."
    : "Dùng một ảnh. Máy quay giữ nguyên góc khi Linh mặc thử hoặc giới thiệu trên bàn.";
  $("photoLimit").textContent = fixed() ? "JPG, PNG, WebP · Một ảnh, tối đa 10 MB" : "JPG, PNG, WebP · Tối đa 5 ảnh, 10 MB mỗi ảnh";
  $("script").disabled = live && !!sub;
  $("price").disabled = $("targetSeconds").disabled = $("notes").disabled =
    $("script").disabled || !!$("script").value.trim();
  $("clearTrack").hidden = !sub && !audio;
  if (live && audio && beforeVoice === undefined) {
    beforeVoice = $("music").checked;
    $("music").checked = false;
  } else if ((!live || !audio) && beforeVoice !== undefined) {
    $("music").checked = beforeVoice;
    beforeVoice = undefined;
  }
  $("trackStatus").textContent = audio
    ? (sub ? "Dùng tiếng gốc của tệp, kể cả nhạc có sẵn. MP4 chỉ lấy âm thanh. Hãy dùng giọng riêng để căn môi tốt hơn." : "Chọn thêm SRT khớp với giọng đọc.")
    : sub ? "Linh sẽ đọc nội dung SRT và giữ các mốc thời gian. Tắt Phụ đề để chỉ xuất chữ ra tệp riêng."
          : "Chọn SRT để Linh tự đọc theo mốc. Nếu để trống cả hai tệp, Linh dùng lời tự viết hoặc lời bạn nhập.";
}
$("srt").onchange = $("voice").onchange = () => { clearPending(); refresh(); };
$("clearTrack").onclick = () => {
  $("voice").value = $("srt").value = "";
  clearPending();
  refresh();
};
$("direction").onchange = $("flow").onchange = () => { message(); thumbs(); resetResult(); };
function actorView() {
  const male = isMinh();
  intro.pause();
  intro.src = male ? "/static/minh-hello.mp3" : "/static/hello.mp3";
  $("voiceLabel").textContent = male ? "Nam · Tiếng Việt" : "Nữ · Tiếng Việt";
  $("portrait").style.backgroundImage = male ? "url('/static/minh.jpg')" : "";
  $("minhInfo").hidden = !male;
  $("highlightRow").hidden = $("captionsRow").hidden = male;
}
$("actor").onchange = () => {
  actorView();
  thumbs();
  resetResult();
};
function refresh() {
  updateTracks();
  $("create").querySelector("span").textContent = current ?
    (sample || files.length ? "Tạo lại video" : "Chọn ảnh mới") : "Tạo video";
  $("group").disabled = !!sample;
  $("localMode").hidden = !!sample || isMinh() || isFlow();
  $("faithfulRow").hidden = $("fitHint").hidden = $("tryOn").checked || !!sample || isMinh() || isFlow() || $("presentation").value!=="auto";
  $("highlight").disabled = !$("captions").checked;
  $("format").textContent = "MP4 · " + ($("quality").value==="draft"?"720 × 1280":"1080 × 1920") + " · 30 fps";
}
$("tryOn").onchange = refresh;
$("script").oninput = updateTracks;
$("captions").onchange = $("quality").onchange = $("presentation").onchange = refresh;
function resetResult() {
  clearPending();
  current = null;
  window.history.replaceState(null, "", location.pathname + (isMinh() ? "?actor=minh" : multi() ? "?mode=demo" : isFlow() ? "?mode=flow" : ""));
  $("result").hidden = true;
  $("format").hidden = false;
  $("badge").textContent = "Video mẫu";
  source("/static/" + (isMinh() ? "minh" : multi() ? "linh-demo" : isFlow() ? "linh-flow" : sample || "cardigan"));
  refresh();
}
function thumbs() {
  urls.filter(url => url.startsWith("blob:")).forEach(url => URL.revokeObjectURL(url));
  urls = files.map(f => URL.createObjectURL(f));
  if (sample) urls.push("/static/" + sample + ".png");
  $("chosen").hidden = !urls.length;
  $("drop").hidden = !!urls.length;
  $("thumbs").replaceChildren();
  for (const [index,url] of urls.entries()) {
    const img = new Image();
    img.src = url;
    img.alt = "Sản phẩm đã chọn";
    const cell = document.createElement("div");
    cell.classList.add("photo");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.classList.add("remove");
    remove.textContent = "×";
    remove.title = "Bỏ ảnh " + (index+1) + ", giữ nội dung";
    remove.setAttribute("aria-label",remove.title);
    remove.onclick = () => choose(files.filter((_,i) => i!==index), "", false);
    cell.append(img, remove);
    $("thumbs").append(cell);
  }
  if (!fixed() && !sample && files.length < 5) {
    const add = document.createElement("button");
    add.type = "button";
    add.textContent = "+";
    add.title = "Thêm góc chụp";
    add.onclick = () => $("files").click();
    $("thumbs").append(add);
  }
  sampleButtons.forEach(b => b.classList.toggle("active", b.dataset.sample === sample));
}
function choose(next, example = "", autoStart = true) {
  if (working) return;
  if (fixed() && next.length > 1) return message("Quay liền cảnh dùng một ảnh. Hãy chọn lại một ảnh hoặc tắt chế độ này.");
  if (next.length > 5) return message("Mỗi video dùng tối đa 5 ảnh của một sản phẩm.");
  if (next.some(f => !f.size)) return message("Ảnh trống. Hãy chọn lại tệp.");
  if (next.some(f => (!["image/png","image/webp","image/jpeg"].includes(f.type) && !/\.(png|jpe?g|webp)$/i.test(f.name)) || f.size > 10*1024*1024))
    return message("Chỉ nhận JPG, PNG hoặc WebP tối đa 10 MB mỗi ảnh.");
  message();
  files = next;
  sample = example;
  thumbs();
  resetResult();
  if (autoStart && !isFlow() && (files.length || sample) && $("auto").checked) create();
}
$("files").onchange = e => {
  if (e.target.files.length) choose([...files, ...e.target.files]);
  e.target.value = "";
};
$("reset").onclick = () => {
  for (const k of ["name", "notes", "script", "price", "targetSeconds"]) $(k).value = "";
  $("group").value = "auto";
  $("presentation").value = "auto";
  choose([]);
};
sampleButtons.forEach(button => button.onclick = () => {
  $("reset").click();
  choose([], button.dataset.sample);
});
for (const type of ["dragover", "drop"]) window.addEventListener(type, e => e.preventDefault());
$("drop").ondragover = () => $("drop").classList.add("drag");
$("drop").ondragleave = () => $("drop").classList.remove("drag");
$("drop").ondrop = e => {
  e.preventDefault();
  $("drop").classList.remove("drag");
  if (e.dataTransfer.files.length) choose([...e.dataTransfer.files]);
};

function progress(percent, title) {
  $("status").textContent = title;
  $("progress").querySelector("progress").value = percent;
  $("percent").textContent = percent + "%";
}
function busy(on) {
  working = on;
  $("progress").hidden = !on;
  for (const id of ["controls","history","toggle","fullscreen","volume","seek"]) $(id).disabled = on;
  if (on) {
    player.pause();
    intro.pause();
    $("result").hidden = true;
    $("badge").textContent = "Đang dựng";
    progress(0, "Đang đọc ảnh");
    if (innerWidth <= 820) $("progress").scrollIntoView({behavior:"smooth", block:"center"});
  }
}
// One logical submission can cross several HTTP connections.
async function api(path, opts = {}) {
  const posting = opts.method === "POST";
  for (let attempt = 0; attempt < 3; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), posting ? 90000 : 12000);
    try {
      const response = await fetch("/api/" + path, {...opts, signal:controller.signal});
      const json = response.headers.get("content-type")?.includes("application/json");
      const data = json ? await response.json() : null;
      if (!response.ok || !data) {
        const fallback = {
          403:"Hãy mở lại Linh Studio trên máy.",
          413:"Tệp quá lớn. Mỗi ảnh tối đa 10 MB và bản thu tối đa 64 MB.",
          429:"Hàng đợi đã đầy. Hãy thử lại sau ít phút.",
        }[response.status] || "Linh Studio chưa xử lý được yêu cầu. Mã HTTP " + response.status + ".";
        const error = new Error(data?.error || fallback);
        error.status = response.status;
        throw error;
      }
      return data;
    } catch (e) {
      const transient = e.status == null || [408,429,502,503,504].includes(e.status);
      if (!transient || attempt === 2) {
        if (e.status) throw e;
        throw Error(controller.signal.aborted ? "Hết thời gian chờ Linh Studio. Hãy thử lại."
          : "Mất kết nối hoặc phản hồi không hợp lệ. Kiểm tra Linh Studio đang chạy rồi thử lại.");
      }
    } finally { clearTimeout(timer); }
    if (working) uploadState("retry", "Đang kết nối lại, lần " + (attempt+1) + "/2…");
    await pause(600 * 2**attempt);
  }
}
function newSubmission(form) {
  const fields = [...form.entries()];
  if (pending?.fields && fields.length === pending.fields.length &&
      fields.every(([k,v],i) => k===pending.fields[i][0] && v===pending.fields[i][1])) return pending;
  const key = Array.from(crypto.getRandomValues(new Uint8Array(16)), n => n.toString(16).padStart(2,"0")).join("");
  return {fields, key};
}
function show(data) {
  current = data;
  window.history.replaceState(null, "", "#job=" + data.id);
  const path = "/media/" + data.id;
  source(path);
  $("title").textContent = data.title;
  $("copy").textContent = data.script;
  const result = data.checks;
  $("checks").hidden = !result;
  if (result) {
    const stats = result.width && result.height ?
      result.width+" × "+result.height+" · "+result.fps+" fps · "+result.mbps+" Mbps · 48 kHz" : "";
    const decision = result.motion_v3?.decision;
    const models = result.motion_v3?.models;
    const active = [models?.actions === 3 ? "Motion 3" : models?.kinetic && "Motion 2", models?.body === "balanced" && "thân và cổ", models?.lips === "refined" && "khẩu hình",
                    models?.reach === "adaptive" && "cầm chai và hộp"].filter(Boolean);
    const motionInfo = active.length ? "Cấu hình mô hình mới · " + active.join(", ") + "." : "";
    const labels={showcase:"Phom khi mặc",worn_detail:"Cận cảnh trên người",handheld:"Linh cầm điện thoại",pickup:"Cầm và xoay",listen:"Đeo / mặc",adjust:"Chỉnh sản phẩm",table:"Trên bàn",floor:"Đứng cạnh",detail:"Cận chi tiết",palm:"Trên tay",photo:"Ảnh gốc",side:"Góc nghiêng",portrait:"Cận mặt"};
    const action = result.motion_v3?.phone_action;
    if (action?.action === "transfer") labels.pickup = "Đổi tay cầm máy";
    if (action?.action === "swipe") labels.pickup = "Vuốt màn hình";
    const angles=(result.angles||[]).map((k,i)=>
      (Number.isFinite(result.cuts?.[i]) ? clock(result.cuts[i])+" " : "") + (k === "handheld" && action?.action === "ear" &&
        result.cuts?.[i] <= action.anchor && action.anchor < result.cuts?.[i+1] ?
        "Đưa máy lên tai" : labels[k] || "Sản phẩm"));
    const contact=result.pickup ? "Cầm sản phẩm · " + result.pickup.held_frames + " khung cận khi cầm · phần nhìn thấy tối thiểu " + Math.floor(result.pickup.min_visible*100) + "%" : "";
    const restored=data.checkpoint?.reused_frames ? "Đã dùng lại "+data.checkpoint.reused_frames+" khung từ lần dựng trước." : "";
    const fit = result.try_on;
    const wardrobe = fit ? "Mặc thử · Ảnh " + fit.source + " dùng xuyên suốt " + fit.shots + " cảnh." : "";
    $("checks").textContent = [stats,wardrobe,motionInfo,decision,angles.join(" · "),contact,restored,...(result.warnings || [])].filter(Boolean).join("\n");
    $("checks").hidden = !$("checks").textContent;
  }
  if (data.presentation) {
    const mode = result?.try_on?.presentation || data.presentation;
    $("flow").checked = ["flow","demo"].includes(mode);
    if ($("flow").checked) $("direction").value = mode;
    if (result?.try_on && !pending?.fields) $("tryOn").checked = true;
    // Restore choices on history/reload without replacing edits after a live submit.
    if (mode === "demo" && !pending?.fields) {
      const motion = result?.motion_v3;
      $("motionQuality").value = motion?.mode === "enhanced" ? "enhanced" : "standard";
      $("reviewStyle").value = motion?.style || "natural";
      $("movementIntensity").value = motion?.intensity || "natural";
      $("productInteraction").value = motion?.interaction || "auto";
    }
    $("actor").value = data.presentation === "minh" ? "minh" : "linh";
    actorView();
  }
  const scenes = {demo:"Linh · Dùng thử",flow:"Linh · Liền cảnh",minh:"Minh · Chỉ tay",table:"Trên bàn", floor:"Đứng cạnh", palm:"Trên tay", photo:"Nguyên ảnh", wear:"Mặc hoặc đeo"};
  $("badge").textContent = (data.sample && !isMinh() && !isFlow() ? "Cảnh mẫu" : scenes[data.presentation] || "Trên máy");
  $("format").hidden = true;
  $("result").hidden = false;
  $("download").href = path + ".mp4";
  $("subtitles").href = path + ".srt";
  $("edit").hidden = (!sample && !files.length) || !!result?.srt_cues;
  refresh();
}
$("edit").onclick = () => {
  $("options").open = true;
  $("script").value = current.script;
  updateTracks();
  $("script").focus();
};
async function poll(id) {
  const until = Date.now() + 30 * 60 * 1000;
  while (Date.now() < until) {
    let data;
    try { data = await api("job/" + id); }
    catch (e) {
      if (e.status === 404) pending = null;
      throw e;
    }
    if (data.state === "paused" || (data.state === "error" && data.recoverable)) {
      pending = {id, interrupted:true};
      throw Error(data.message + " Có thể tiếp tục từ mốc gần nhất hoặc tải lại trang để hủy.");
    }
    if (data.state === "error") {
      pending = null;
      throw Error(data.message || "Chưa dựng được video. Kiểm tra ảnh và lời thoại.");
    }
    if (data.state === "done" && data.id === id) {
      show(data);
      pending = null;
      uploadState("success", "Đã tạo video. Bạn có thể xem và tải MP4.");
      return;
    }
    if (!["queued","working"].includes(data.state)) throw Error("Trạng thái dựng video không hợp lệ.");
    uploadState("accepted", "Đã nhận ảnh. " + data.message);
    progress(data.progress, data.message);
    await pause(data.state === "queued" ? 1600 : 800);
  }
  throw Error("Video vẫn đang xử lý. Bấm xem tiếp tiến độ để kiểm tra mà không gửi lại ảnh.");
}
function failed(e) {
  $("badge").textContent = "Chưa hoàn tất";
  uploadState("failed", pending?.id ? "Đã gửi ảnh, đang chờ kết quả." : "Lượt tạo chưa thành công.", !!pending || files.length > 0 || !!sample);
  message(e.message);
}
async function resumeJob(id) {
  busy(true);
  message();
  uploadState("accepted","Đang kiểm tra video đã gửi…");
  try { await poll(id); await autoplay(); }
  catch (e) { failed(e); }
  finally { busy(false); refresh(); }
}
async function recoverJob(id,cancel=false) {
  if (working) return;
  if (cancel && !window.confirm("Xóa tệp tạm của lượt dựng dở này?")) return;
  busy(true);
  message();
  const body=new FormData();
  body.set("action",cancel?"cancel":"resume");
  try {
    await api("recovery/"+id,{method:"POST",body,headers:{"X-Linh-Studio":"1"}});
    document.querySelector('[data-resume="'+id+'"]')?.closest(".resumable").remove();
    if (!$("recovery").querySelector(".resumable")) $("recovery").hidden=true;
    if(cancel){
      if(pending?.id===id) resetResult();
      return;
    }
    pending={id};
    window.history.replaceState(null,"","#job="+id);
    await resumeJob(id);
  } catch(e) { message(e.message); }
  finally { busy(false); }
}
document.querySelectorAll("[data-resume]").forEach(b=>b.onclick=()=>recoverJob(b.dataset.resume));
document.querySelectorAll("[data-cancel]").forEach(b=>b.onclick=()=>recoverJob(b.dataset.cancel,true));
$("retry").onclick = () => {
  if (!working && pending?.interrupted) return recoverJob(pending.id);
  if (!working) return pending?.id ? resumeJob(pending.id) : create();
};
async function create() {
  if (working) return;
  if (!files.length && !sample) return $("files").click();
  if (fixed() && files.length>1) return message("Chọn một ảnh để quay liền cảnh.");
  if (multi() && $("motionQuality").value === "cinematic")
    return message("Chế độ Cinematic AI chưa được hỗ trợ. Hãy chọn Tiêu chuẩn hoặc Nâng cao.");
  if (isFlow() && track("voice") && !track("srt")) return message("Hãy chọn thêm SRT khớp bản thu.");
  if (isFlow() && track("voice")?.size > 64*1024*1024) return message("Bản thu vượt giới hạn 64 MB.");
  const form = new FormData();
  for (const k of ["delivery","name","notes","script","group","tone"]) form.set(k, $(k).value);
  if (!$("script").value.trim() && !(isFlow() && track("srt"))) {
    if ($("price").value) {
      if (!/^[1-9][0-9]{0,11}$/.test($("price").value)) return message("Hãy nhập giá bằng số đồng, không dùng dấu phân cách.");
      form.set("price",$("price").value);
    }
    if ($("targetSeconds").value) form.set("target_seconds",$("targetSeconds").value);
  }
  form.set("quality",$("quality").value || "standard");
  form.set("highlight",$("highlight").checked?"1":"0");
  form.set("try_on", canTryOn() && $("tryOn").checked ? "1" : "0");
  form.set("faithful",$("faithful").checked?"1":"0");
  form.set("presentation", isMinh() ? "minh" : multi() ? "demo" : isFlow() ? "flow" : sample ? "auto" : $("presentation").value || "auto");
  // Keep the original payload for standard, single-shot and Minh reviews.
  if (enhanced()) {
    form.set("motion_quality", "enhanced");
    form.set("review_style", $("reviewStyle").value);
    form.set("movement_intensity", $("movementIntensity").value);
    form.set("product_interaction", $("productInteraction").value);
  }
  for (const k of ["captions","music"]) form.set(k, $(k)?.checked ? "1" : "0");
  if (isMinh()) form.set("captions","0");
  if (isFlow() && track("srt")) {
    form.set("script","");
    form.set("notes","");
    form.append("srt",track("srt"));
    if (track("voice")) form.append("voice",track("voice"));
  }
  for (const file of files) form.append("images", file);
  if (sample) form.set("sample", sample);
  message();
  pending = newSubmission(form);
  if (pending.id) return resumeJob(pending.id);
  busy(true);
  uploadState("uploading", "Đang tải ảnh và kiểm tra tệp…");
  try {
    const job = await api("create", {method:"POST",body:form,
      headers:{"X-Linh-Studio":"1","Idempotency-Key":pending.key}});
    if (!/^[a-f0-9]{32}$/.test(job.id)) throw Error("Mã video trả về không hợp lệ.");
    pending.id = job.id;
    window.history.replaceState(null, "", "#job=" + job.id);
    await poll(job.id);
    await autoplay();
  } catch(e) {
    if (e.status === 409) pending = null;
    failed(e);
  } finally {
    busy(false);
    refresh();
  }
}
$("form").onsubmit = e => { e.preventDefault(); create(); };
function modal(help) {
  player.pause();
  $("dialogTitle").textContent = help ? "Hướng dẫn sử dụng" : "Thư viện video";
  $("instructions").hidden = !help;
  $("items").hidden = help;
  $("modal").showModal();
}
$("dismiss").onclick = () => $("modal").close();
$("guide").onclick = () => modal(true);
$("history").onclick = async () => {
  const list = $("items");
  list.textContent = "";
  modal(false);
  try {
    const items = await api("history");
    if (!items.length) {
      const p = document.createElement("p");
      p.textContent = "Chưa có video. Video bạn tạo sẽ được lưu ở đây.";
      list.append(p);
    }
    for (const item of items) {
      const b = document.createElement("button");
      const img = new Image();
      img.src = "/media/" + item.id + ".jpg";
      img.alt = "";
      const label = document.createElement("span"), info = document.createElement("small");
      label.textContent = item.title;
      info.textContent = clock(item.duration) + " · " + new Date(item.created).toLocaleString("vi-VN");
      label.append(info);
      b.append(img,label);
      b.onclick = () => {
        $("modal").close();
        clearPending();
        show(item);
        $("edit").hidden = true;
        $("player").scrollIntoView({block:"center"});
        autoplay();
      };
      list.append(b);
    }
  } catch(e) { list.textContent = e.message; }
};
refresh();
$("boot").hidden = true;
async function startStudio() {
  const job = /^#job=([a-f0-9]{32})$/.exec(location.hash);
  if (job) {
    pending = {id:job[1]};
    await resumeJob(job[1]);
  } else {
    if (location.search === "?mode=flow" || location.search === "?mode=demo") {
      $("direction").value = location.search === "?mode=demo" ? "demo" : "flow";
      $("flow").checked = true;
      resetResult();
    } else if (location.search === "?actor=minh") {
      $("actor").value = "minh";
      actorView();
      resetResult();
    }
    // Start the selected sample silently until the user asks for sound.
    quietPreview = true;
    player.muted = true;
    await autoplay();
  }
}
startStudio();
