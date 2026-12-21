"use strict";
const $ = id => document.getElementById(id);
const player = $("player");
const intro = new Audio("/static/hello.mp3");
const sampleButtons = document.querySelectorAll("[data-sample]");
let files = [], urls = [], sample = "", working = false, current = null;
let quietPreview = false;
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
const track = id => $(id).files?.[0];
let beforeVoice;
function updateTracks() {
  const sub = track("srt"), audio = track("voice");
  const live = isFlow();
  $("flowPanel").hidden = isMinh();
  $("soundInputs").hidden = !live;
  $("automatic").hidden = live;
  $("files").multiple = !fixed();
  $("exampleTrack").href = multi() ? "/static/linh-demo.srt" : "/static/linh-flow.srt";
  $("angleHint").textContent = multi()
    ? "Chọn 1–5 ảnh cùng sản phẩm. Linh sẽ đeo, mặc hoặc cầm khi ảnh phù hợp. Cảnh dùng thử mô phỏng tỷ lệ. Xem lại logo và màu với ảnh gốc."
    : "Dùng một ảnh. Linh giới thiệu sản phẩm trên bàn, máy quay giữ nguyên góc.";
  $("photoLimit").textContent = fixed() ? "JPG, PNG, WebP · Một ảnh, tối đa 10 MB" : "JPG, PNG, WebP · Tối đa 5 ảnh, 10 MB mỗi ảnh";
  $("script").disabled = $("notes").disabled = live && !!sub;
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
$("srt").onchange = $("voice").onchange = () => { message(); refresh(); };
$("clearTrack").onclick = () => {
  $("voice").value = $("srt").value = "";
  message();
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
  $("faithfulRow").hidden = $("fitHint").hidden = !!sample || isMinh() || isFlow() || $("presentation").value!=="auto";
  $("highlight").disabled = !$("captions").checked;
  $("format").textContent = "MP4 · " + ($("quality").value==="draft"?"720 × 1280":"1080 × 1920") + " · 30 fps";
}
$("captions").onchange = $("quality").onchange = $("presentation").onchange = refresh;
function resetResult() {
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
  for (const url of urls) {
    const img = new Image();
    img.src = url;
    img.alt = "Sản phẩm đã chọn";
    $("thumbs").append(img);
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
function choose(next, example = "") {
  if (working) return;
  if (fixed() && next.length > 1) return message("Quay liền cảnh dùng một ảnh. Hãy chọn lại một ảnh hoặc tắt chế độ này.");
  if (next.length > 5) return message("Mỗi video dùng tối đa 5 ảnh của một sản phẩm.");
  if (next.some(f => (!["image/png","image/webp","image/jpeg"].includes(f.type) && !/\.(png|jpe?g|webp)$/i.test(f.name)) || f.size > 10*1024*1024))
    return message("Chỉ nhận JPG, PNG hoặc WebP tối đa 10 MB mỗi ảnh.");
  message();
  files = next;
  sample = example;
  thumbs();
  resetResult();
  if (!isFlow() && (files.length || sample) && $("auto").checked) create();
}
$("files").onchange = e => {
  if (e.target.files.length) choose([...files, ...e.target.files]);
  e.target.value = "";
};
$("reset").onclick = () => {
  for (const k of ["name", "notes", "script"]) $(k).value = "";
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
async function api(path, opts) {
  const response = await fetch("/api/" + path, opts);
  if (!response.headers.get("content-type")?.includes("application/json"))
    throw Error("Không nhận được phản hồi hợp lệ từ Linh Studio.");
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "Không thể xử lý yêu cầu.");
  return data;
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
    const stats = result.width+" × "+result.height+" · "+result.fps+" fps · "+result.mbps+" Mbps · 48 kHz";
    const labels={listen:"Đeo / mặc",adjust:"Chỉnh sản phẩm",table:"Trên bàn",floor:"Đứng cạnh",detail:"Cận chi tiết",palm:"Trên tay",photo:"Ảnh gốc",side:"Góc nghiêng",portrait:"Cận mặt"};
    const angles=(result.angles||[]).map((k,i)=>clock(result.cuts[i])+" "+labels[k]);
    $("checks").textContent = [stats,angles.join(" · "),...result.warnings].filter(Boolean).join("\n");
  }
  if (data.presentation) {
    $("flow").checked = ["flow","demo"].includes(data.presentation);
    if ($("flow").checked) $("direction").value = data.presentation;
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
  $("script").focus();
};
async function poll(id) {
  while (true) {
    const data = await api("job/" + id);
    if (data.state === "error") throw Error(data.message);
    if (data.state === "done") return show(data);
    progress(data.progress, data.message);
    await new Promise(resolve => setTimeout(resolve, 550));
  }
}
async function create() {
  if (working) return;
  if (!files.length && !sample) return $("files").click();
  if (fixed() && files.length>1) return message("Chọn một ảnh để quay liền cảnh.");
  if (isFlow() && track("voice") && !track("srt")) return message("Hãy chọn thêm SRT khớp bản thu.");
  if (isFlow() && track("voice")?.size > 64*1024*1024) return message("Bản thu vượt giới hạn 64 MB.");
  const form = new FormData();
  for (const k of ["delivery","name","notes","script","group","tone"]) form.set(k, $(k).value);
  form.set("quality",$("quality").value || "standard");
  form.set("highlight",$("highlight").checked?"1":"0");
  form.set("faithful",$("faithful").checked?"1":"0");
  form.set("presentation", isMinh() ? "minh" : multi() ? "demo" : isFlow() ? "flow" : sample ? "auto" : $("presentation").value || "auto");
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
  busy(true);
  try {
    const job = await api("create", {method:"POST",body:form,headers:{"X-Linh-Studio":"1"}});
    window.history.replaceState(null, "", "#job=" + job.id);
    await poll(job.id);
    await autoplay();
  } catch(e) {
    if (current) show(current);
    else $("badge").textContent = "Video mẫu";
    message(e.message);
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
    busy(true);
    try {
      await poll(job[1]);
      await autoplay();
    } catch (e) {
      $("badge").textContent = "Video mẫu";
      message(e.message);
    } finally { busy(false); }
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
