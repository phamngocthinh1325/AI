"use strict";
const $ = id => document.getElementById(id);
const api = "/api/chat/projects";
const items = ["images", "references", "script", "srt", "voice"];
const labels = {images:"Ảnh", references:"Tham chiếu", script:"TXT", srt:"SRT", voice:"Giọng"};
const blank = () => ({id:"",title:"Dự án mới",messages:[],images:[],references:[],versions:[]});
const active = job => ["working","queued"].includes(job?.state);
const objects = [];
let projects = [], project = blank(), selected = null;
let busy = false, epoch = 0, timer, key, metadata, retry;
const drafts = new Map();
let files = [];

function node(tag, value, css) {
  const el = document.createElement(tag);
  if (value != null) el.textContent = value;
  if (css) el.className = css;
  return el;
}
function button(text, action) {
  const b = node("button", text);
  b.type = "button";
  b.onclick = action;
  return b;
}
function view(name) {
  document.body.dataset.view = name;
  document.querySelectorAll("#mobile button").forEach(b =>
    b.setAttribute("aria-pressed", b.dataset.view===name));
  if (innerWidth<=800 && name!=="preview") $("player").pause();
}
function alertUser(text="", repeat) {
  $("notice").hidden = !text;
  $("notice").querySelector("span").textContent = text;
  $("retry").hidden = !repeat;
  retry = repeat;
}
async function request(path, data, idempotency) {
  const headers = {"X-Linh-Studio":"1"};
  if (idempotency) headers["Idempotency-Key"] = idempotency;
  const controller = new AbortController();
  const timeout = setTimeout(()=>controller.abort(), data?90000:15000);
  try {
    const res = await fetch(path,{headers, method:data?"POST":"GET", body:data,
      signal:controller.signal, cache:"no-store"});
    const json = await res.json().catch(()=>({error:"Máy chủ chưa phản hồi đúng định dạng."}));
    if (!res.ok || json.error) throw new Error(json.error || "Yêu cầu bị từ chối.");
    return json;
  } catch (err) {
    if (err.name==="AbortError" || err instanceof TypeError)
      throw new Error("Mất kết nối với Linh Studio. Kiểm tra máy chủ và thử lại.");
    throw err;
  } finally { clearTimeout(timeout); }
}
function activity() {
  const job = selected || project.job;
  const text = busy ? "Đang xử lý…" : !job ? "" : active(job)
    ? Math.round(job.progress||0)+"% · "+job.message
    : job.state==="done" ? "Xem video đã dựng" : "Xem thông báo dựng video";
  $("activity").hidden = !text;
  $("activity").textContent = text;
}
function watch() {
  clearTimeout(timer);
  const ticket = epoch;
  const path = selected ? "/api/job/"+selected.id : api+"/"+project.id;
  if (busy || !active(selected || project.job)) return;
  timer = setTimeout(async()=>{
    try {
      const next = await request(path);
      if (ticket!==epoch) return;
      if (selected) selected = {...next,id:selected.id};
      else project = next;
      inspect();
      listVersions();
      watch();
    } catch (err) {
      if (ticket===epoch) alertUser(err.message,watch);
    }
  },1300);
}
async function run(task) {
  if (busy) return;
  ++epoch;
  busy = true;
  $("addProject").disabled = $("composer").querySelector("fieldset").disabled = true;
  alertUser();
  activity();
  try { await task(); }
  catch (err) {
    view("chat");
    alertUser(err.message,()=>run(task));
  } finally {
    busy = false;
    $("addProject").disabled = $("composer").querySelector("fieldset").disabled = false;
    activity();
    watch();
  }
}

function resize() {
  $("message").style.height = "auto";
  $("message").style.height = $("message").scrollHeight+"px";
}
function badges() {
  objects.splice(0).forEach(url=>URL.revokeObjectURL(url));
  const area = $("files");
  area.replaceChildren();
  function remove(title, fn) {
    const b = button("",()=>{fn(); changed(); badges()});
    b.title = "Gỡ "+title;
    b.setAttribute("aria-label",b.title);
    b.append(node("span",title,"cut"),"×");
    area.append(b);
    return b;
  }
  const name = $("name").value.trim();
  if (name) remove(name,()=>{$("name").value=""});
  files.forEach(({kind,file},i)=>{
    const b = remove(labels[kind]+" · "+file.name,()=>files.splice(i,1));
    if (kind==="images" || kind==="references") {
      const img = node("img");
      img.alt = "";
      img.src = URL.createObjectURL(file);
      objects.push(img.src);
      b.prepend(img);
    }
  });
}
function changed() { key = null; alertUser(); }
function attach(kind, parts) {
  if (busy || !parts.length) return;
  const limit = kind==="images"?5:kind==="references"?3:1;
  const incoming = Array.from(parts,file=>({kind,file}));
  const next = [...files.filter(item=>limit!==1 || item.kind!==kind), ...incoming];
  if (next.filter(item=>item.kind===kind).length>limit)
    return alertUser("Tối đa "+limit+" tệp cho mục "+labels[kind]+".");
  for (const {kind:k,file} of incoming) {
    const max = {voice:64*1024, srt:128, script:4}[k] || 10240;
    if (!file.size || file.size>max*1024)
      return alertUser(file.name+" trống hoặc lớn hơn "+(max>=1024 ? max/1024+" MB." : max+" KB."));
  }
  files = next;
  changed();
  badges();
}
function remember() {
  drafts.set(project.id,{files,key,text:$("message").value,name:$("name").value,quality:$("quality").value});
}
function restore() {
  const d = drafts.get(project.id);
  files = d?.files || [];
  key = d?.key;
  $("message").value = d?.text || "";
  $("name").value = d?.name || "";
  $("quality").value = d?.quality || project.quality || "standard";
  resize();
  badges();
}
function promptText(text) {
  if (busy) return;
  if ($("message").value.trim() && !confirm("Thay nội dung đang viết?")) return;
  view("chat");
  $("message").value = text;
  changed();
  resize();
  $("message").focus();
}
function listProjects() {
  $("projects").replaceChildren();
  if (!projects.length) $("projects").append(node("p","Chưa có dự án."));
  for (const p of projects) {
    const b = button("",()=>run(async()=>{
      const next = await request(api+"/"+p.id);
      remember();
      show(next);
    }));
    b.title = p.title;
    b.append(node("span",p.title,"cut"));
    b.setAttribute("aria-current", p.id===project.id);
    $("projects").append(b);
  }
}
function listVersions() {
  $("versions").replaceChildren();
  if (!project.versions.length) $("versions").append(node("p","Chưa có video."));
  project.versions.forEach((id,i)=>{
    const b = button("Phiên bản "+(i+1),()=>run(async()=>{
      if (id===project.job?.id) {
        project = await request(api+"/"+project.id);
        selected = null;
      } else selected = {...await request("/api/job/"+id),id};
      listVersions();
      inspect();
      view("preview");
    }));
    b.setAttribute("aria-current", id===(selected||project.job)?.id);
    $("versions").prepend(b);
  });
}
function show(next) {
  project = next;
  selected = null;
  if (project.id) {
    projects = [project,...projects.filter(p=>p.id!==project.id)].map(({id,title})=>({id,title}));
    history.replaceState(null,"","#"+project.id);
  }
  $("projectTitle").textContent = project.title;
  $("provider").hidden = !project.provider;
  $("provider").textContent = project.provider || "";
  $("messages").replaceChildren();
  $("welcome").hidden = project.messages.length>0;
  for (const {role,text} of project.messages) {
    const mine = role==="user";
    const row = node("article",null,mine?"user":"assistant");
    row.append(node("h3",mine?"Bạn":"Linh Studio"),node("p",text));
    $("messages").append(row);
  }
  view("chat");
  $("conversation").scrollTop = $("conversation").scrollHeight;
  restore();
  listProjects();
  listVersions();
  inspect();
}

const captions = new Map(Object.entries({
  friendly:"Thân thiện", natural:"Tự nhiên", lively:"Năng động", soft:"Nhẹ nhàng", clear:"Rõ ràng",
  elegant:"Thanh lịch", studio:"Phòng quay", casual:"Đời thường", demonstration:"Minh họa",
  medium:"Trung cảnh", portrait:"Cận mặt", detail:"Cận sản phẩm", photo:"Cận ảnh gốc",
  pickup:"Cận thao tác", palm:"Lòng bàn tay", worn_detail:"Cận trang phục", adjust:"Cận động tác chỉnh",
  handheld:"Cầm trên tay", listen:"Chính diện", side:"Góc nghiêng", table:"Trên bàn", showcase:"Giới thiệu",
  grip:"Cầm sản phẩm", wear:"Mặc hoặc đeo", lift:"Nhấc lên", turn:"Xoay nhẹ", place:"Đặt xuống",
  collar:"Chạm cổ áo", touch:"Chạm nhẹ", swipe:"Vuốt màn hình", transfer:"Đổi tay", ear:"Đưa lên tai",
  point:"Chỉ vào sản phẩm", observe:"Nhìn sản phẩm", look_camera:"Nhìn máy quay", display:"Trưng bày",
  reframe:"Đổi cỡ cảnh", fixed:"Máy cố định", set_down:"Tiếng đặt vật", screen:"Chạm màn hình"
}));
const describe = text => captions.get(text) || text;

function inspect() {
  activity();
  const job = selected || project.job;
  const brief = job?.brief || (!selected && project.brief) || {};
  const done = job?.state==="done";
  const actor = brief.character_id==="minh"?"Minh":"Linh";
  const player = $("player");
  $("version").textContent = job ? "Bản "+(project.versions.indexOf(job.id)+1) : "";
  $("portrait").src = actor==="Minh"?"/static/minh.jpg":"/static/linh.png";
  $("portrait").alt = actor;
  $("portrait").hidden = $("placeholder").hidden = done;
  $("downloads").hidden = player.hidden = !done;
  $("job").hidden = !job || done;
  $("resume").hidden = !(job?.recoverable || job?.state==="paused") || active(job);
  $("progress").value = job?.progress || 0;
  $("progressText").textContent = job?.state==="error" ? "Lượt dựng gặp lỗi" : job?.message || "";
  if (metadata) URL.revokeObjectURL(metadata);
  if (done) {
    const url = "/media/"+job.id;
    if (player.getAttribute("src")!==url+".mp4") {
      player.poster = url+".jpg";
      player.src = url+".mp4";
    }
    $("mp4").href = url+".mp4";
    $("srtLink").href = url+".srt";
    $("jpg").href = url+".jpg";
    metadata = URL.createObjectURL(new Blob([JSON.stringify(job,null,2)],{type:"application/json"}));
    $("meta").href = metadata;
    $("meta").download = job.id+".json";
  } else if (player.hasAttribute("src")) {
    player.pause();
    player.removeAttribute("src");
    player.removeAttribute("poster");
    player.load();
  }
  const warnings = [...(job?.checks?.warnings || [])];
  if (job?.state==="error") warnings.push(job.message);
  if (selected) warnings.push("Đang xem bản cũ. Tin nhắn mới sẽ áp dụng cho bản gần nhất.");
  $("warnings").hidden = !warnings.length;
  $("warnings").textContent = warnings.join("\n");
  const specs = $("specs");
  specs.replaceChildren();
  const rows = [
    ["Nhân vật",actor],["Sản phẩm",brief.product_name || job?.title],
    ["Giọng đọc",brief.voice_id==="recording"?"Bản thu":brief.speech_style?.split("/").map(describe).join(" · ")],
    ["Phong cách",describe(brief.visual_style)],
    ["Nhạc nền",typeof brief.background_music==="boolean"?(brief.background_music?"Bật":"Tắt"):""],
    ["Thời lượng",job?.duration ? job.duration+" giây" : ""],
    ["Độ phân giải",job?.checks?.width ? job.checks.width+" × "+job.checks.height : ""]
  ];
  for (const [name,value] of rows) if (value) specs.append(node("dt",name),node("dd",value));
  $("assets").replaceChildren();
  for (const [field,label] of [["images","Ảnh sản phẩm"],["references","Ảnh đối chiếu"]]) {
    if (selected || !project[field]?.length) continue;
    const group = node("section");
    group.append(node("h3",label));
    for (const url of project[field]) {
      if (!url.startsWith("/api/chat/")) continue;
      const a = node("a"), img = node("img");
      a.href = img.src = url;
      a.target = "_blank";
      a.rel = "noopener";
      img.alt = label;
      a.append(img);
      group.append(a);
    }
    $("assets").append(group);
  }
  const script = brief.script || job?.script || "";
  $("story").hidden = !script;
  $("scriptText").textContent = script;
  $("editScript").hidden = $("another").hidden = !done || !!selected;
  const scenes = brief.scenes || [];
  $("sceneTitle").hidden = !scenes.length;
  $("sceneTitle").textContent = done ? "Phân cảnh" : "Phân cảnh dự kiến";
  $("scenes").replaceChildren();
  for (const s of scenes) {
    const li = node("li"), row = node("div",null,"row");
    row.append(node("strong","Cảnh "+s.scene_id));
    if (done && !selected)
      row.append(button("Sửa lời",()=>promptText("Sửa cảnh "+s.scene_id+": "+s.dialogue)));
    const features = [s.camera_angle,s.camera_motion,...(s.hand_actions||[]),s.product_interaction,s.sound_cue];
    const actions = Object.entries(s.action_times || {}).sort((a,b)=>a[1]-b[1]);
    li.append(row,node("small",Number(s.start_time).toFixed(1)+" – "+Number(s.end_time).toFixed(1)+" giây"),
      node("p",s.dialogue),node("small",Array.from(new Set(features.filter(Boolean).map(describe))).join(" · ")));
    if (actions.length) {
      const times = node("p");
      times.append(node("small",actions.map(([name,t])=>describe(name)+" "+Number(t).toFixed(1)+"s").join(" · ")));
      li.append(times);
    }
    if (done) li.append(button("Xem cảnh",()=>{
      player.currentTime = s.start_time;
      player.scrollIntoView({block:"center"});
      player.play().catch(()=>alertUser("Hãy bấm phát trên video."));
    }));
    $("scenes").append(li);
  }
}

async function create(title) {
  const body = new FormData();
  if (title) body.set("title",title);
  return request(api,body);
}
async function send() {
  const text = $("message").value.trim();
  if (!text && !files.length)
    return alertUser("Hãy nhập yêu cầu hoặc thêm tệp.");
  if (text.length>4000) return alertUser("Hãy rút ngắn yêu cầu còn tối đa 4.000 ký tự.");
  if (!project.id) {
    project = await create("");
    drafts.delete("");
    remember();
    show(project);
  }
  const data = new FormData();
  data.set("message",text);
  data.set("quality",$("quality").value);
  if ($("name").value.trim()) data.set("name",$("name").value.trim());
  for (const {kind,file} of files) data.append(kind,file);
  key ||= crypto.randomUUID();
  const next = await request(api+"/"+project.id+"/messages",data,key);
  drafts.delete(project.id);
  show(next);
}
$("retry").onclick = ()=>retry?.();
$("composer").onsubmit = e=>{e.preventDefault();run(send)};
$("message").onkeydown = e=>{
  if (e.key==="Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!busy) $("composer").requestSubmit();
  }
};
$("message").oninput = ()=>{changed();resize()};
$("quality").onchange = $("name").oninput = changed;
$("attach").onclose = badges;
$("chooseProduct").onclick = ()=>$("images").click();
$("more").onclick = ()=>$("attach").showModal();
for (const kind of items) $(kind).onchange = e=>{
  attach(kind,e.target.files);
  e.target.value = "";
};
document.querySelectorAll("[data-file]").forEach(b=>b.onclick=()=>{
  $("attach").close();
  $(b.dataset.file).click();
});
document.querySelectorAll("#mobile button").forEach(b=>b.onclick=()=>view(b.dataset.view));
document.querySelectorAll("[data-prompt]").forEach(b=>b.onclick=()=>promptText(b.dataset.prompt));
$("newProject").querySelector("[data-close]").onclick = ()=>$("newProject").close();
$("addProject").onclick = ()=>$("newProject").showModal();
$("newProject").querySelector("form").onsubmit = e=>{
  e.preventDefault();
  const title = $("title").value.trim();
  if (!title) return;
  $("newProject").close();
  run(async()=>{
    const next = await create(title);
    remember();
    show(next);
    $("title").value = "";
  });
};
$("activity").onclick = ()=>{
  view("preview");
  document.querySelector(".sheet").scrollTop = 0;
};
$("resume").onclick = ()=>run(async()=>{
  const job = selected || project.job;
  const data = new FormData();
  data.set("action","resume");
  await request("/api/recovery/"+job.id,data);
  if (selected) selected = {...await request("/api/job/"+job.id),id:job.id};
  else project = await request(api+"/"+project.id);
  inspect();
});
$("editScript").onclick = ()=>promptText("Kịch bản: "+$("scriptText").textContent);
$("another").onclick = ()=>promptText("Tạo phiên bản mới");
$("composer").ondragover = e=>{e.preventDefault();$("composer").classList.add("drag")};
$("composer").ondragleave = ()=>$("composer").classList.remove("drag");
$("composer").ondrop = e=>{
  e.preventDefault();
  $("composer").classList.remove("drag");
  attach("images",e.dataTransfer.files);
};
run(async()=>{
  projects = (await request(api)).projects;
  const recent = projects.find(row=>row.id===location.hash.slice(1));
  show(recent ? await request(api+"/"+recent.id) : blank());
});