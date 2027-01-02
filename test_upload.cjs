// Run the form logic with Node's File and FormData and an isolated DOM stub.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const { setImmediate: tick } = require("node:timers/promises");

function studio(search = "", simulate) {
  const nodes = {};
  class Control {
    value = "";
    checked = false;
    paused = true;
    hidden = false;
    style = {};
    classList = { add() {}, remove() {}, toggle() {} };
    querySelector() { return this; }
    setAttribute() {}
    replaceChildren() { this.children = []; }
    append(...children) { this.children = [...(this.children || []),...children]; }
    addEventListener() {}
    load() {}
    pause() { this.paused = true; }
    async play() { this.paused = false; }
  }
  const html = fs.readFileSync("templates/index.html", "utf8");
  for (const [,id] of html.matchAll(/ id="([\w-]+)"/g)) nodes[id] = new Control();
  nodes.auto.checked = nodes.music.checked = nodes.captions.checked = true;
  nodes.tryOn.checked = /id="tryOn" checked/.test(html);
  nodes.delivery.value = "natural";
  nodes.tone.value = "friendly";
  nodes.group.value = "auto";
  nodes.presentation.value = "auto";
  nodes.motionQuality.value = "standard";
  nodes.reviewStyle.value = nodes.movementIntensity.value = "natural";
  nodes.productInteraction.value = "auto";
  const document = {
    body: { dataset: { ready: "0" } },
    getElementById: id => nodes[id],
    querySelectorAll: () => [],
    createElement: () => new Control()
  };
  const window = { history: { replaceState() {} }, addEventListener() {} };
  const posts = [];
  const id = "a".repeat(32);
  const fetch = async (path, opts) => {
    if (path === "/api/create") {
      posts.push(opts);
      if (simulate) return simulate(path,opts,posts.length,id);
      return Response.json({id}, {status:202});
    }
    assert.equal(path, "/api/job/" + id);
    if (simulate) return simulate(path,opts,posts.length,id);
    return Response.json({state:"done", title:"Áo", script:"Linh thử áo.", id});
  };
  vm.runInNewContext(fs.readFileSync("static/app.js", "utf8"), {
    document, window, location: { pathname:"/", hash:"", search }, innerWidth:1280,
    Audio:Control, Image:Control, FormData, URL, fetch, setTimeout, clearTimeout, AbortController, crypto:require("node:crypto")
  });
  return {nodes,posts,id};
}

for (const mode of ["select","drop"]) {
  test(mode + " photo, render and play", async () => {
    const {nodes,posts,id} = studio();
    const file = new File([fs.readFileSync("static/cardigan.png")], "sản phẩm.png", {type:"image/png"});
    if (mode === "select") {
      nodes.files.files = [file];
      nodes.files.onchange({target:nodes.files});
    } else {
      nodes.drop.ondrop({preventDefault(){}, dataTransfer:{files:[file]}});
    }
    await tick();
    assert.equal(posts.length, 1);
    assert.equal(posts[0].headers["X-Linh-Studio"], "1");
    assert.equal(posts[0].body.get("images").size, file.size);
    assert.equal(posts[0].body.get("sample"), null);
    assert.equal(posts[0].body.get("presentation"), "auto");
    assert.equal(posts[0].body.get("try_on"), "1");
    assert.equal(nodes.error.textContent, "");
    assert.equal(nodes.player.src, "/media/" + id + ".mp4");
    assert.equal(nodes.player.paused, false);
    assert.equal(nodes.controls.disabled, false);
  });
}

test("manual presentation reaches the server and clears for the next product", async () => {
  const {nodes, posts} = studio();
  nodes.presentation.value = "floor";
  nodes.group.value = "furniture";
  nodes.files.onchange({target:{files:[new File(["image"], "chair.jpg")]}});
  await tick();
  assert.equal(posts[0].body.get("presentation"), "floor");
  assert.equal(posts[0].body.get("try_on"), "0");
  assert.equal(posts[0].body.get("group"), "furniture");
  nodes.reset.onclick();
  assert.equal(nodes.presentation.value, "auto");
  assert.equal(nodes.group.value, "auto");
});

test("speech style is local and there is no cloud submission option", async () => {
  const {nodes,posts} = studio();
  assert.equal(nodes.engine, undefined);
  nodes.delivery.value = "soft";
  nodes.files.onchange({target:{files:[new File(["a"], "item.jpg")]}});
  await tick();
  assert.equal(posts[0].body.get("delivery"), "soft");
  assert.equal(posts[0].body.has("confirm"), false);
  assert.equal(posts[0].body.has("engine"), false);
});
test("quality, product fidelity and highlighting reach the renderer",async ()=>{
  const {nodes,posts}=studio();
  nodes.quality.value="high";
  nodes.faithful.checked=true;
  nodes.highlight.checked=true;
  nodes.files.onchange({target:{files:[new File(["test"],"item.jpg")]}});
  await tick();
  assert.equal(posts[0].body.get("quality"),"high");
  assert.equal(posts[0].body.get("highlight"),"1");
  assert.equal(posts[0].body.get("faithful"),"1");
  assert.equal(nodes.checks.hidden,true);
});

test("Minh previews three scenes, submits a text-free review and restores Linh's settings",async ()=>{
  const {nodes,posts}=studio();
  nodes.actor.value="minh";
  nodes.actor.onchange();
  assert.match(nodes.player.src,/^\/static\/minh\.mp4/);
  assert.equal(nodes.captionsRow.hidden,true);
  assert.equal(nodes.minhInfo.hidden,false);
  nodes.files.onchange({target:{files:[new File(["sample"],"object.jpg")]}});
  await tick();
  assert.equal(posts[0].body.get("presentation"),"minh");
  assert.equal(posts[0].body.get("captions"),"0");
  nodes.actor.value="linh";
  nodes.actor.onchange();
  assert.equal(nodes.captions.checked,true);
  assert.equal(nodes.captionsRow.hidden,false);
  assert.equal(nodes.localMode.hidden,false);
});

test("a link to Minh selects the text-free sample on first load",async ()=>{
  const {nodes,posts} = studio("?actor=minh");
  await tick();
  assert.equal(nodes.actor.value,"minh");
  assert.match(nodes.player.src,/^\/static\/minh\.mp4/);
  assert.equal(nodes.minhInfo.hidden,false);
  assert.equal(nodes.player.muted,true);
  assert.equal(posts.length,0);
});
test("SRT and optional audio are sent together after manual submit",async()=>{
  const {nodes,posts}=studio("?mode=flow");
  assert.equal(nodes.flow.checked,true);
  assert.equal(nodes.soundInputs.hidden,false);
  nodes.files.onchange({target:{files:[new File(["photo"],"item.jpg")]}});
  await tick();
  assert.equal(posts.length,0);
  nodes.voice.files=[new File(["data"],"voice.m4a")];
  nodes.voice.onchange();
  assert.equal(nodes.music.checked,false);
  nodes.form.onsubmit({preventDefault(){}});
  await tick();
  assert.equal(posts.length,0);
  assert.match(nodes.error.textContent,/SRT/);
  nodes.srt.files=[new File(["caption"],"text.srt")];
  nodes.srt.onchange();
  nodes.form.onsubmit({preventDefault(){}});
  await tick();
  assert.equal(posts.length,1);
  const form=posts[0].body;
  assert.equal(form.get("voice").name,"voice.m4a");
  assert.equal(form.get("srt").name,"text.srt");
  assert.equal(form.get("images").name,"item.jpg");
  assert.equal(form.get("music"),"0");
  assert.equal(form.get("presentation"),"flow");
});
test("SRT alone uses local speech and does not send stale custom text",async()=>{
  const {nodes,posts}=studio("?mode=flow");
  nodes.script.value="Đoạn cũ";
  nodes.srt.files=[new File(["srt"],"test.srt")];
  nodes.srt.onchange();
  nodes.files.onchange({target:{files:[new File(["photo"],"test.jpg")]}});
  nodes.form.onsubmit({preventDefault(){}});
  await tick();
  assert.equal(posts[0].body.get("voice"),null);
  assert.equal(posts[0].body.get("script"),"");
  assert.equal(posts[0].body.get("music"),"1");
});
test("multiple real product angles, SRT and recording use the demo director",async()=>{
  const {nodes,posts}=studio("?mode=demo");
  assert.equal(nodes.direction.value,"demo");
  assert.equal(nodes.files.multiple,true);
  assert.match(nodes.player.src,/linh-demo\.mp4/);
  nodes.files.onchange({target:{files:[new File(["1"],"front.png"),new File(["2"],"back.png")]}});
  nodes.srt.files=[new File(["text"],"clip.srt")];
  nodes.voice.files=[new File(["audio"],"clip.mp4")];
  nodes.voice.onchange();
  await tick();
  assert.equal(posts.length,0);
  nodes.form.onsubmit({preventDefault(){}});
  await tick();
  const data=posts[0].body;
  assert.equal(data.getAll("images").length,2);
  assert.equal(data.get("presentation"),"demo");
  assert.equal(data.get("voice").name,"clip.mp4");
  assert.equal(data.get("srt").name,"clip.srt");
  assert.equal(data.get("music"),"0");
});

test("lost response retries the same upload and double submit does not duplicate", async ()=>{
  const {nodes,posts}=studio("",(path,opts,n,id)=>{
    if (path==="/api/create" && n===1) throw TypeError("Failed to fetch");
    return Response.json({id,state:"done",title:"Túi",script:"Xem túi nhé."});
  });
  nodes.name.value="Túi";
  nodes.files.onchange({target:{files:[new File(["a"],"a.png")]}});
  nodes.form.onsubmit({preventDefault(){}});
  assert.equal(posts.length,1);
  await new Promise(resolve=>setTimeout(resolve,750));
  assert.equal(posts.length,2);
  assert.ok(posts[0].headers["Idempotency-Key"]);
  assert.equal(posts[0].headers["Idempotency-Key"],posts[1].headers["Idempotency-Key"]);
  assert.match(nodes.uploadState.textContent,/Đã tạo/);
});
test("server error preserves fields for retry and an intentional rerender gets a fresh key",async()=>{
  const {nodes,posts}=studio("",(path,opts,n,id)=>n===1 ?
    new Response("Failed",{status:500}) : Response.json({state:"done",id,title:"Ví",script:"Đây là ví."}));
  nodes.name.value="Ví";
  nodes.notes.value="Hai ngăn";
  nodes.files.onchange({target:{files:[new File(["a"],"ví.png")]}});
  await tick();
  assert.match(nodes.error.textContent,/500/);
  assert.equal(posts.length,1);
  assert.equal(nodes.retry.hidden,false);
  await nodes.retry.onclick();
  assert.equal(posts[1].body.get("name"),"Ví");
  assert.equal(posts[1].body.get("notes"),"Hai ngăn");
  assert.equal(posts[1].body.get("images").name,"ví.png");
  assert.equal(nodes.retry.hidden,true);
  nodes.form.onsubmit({preventDefault(){}});
  await tick();
  assert.notEqual(posts[1].headers["Idempotency-Key"],posts[2].headers["Idempotency-Key"]);
});
test("failed poll resumes the same job without a second upload",async()=>{
  let polls=0;
  const {nodes,posts,id}=studio("",(path,opts,n,id)=>{
    if(path!=="/api/create" && polls++===0) return Response.json({error:"Máy bận"},{status:500});
    return Response.json({id,state:"done",title:"Túi",script:"Xem túi."});
  });
  nodes.files.onchange({target:{files:[new File(["a"],"a.jpg")]}});
  await tick();
  assert.equal(nodes.retry.textContent,"Xem tiếp tiến độ");
  await nodes.retry.onclick();
  assert.equal(posts.length,1);
  assert.equal(nodes.download.href,"/media/"+id+".mp4");
});
test("invalid inputs and removing a single view keep the description",async()=>{
  const {nodes,posts}=studio();
  nodes.auto.checked=false;
  nodes.notes.value="Hai ngăn";
  for(const file of [new File([],"a.jpg"),new File(["x"],"a.svg"),new File([new Uint8Array(10485761)],"a.png")]){
    nodes.files.onchange({target:{files:[file]}});
    assert.ok(nodes.error.textContent);
  }
  nodes.files.onchange({target:{files:[new File(["x"],"a.jpg"),new File(["b"],"b.png")]}});
  nodes.thumbs.children[0].children[1].onclick();
  nodes.form.onsubmit({preventDefault(){}});
  await tick();
  assert.equal(posts.length,1);
  assert.equal(posts[0].body.get("notes"),"Hai ngăn");
  assert.deepEqual(posts[0].body.getAll("images").map(f=>f.name),["b.png"]);
});

test("a 400 shows the server text and edited fields create a new submission", async()=>{
  const {nodes,posts}=studio("",(path,opts,n,id)=>n===1 ?
    Response.json({error:"Ảnh 1 không hợp lệ"},{status:400}) : Response.json({id,state:"done",title:"Ví",script:"Ví."}));
  nodes.files.onchange({target:{files:[new File(["x"],"test.jpg")]}});
  await tick();
  assert.match(nodes.error.textContent,/Ảnh 1/);
  nodes.notes.value="Nội dung mới";
  await nodes.retry.onclick();
  assert.notEqual(posts[0].headers["Idempotency-Key"],posts[1].headers["Idempotency-Key"]);
  assert.equal(posts[1].body.get("notes"),nodes.notes.value);
});

test("price and duration apply only to generated copy",async()=>{
  const {nodes,posts}=studio();
  nodes.price.value="1290000";
  nodes.targetSeconds.value="15";
  nodes.files.onchange({target:{files:[new File(["a"],"item.png")]}});
  await tick();
  assert.equal(posts[0].body.get("price"),"1290000");
  assert.equal(posts[0].body.get("target_seconds"),"15");
  nodes.script.value="Lời riêng.";
  nodes.script.oninput();
  assert.equal(nodes.price.disabled,true);
  nodes.form.onsubmit({preventDefault(){}});
  await tick();
  assert.equal(posts[1].body.get("price"),null);
  assert.equal(posts[1].body.get("target_seconds"),null);
});

const motionKeys=["motion_quality","review_style","movement_intensity","product_interaction"];
function motionValues(form) {
  return motionKeys.map(k=>form.get(k));
}
function submitDemo(nodes) {
  nodes.form.onsubmit({preventDefault(){}});
  return tick();
}
test("demo defaults to the original upload, cinematic cannot silently fall back", async()=>{
  const {nodes,posts}=studio("?mode=demo");
  assert.equal(nodes.motionPanel.hidden,false);
  assert.equal(nodes.motionSettings.hidden,true);
  assert.equal(nodes.motionSettings.disabled,true);
  nodes.files.onchange({target:{files:[new File(["1"],"front.png")]}});
  nodes.motionQuality.value="cinematic";
  nodes.motionQuality.onchange();
  await submitDemo(nodes);
  assert.equal(posts.length,0);
  assert.match(nodes.error.textContent,/Cinematic AI/);
  nodes.motionQuality.value="standard";
  nodes.motionQuality.onchange();
  await submitDemo(nodes);
  assert.deepEqual(motionValues(posts[0].body),[null,null,null,null]);
});

test("enhanced demo sends all choices with SRT, recording and real image angles", async()=>{
  const {nodes,posts}=studio("?mode=demo",(path,opts,n,id)=>Response.json({
    id,state:"done",presentation:"demo",checks:{motion_v3:{decision:"Giới thiệu trên bàn."},
      warnings:["Không xác định được điểm cầm."]}
  }));
  nodes.motionQuality.value="enhanced";
  nodes.motionQuality.onchange();
  assert.equal(nodes.motionSettings.hidden,false);
  assert.equal(nodes.motionSettings.disabled,false);
  nodes.reviewStyle.value="demonstration";
  nodes.movementIntensity.value="expressive";
  nodes.productInteraction.value="hold";
  nodes.productInteraction.onchange();
  assert.match(nodes.motionHint.textContent,/điểm cầm/);
  nodes.files.onchange({target:{files:[new File(["1"],"front.png"),new File(["2"],"back.png")]}});
  nodes.srt.files=[new File(["text"],"text.srt")];
  nodes.voice.files=[new File(["voice"],"voice.wav")];
  nodes.voice.onchange();
  await submitDemo(nodes);
  assert.equal(nodes.error.textContent,"");
  assert.equal(posts.length,1);
  const form=posts[0].body;
  assert.deepEqual(motionValues(form),["enhanced","demonstration","expressive","hold"]);
  assert.equal(form.get("presentation"),"demo");
  assert.equal(form.get("srt").name,"text.srt");
  assert.equal(form.get("voice").name,"voice.wav");
  assert.equal(form.get("try_on"),"0");
  assert.equal(nodes.tryOnPanel.hidden,true);
  assert.equal(form.getAll("images").length,2);
  assert.match(nodes.checks.textContent,/Giới thiệu trên bàn\./);
  assert.match(nodes.checks.textContent,/Không xác định được điểm cầm\./);
  assert.equal(nodes.productInteraction.value,"hold");
});

test("wear mode leaves SRT controls open and reports the fitted image",async()=>{
  const {nodes,posts}=studio("?mode=demo", (path,opts,n,id)=>Response.json({
    id,state:"done",presentation:"wear",checks:{try_on:{source:2,shots:4,presentation:"demo"},
      angles:["listen","adjust","worn_detail","portrait"],warnings:[]}
  }));
  nodes.files.onchange({target:{files:[new File(["a"],"side.png"),new File(["b"],"front.png")]}});
  await submitDemo(nodes);
  assert.equal(posts[0].body.get("try_on"),"1");
  assert.match(nodes.checks.textContent,/Ảnh 2 dùng xuyên suốt 4 cảnh/);
  assert.match(nodes.checks.textContent,/Cận cảnh trên người/);
  assert.equal(nodes.flow.checked,true);
  assert.equal(nodes.direction.value,"demo");
});

test("disabling fitting restores original composition and sends opt-out",async()=>{
  const {nodes,posts}=studio();
  nodes.tryOn.checked=false;
  nodes.tryOn.onchange();
  assert.equal(nodes.faithfulRow.hidden,false);
  nodes.files.onchange({target:{files:[new File(["a"],"shirt.png")]}});
  await tick();
  assert.equal(posts[0].body.get("try_on"),"0");
});

test("switching away from multi-angle hides controls and omits enhanced fields",async()=>{
  const {nodes,posts}=studio("?mode=demo");
  nodes.motionQuality.value="enhanced";
  nodes.motionQuality.onchange();
  nodes.files.onchange({target:{files:[new File(["1"],"front.png")]}});
  nodes.direction.value="flow";
  nodes.direction.onchange();
  assert.equal(nodes.motionPanel.hidden,true);
  assert.equal(nodes.motionQuality.disabled,true);
  assert.equal(nodes.motionSettings.disabled,true);
  await submitDemo(nodes);
  nodes.direction.value="demo";
  nodes.direction.onchange();
  assert.equal(nodes.motionSettings.hidden,false);
  nodes.actor.value="minh";
  nodes.actor.onchange();
  assert.equal(nodes.motionPanel.hidden,true);
  await submitDemo(nodes);
  for(const post of posts) assert.deepEqual(motionValues(post.body),[null,null,null,null]);
  assert.deepEqual(posts.map(p=>p.body.get("presentation")),["flow","minh"]);
});

test("changing the selected interaction after an error allocates a new submission key",async()=>{
  const {nodes,posts}=studio("?mode=demo",(path,opts,n,id)=>n===1 ?
    Response.json({error:"Ảnh không hợp lệ"},{status:400}) : Response.json({state:"done",id}));
  nodes.motionQuality.value="enhanced";
  nodes.motionQuality.onchange();
  nodes.files.onchange({target:{files:[new File(["1"],"front.png")]}});
  await submitDemo(nodes);
  assert.deepEqual(motionValues(posts[0].body),["enhanced","natural","natural","auto"]);
  nodes.productInteraction.value="table";
  nodes.productInteraction.onchange();
  await nodes.retry.onclick();
  assert.equal(posts[1].body.get("product_interaction"),"table");
  assert.notEqual(posts[0].headers["Idempotency-Key"],posts[1].headers["Idempotency-Key"]);
});
