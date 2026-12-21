// Run the form logic with Node's File and FormData and an isolated DOM stub.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const { setImmediate: tick } = require("node:timers/promises");

function studio(search = "") {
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
    replaceChildren() {}
    append() {}
    addEventListener() {}
    load() {}
    pause() { this.paused = true; }
    async play() { this.paused = false; }
  }
  const html = fs.readFileSync("templates/index.html", "utf8");
  for (const [,id] of html.matchAll(/ id="([\w-]+)"/g)) nodes[id] = new Control();
  nodes.auto.checked = nodes.music.checked = nodes.captions.checked = true;
  nodes.delivery.value = "natural";
  nodes.tone.value = "friendly";
  nodes.group.value = "auto";
  nodes.presentation.value = "auto";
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
      return Response.json({id}, {status:202});
    }
    assert.equal(path, "/api/job/" + id);
    return Response.json({state:"done", title:"Áo", script:"Linh thử áo.", id});
  };
  vm.runInNewContext(fs.readFileSync("static/app.js", "utf8"), {
    document, window, location: { pathname:"/", hash:"", search }, innerWidth:1280,
    Audio:Control, Image:Control, FormData, URL, fetch, setTimeout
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
