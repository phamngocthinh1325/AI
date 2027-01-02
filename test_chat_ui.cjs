// Run against Linh Studio using the local Edge installation. All projects, jobs,
// uploaded data and requests to resume are intercepted by the test.
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const path = require("node:path");

(async()=>{
  const base = "http://127.0.0.1:"+Number(process.argv[2]||7860);
  const id = "c".repeat(32), jobId = "b".repeat(32), another = "a".repeat(32);
  const initial = {id,title:"Áo",messages:[],versions:[],quality:"standard",provider:"Cục bộ"};
  let current = initial, token, posts = 0, resumed = false, reads = 0;
  const errors = [];
  const brief = {character_id:"linh",product_name:"Áo thun",script:"Mẫu áo này có cổ tròn.",
    scenes:[{scene_id:1,start_time:0,end_time:3.5,dialogue:"Mẫu áo này có cổ tròn.",camera_angle:"Trung",hand_actions:["Chạm cổ áo"]}]};
  const browser = await chromium.launch({channel:"msedge",headless:true,args:["--mute-audio"]});
  try {
    const p = await browser.newPage();
    p.setDefaultTimeout(7000);
    p.on("pageerror",err=>errors.push(err.message));
    await p.route(base+"/api/**",async route=>{
      const req = route.request(), url = new URL(req.url()).pathname;
      const ok = json=>route.fulfill({status:200,json});
      const fail = message=>{
        errors.push(message);
        return route.fulfill({status:400,json:{error:message}});
      };
      if (req.method()==="POST" && req.headers()["x-linh-studio"]!=="1") return fail("Missing studio header");
      if (url==="/api/chat/projects") {
        if (req.method()==="POST") return ok(current);
        return ok({projects:posts?[current]:[]});
      }
      if (url==="/api/chat/projects/"+id+"/messages") {
        const body = await new Response(req.postDataBuffer(),{headers:{"content-type":req.headers()["content-type"]}}).formData();
        const key = req.headers()["idempotency-key"];
        if (!key || body.getAll("images").length!==2 || body.get("quality")!=="draft" || body.get("message")!=="Tạo video")
          return fail("Incorrect request");
        if (++posts===1) {
          token = key;
          return route.fulfill({status:503,json:{error:"Máy chủ bận"}});
        }
        if (key!==token) return fail("Retry sent a new key");
        current = {...initial,quality:"draft",brief,
          messages:[{role:"user",text:"Tạo video"},{role:"assistant",text:"<img onerror=alert(1)>"}],
          versions:[another,jobId],job:{id:jobId,state:"working",progress:4,message:"Đang đọc"}};
        return ok(current);
      }
      if (url==="/api/chat/projects/"+id) {
        reads++;
        if (!resumed) current.job = {id:jobId,state:"paused",recoverable:true,message:"Tạm dừng"};
        else current.job = {id:jobId,state:"done",brief,duration:3.5,checks:{warnings:["Kiểm tra cổ áo."]}};
        return ok(current);
      }
      if (url==="/api/recovery/"+jobId) {
        if (req.method()!=="POST") return fail("Incorrect resume");
        resumed = true;
        return ok({id:jobId});
      }
      if (url==="/api/job/"+another) return ok({id:another,state:"done",brief:{...brief,character_id:"minh"}});
      return fail("Unexpected API "+url);
    });
    await p.route(base+"/media/*",route=>route.fulfill({path:path.join("static","linh-demo"+path.extname(route.request().url()))}));
    await p.goto(base+"/chat");
    await p.waitForSelector("#projects p");
    for (const width of [1280,1050,840,510,375,320]) {
      await p.setViewportSize({width,height:770});
      assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"No overflow "+width);
      assert.equal(await p.isVisible("#mobile"),width<=1050);
      await p.click('[data-prompt^="Tạo video cho Linh mặc"]');
      assert.match(await p.inputValue("#message"),/mặc áo/);
      await p.fill("#message","");
    }
    await p.setViewportSize({width:1280,height:800});
    await p.selectOption("#quality","draft");
    await p.setInputFiles("#images",[path.resolve("assets/mint.png"),path.resolve("static/headphones.png")]);
    await p.fill("#message","Tạo video");
    await p.press("#message","Enter");
    await p.waitForSelector("#retry");
    assert.equal(await p.inputValue("#message"),"Tạo video");
    assert.equal(await p.locator("#files button").count(),2);
    await p.click("#retry");
    await p.waitForSelector("#job");
    assert.equal(await p.locator("#messages img").count(),0);
    assert.equal(await p.locator("#messages .assistant p").innerText(),"<img onerror=alert(1)>");
    assert.equal(await p.locator("#files button").count(),0);
    await p.waitForSelector("#resume");
    await p.click("#resume");
    await p.waitForSelector("#downloads");
    assert.ok(resumed && reads>=2);
    assert.equal(await p.getAttribute("#mp4","href"),"/media/"+jobId+".mp4");
    assert.ok((await p.getAttribute("#meta","href")).startsWith("blob:"));
    await p.click("#scenes button");
    assert.match(await p.inputValue("#message"),/^Sửa cảnh 1: Mẫu áo/);
    await p.click("#versions button:last-child");
    await p.waitForFunction(()=>document.getElementById("portrait").alt==="Minh");
    assert.equal(await p.isVisible("#editScript"),false);
    await p.reload();
    await p.waitForSelector("#downloads");
    assert.equal(await p.textContent("#projectTitle"),"Áo");
    assert.equal(posts,2);
    assert.deepEqual(errors,[]);
    console.log("Chat UI OK. Edge 320–1280px, multipart retry, safe text, poll, resume, versions, scene edits, reload (mock API).");
  } finally {await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});