// Run with a local Studio instance and playwright-core. Only mock API response
// fixtures, never submit a render or mutate the user's library.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright-core");

(async()=>{
  const port=Number(process.argv[2] || 7860);
  assert.ok(Number.isInteger(port) && port>0 && port<=65535);
  const base="http://127.0.0.1:"+port;
  const id="c".repeat(32);
  const decision="Ảnh chưa đủ rõ để cầm. Linh đặt sản phẩm trên bàn.";
  const demo={id,state:"done",presentation:"demo",title:"Mint",duration:12,script:"Xem Mint nhé.",
    checks:{width:1080,height:1920,fps:30,mbps:10,warnings:["Xem lại logo."],
      motion_v3:{mode:"enhanced",style:"studio",intensity:"low",interaction:"hold",decision}}};
  const browser=await chromium.launch({channel:"msedge",headless:true,args:["--mute-audio"]});
  try {
    const page=await browser.newPage();
    page.setDefaultTimeout(9000);
    const errors=[];
    page.on("pageerror",err=>errors.push(err.message));
    let request;
    await page.route(base+"/api/create",async route=>{
      const req=route.request();
      request=await new Response(req.postDataBuffer(),{headers:{"content-type":req.headers()["content-type"]}}).formData();
      await route.fulfill({status:202,json:{id}});
    });
    await page.route(base+"/api/job/"+id,route=>route.fulfill({json:demo}));
    await page.route(base+"/api/history",route=>route.fulfill({json:[demo,{...demo,id:"d".repeat(32),checks:{}}]}));
    await page.route(base+"/media/*",route=>route.fulfill({path:path.join("static","linh-demo"+path.extname(route.request().url()))}));
    await page.goto(base+"/?mode=demo",{waitUntil:"domcontentloaded"});
    await page.waitForSelector("#motionQuality");
    assert.equal(await page.inputValue("#motionQuality"),"standard");
    assert.equal(await page.isVisible("#motionSettings"),false);
    assert.equal(await page.isDisabled('#motionQuality option[value="cinematic"]'),true);
    await page.selectOption("#motionQuality","enhanced");
    await page.selectOption("#reviewStyle","studio");
    await page.selectOption("#movementIntensity","low");
    await page.selectOption("#productInteraction","hold");
    for(const width of [1280,840,500,375]) {
      await page.setViewportSize({width,height:810});
      const info=await page.evaluate(()=>{
        const panel=document.getElementById("motionPanel");
        const area=panel.getBoundingClientRect();
        const selects=Array.from(panel.querySelectorAll("select")).map(el=>el.getBoundingClientRect());
        return {overflow:document.documentElement.scrollWidth>window.innerWidth,
          fits:selects.every(el=>el.width>135 && el.left>=area.left-1 && el.right<=area.right+1 && el.height>=32),
          stacked:selects[1].bottom<=selects[2].top};
      });
      assert.equal(info.fits,true,"Motion selects fit at "+width+"px");
      assert.equal(info.overflow,false,"No horizontal scrolling at "+width+"px");
      if(width===375) assert.equal(info.stacked,true);
      if(width===1280) assert.equal(info.stacked,false);
    }
    await page.selectOption("#direction","flow");
    assert.equal(await page.isVisible("#motionPanel"),false);
    await page.selectOption("#direction","demo");
    assert.equal(await page.inputValue("#movementIntensity"),"low");
    await page.setInputFiles("#files",path.resolve("assets/mint.png"));
    await page.click("#create");
    await page.waitForSelector("#result");
    for(const [key,value] of Object.entries({presentation:"demo",motion_quality:"enhanced",review_style:"studio",movement_intensity:"low",product_interaction:"hold"}))
      assert.equal(request.get(key),value);
    assert.ok((await page.innerText("#checks")).includes(decision));
    assert.equal(await page.inputValue("#productInteraction"),"hold");
    await page.reload({waitUntil:"domcontentloaded"});
    await page.waitForSelector("#result");
    assert.equal(await page.inputValue("#reviewStyle"),"studio");
    assert.equal(await page.inputValue("#movementIntensity"),"low");
    assert.equal(await page.inputValue("#productInteraction"),"hold");
    await page.click("#history");
    await page.click("#items button:nth-child(2)");
    assert.equal(await page.inputValue("#motionQuality"),"standard");
    assert.equal(await page.isVisible("#motionSettings"),false);
    await page.selectOption("#actor","minh");
    assert.equal(await page.isVisible("#motionPanel"),false);
    assert.deepEqual(errors,[]);
    console.log("Edge UI OK at 1280/840/500/375 px, multipart motion fields, decision, reload and legacy history (mock API).");
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
