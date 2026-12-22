"""Run separately with Python, Edge and playwright-core. Only uses disposable jobs."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import threading
from uuid import uuid4


PROBE = """
const {chromium}=require('playwright-core');
const assert=require('node:assert/strict');
(async()=>{
  const [url,first,second]=process.argv.slice(1);
  const browser=await chromium.launch({channel:'msedge',headless:true,args:['--mute-audio']});
  try {
    const page=await browser.newPage();
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(url);
    await page.waitForSelector('#boot',{state:'hidden'});
    assert.equal(await page.locator('.resumable').count(),2);
    page.once('dialog',d=>d.accept());
    await page.click('[data-cancel="'+first+'"]');
    await page.waitForSelector('[data-resume="'+first+'"]',{state:'detached'});
    assert.equal(await page.locator('.resumable').count(),1);
    await page.click('[data-resume="'+second+'"]');
    await page.waitForURL(url+'#job='+second);
    await page.waitForSelector('#result',{timeout:120000});
    await page.waitForFunction(()=>document.querySelector('#player').readyState>=2);
    assert.equal(await page.getAttribute('#download','href'),'/media/'+second+'.mp4');
    assert.equal(await page.textContent('#error'),'');
    assert.deepEqual(errors,[]);
    await page.reload();
    assert.equal(await page.locator('.resumable').count(),0);
    console.log('Recovery buttons and playback OK',second);
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
"""


def run():
    import ai
    from checkpoints import Journal

    with TemporaryDirectory() as temp:
        ai.OUTPUT=Path(temp)
        ids=[uuid4().hex,uuid4().hex]
        for key in ids:
            with (ai.ROOT/"assets"/"mint.png").open("rb") as stream:
                photos=ai.load_photos([stream])
            settings=ai.options(dict(name="Điện thoại Mint",group="tech",quality="draft",
                                     presentation="demo",script="Đây là mẫu điện thoại Mint. Bạn thích màu này không?"))
            Journal(ai.OUTPUT,key).begin(photos,settings)
        ai.restore_queue()
        server=ai.make_server("127.0.0.1",0,ai.app,threaded=True)
        worker=threading.Thread(target=server.serve_forever,daemon=True)
        worker.start()
        try:
            url=f"http://127.0.0.1:{server.server_port}/"
            subprocess.run(["node","-e",PROBE,url,*ids],timeout=170,check=True)
            assert [p.stem for p in ai.OUTPUT.glob("*.mp4")]==ids[1:]
            assert not list((ai.OUTPUT/".resume").glob("*"))
        finally:
            server.shutdown()
            worker.join()
            server.server_close()
            ai.pool.shutdown()


if __name__=="__main__":
    run()
