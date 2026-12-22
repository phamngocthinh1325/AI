"use strict";
const form = document.querySelector("form");
const videos = document.querySelectorAll("video");
const statusLine = document.querySelector("#status");
for (const video of videos) {
  video.addEventListener("play", () => {
    for (const other of videos) if (other !== video) other.pause();
  });
  video.addEventListener("error", () => {
    statusLine.textContent = "Không phát được video. Hãy tải lại trang và kiểm tra cả hai video.";
  });
}
form?.addEventListener("submit", async event => {
  event.preventDefault();
  const button = form.querySelector("button");
  if (button.disabled) return;
  button.disabled = true;
  statusLine.textContent = "Đang lưu phiếu…";
  try {
    const response = await fetch(form.action, {
      method:"POST", headers:{"X-Linh-Studio":"1"},
      body:new URLSearchParams(new FormData(form))
    });
    if (response.ok || response.status === 409) {
      for (const video of videos) video.pause();
      form.hidden = true;
      document.querySelector("section").hidden = true;
      statusLine.textContent = "Đã ghi nhận phiếu này. Cảm ơn bạn đã đánh giá.";
      return;
    }
    if (response.headers.get("content-type")?.includes("application/json")) {
      statusLine.textContent = (await response.json()).error;
      return;
    }
    statusLine.textContent = "Phiếu không còn khả dụng. Hãy kiểm tra liên kết.";
  } catch {
    statusLine.textContent = "Mất kết nối. Hãy thử gửi lại phiếu.";
  } finally {
    button.disabled = false;
  }
});
