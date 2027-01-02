"""Explicit local providers. No image, recording, project memory or paths sent."""
import os
import json
from urllib.parse import urlsplit

import requests


def load_config(path):
    # Only fill declared settings. Do not overwrite process settings or load code.
    if path.is_file():
        for row in path.read_text(encoding="utf-8-sig").splitlines():
            name,sep,value=row.strip().partition("=")
            if sep and name in ("LINH_LLM_PROVIDER","LINH_LLM_MODEL","LINH_LLM_BASE_URL","LINH_LLM_API_KEY"):
                os.environ.setdefault(name,value.strip().strip("\"'"))


def provider():
    return os.getenv("LINH_LLM_PROVIDER","offline") or "offline"


def complete(prompt, message):
    base=os.environ.get("LINH_LLM_BASE_URL","").rstrip("/")
    config=urlsplit(base)
    model=os.environ.get("LINH_LLM_MODEL","")
    if (provider()!="openai-compatible" or config.scheme not in ("http","https")
            or config.hostname not in ("127.0.0.1","::1") or config.username is not None
            or config.query or config.fragment or not model):
        raise ValueError("Cần máy chủ hội thoại cục bộ.")
    headers={}
    token=os.environ.get("LINH_LLM_API_KEY")
    if token:
        headers["Authorization"]="Bearer "+token
    with requests.Session() as client:
        client.trust_env=False
        with client.post(base+"/chat/completions",headers=headers,timeout=(2,12),
                         allow_redirects=False,stream=True,
                         json=dict(model=model,messages=[dict(role="system",content=prompt),
                                                        dict(role="user",content=message)])) as response:
            if response.status_code!=200:
                raise ValueError("LLM unavailable")
            buf=bytearray()
            for part in response.iter_content(4096):
                buf.extend(part)
                if len(buf)>65536:
                    raise ValueError("LLM response too large")
            result=json.loads(buf)["choices"][0]["message"]["content"]
            if not isinstance(result,str) or not result.strip() or len(result)>2400:
                raise ValueError("LLM returned invalid text")
            return result.strip()


def assist(d,message):
    """A model can answer questions or suggest shot vocabulary. Never start jobs,
    clear constraints, supply commands or rewrite a user's script."""
    if provider()=="offline" or not message or d["blocked"] or d["intent"] in ("STATUS","HISTORY"):
        return
    try:
        if d["intent"]=="QUESTION":
            d["reply"]=complete("Answer briefly in the user's language. Linh Studio is a local "
                "Vietnamese 2.5D product presenter, 1-5 product images, 9:16, basic clothing "
                "and phone gestures, Piper or timed SRT, no generative video. You cannot "
                "perform actions, access files or see jobs. Never claim you did.",message)
        else:
            # Only non-contact suggestions may be added by the model.
            raw=complete('Return only a JSON array of explicitly requested non-contact shots '
                         'from ["closeup","observe","look_camera"]. No negated shots.',message)
            ops=json.loads(raw)
            if not isinstance(ops,list) or not all(k in ("closeup","observe","look_camera") for k in ops):
                raise ValueError("Invalid shot response")
            for k in ops:
                if k not in d["actions"]+d["negative_constraints"] and "none" not in d["actions"]:
                    d["actions"].append(k)
    except (requests.RequestException,ValueError,KeyError,IndexError,TypeError):
        d["reply"]+=" Máy chủ ngôn ngữ chưa phản hồi hợp lệ. Đang dùng bộ hiểu lệnh ngoại tuyến."


class LocalVideo:
    """Provider boundary shared with the queue. Render and QC are inseparable."""
    def __init__(self, render):
        self.render=render

    def generate(self,*args,**kwargs):
        return self.render(*args,**kwargs)


def select_video(local_render, provider=None):
    if provider is not None and provider.available():
        return provider
    return LocalVideo(local_render)
