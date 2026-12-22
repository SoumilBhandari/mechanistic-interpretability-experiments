import os
os.environ['HF_HUB_OFFLINE']='1'
from transformers import AutoTokenizer
for m,r in (("Qwen/Qwen3-8B","b968826d"),("meta-llama/Llama-3.1-8B-Instruct","0e9e39f2")):
    import glob
    p=[x for x in glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{m.replace('/','--')}/snapshots/{r}*"))][0]
    t=AutoTokenizer.from_pretrained(p,local_files_only=True)
    kw=dict(add_generation_prompt=True,tokenize=False,enable_thinking=False,date_string="26 Jul 2024")
    M="Ledger page one lists three entries."
    for lay in ("L1","L2","L2_noS"):
        ids={}
        for role in ("assistant","user","system"):
            msg={"L1":[dict(role=role,content=M),dict(role="user",content="Q")],
                 "L2":[dict(role="system",content="S"),dict(role="user",content="T"),dict(role=role,content=M),dict(role="user",content="Q")],
                 "L2_noS":[dict(role="user",content="T"),dict(role=role,content=M),dict(role="user",content="Q")]}[lay]
            s=t.apply_chat_template(msg,**kw); ids[role]=t(s,add_special_tokens=False).input_ids
            if role in("assistant","system") and lay!="L2": print(m,lay,role,repr(s))
        a=ids["assistant"]
        for o in("user","system"):
            b=ids[o]; print(m,lay,"assistant vs",o,"len",len(a),len(b),"ndiff",sum(x!=y for x,y in zip(a,b)) if len(a)==len(b) else "NA")
    print({w:t(w,add_special_tokens=False).input_ids for w in("assistant","user","system")})
