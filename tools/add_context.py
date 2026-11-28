"""Add old/new context windows to an existing dataset (no re-download of diffs)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from vandalbot.config import load_config
from vandalbot.features import context_window
from vandalbot.wiki import MediaWikiClient

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/dataset.jsonl")
    ap.add_argument("--out",default="data/dataset_context.jsonl"); ap.add_argument("--window",type=int,default=500)
    args=ap.parse_args()
    rows=[json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").split("\n") if l.strip()]
    cfg=load_config("config/config.toml"); cl=MediaWikiClient(cfg.wiki,cfg.auth,allow_writes=False)
    revs=cl.get_revisions([int(r["revid"]) for r in rows]+[int(r["parentid"]) for r in rows if r.get("parentid")],content=True)
    out=[]
    for i, r in enumerate(rows):
        if i % 500 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
        cur=revs.get(int(r["revid"])); par=revs.get(int(r["parentid"])) if r.get("parentid") else None
        if cur and cur.get("content") is not None and (not r.get("parentid") or (par and par.get("content") is not None)):
            old=str(par["content"]) if par else ""; new=str(cur["content"])
            co,cn=context_window(old,new,args.window)
            r=dict(r); r["context_old"]=co; r["context_new"]=cn
        out.append(r)
    Path(args.out).write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in out)+"\n",encoding="utf-8")
    print("rows",len(out),"with_context",sum(1 for r in out if r.get("context_new")))
if __name__=="__main__": main()
