"""Print the identity/groups/rights behind the configured OAuth token (no secrets)."""
from __future__ import annotations
import argparse
from vandalbot.config import load_config
from vandalbot.wiki import MediaWikiClient

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.toml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if cfg.auth.mode != "oauth2":
        print("auth.mode is not oauth2; set [auth] mode='oauth2' first")
        return 2
    cl = MediaWikiClient(cfg.wiki, cfg.auth, allow_writes=False)
    u = cl._request({"action": "query", "meta": "userinfo", "uiprop": "groups|rights"})["query"]["userinfo"]
    rights = set(u.get("rights", []))
    print("user:", u.get("name"))
    print("groups:", ", ".join(u.get("groups", [])))
    print("rollback right:", "rollback" in rights)
    print("edit right:", "edit" in rights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
