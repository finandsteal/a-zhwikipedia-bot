"""Score one revision without writing anything (debug/audit helper)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from vandalbot.config import load_config
from vandalbot.diff import one_line, strip_wiki_markup
from vandalbot.pipeline import build_bundle, load_runtime, score_bundles
from vandalbot.safeguards import DecisionEngine
from vandalbot.types import Edit
from vandalbot.wiki import MediaWikiClient


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.toml")
    parser.add_argument("--revid", type=int, required=True)
    parser.add_argument("--parentid", type=int, default=0)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if config.model.kind == "transformer":
        from vandalbot.transformer import TransformerModel
        from vandalbot.lta import LtaMatcher
        transformer = TransformerModel.load(config.resolve(config.model.transformer_dir))
        thresholds = transformer.thresholds
        lta = LtaMatcher.from_path(
            config.resolve(config.lta.rules_path), enabled=config.lta.enabled
        )
        model = None
        gbdt = None
    elif config.model.kind == "gbdt":
        from vandalbot.gbdt import GBDTModel
        from vandalbot.lta import LtaMatcher
        gbdt = GBDTModel.load(config.resolve(config.model.gbdt_dir))
        thresholds = gbdt.thresholds
        lta = LtaMatcher.from_path(
            config.resolve(config.lta.rules_path), enabled=config.lta.enabled
        )
        model = None
    else:
        gbdt = None
        model, thresholds, lta = load_runtime(config)
    client = MediaWikiClient(config.wiki, config.auth, allow_writes=False)
    ids = [args.revid] + ([args.parentid] if args.parentid else [])
    revs = client.get_revisions(ids, content=True)
    current = revs.get(args.revid)
    if not current or current.get("content") is None:
        print("revision content unavailable")
        return 1
    parentid = args.parentid or int(current.get("parentid", 0) or 0)
    parent = revs.get(parentid) if parentid else None
    if parentid and (not parent or parent.get("content") is None):
        extra = client.get_revisions([parentid], content=True)
        parent = extra.get(parentid)
    old_text = str(parent["content"]) if parent and parent.get("content") is not None else ""

    edit = Edit(
        revid=args.revid,
        parentid=parentid,
        title=str(current.get("title", "")),
        user=str(current.get("user", "")),
        timestamp=str(current.get("timestamp", "")),
        comment=str(current.get("comment", "")),
        tags=tuple(current.get("tags", []) or ()),
        old_size=int(parent.get("size", 0) if parent else 0),
        new_size=int(current.get("size", 0)),
        ns=int(current.get("ns", 0) or 0),
        pageid=int(current.get("pageid", 0) or 0),
        is_new=parentid == 0,
        is_anon=bool(current.get("is_anon", False)),
    )
    info = client.get_user_info([edit.user]).get(edit.user, {})
    edit = replace(
        edit,
        groups=tuple(info.get("groups", []) or ()),
        groups_known=info is not None,
    )
    bundle, diff, match = build_bundle(edit, old_text, str(current["content"]), lta_matcher=lta)
    if config.model.kind == "transformer":
        logit, score = transformer.predict(edit, old_text, str(current["content"]))
        logits, scores = [logit], [score]
    elif gbdt is not None:
        logit, score = gbdt.predict(edit, old_text, str(current["content"]))
        logits, scores = [logit], [score]
    else:
        logits, scores = score_bundles(model, thresholds.calibration, [bundle])
    engine = DecisionEngine(config, thresholds, None, "ScoreDiff")
    decision = engine.decide(
        edit,
        diff,
        float(scores[0]),
        rule_flags=bundle.rule_flags,
        lta=match,
        page_content=str(current["content"]),
    )
    print(
        json.dumps(
            {
                "revid": edit.revid,
                "parentid": edit.parentid,
                "title": edit.title,
                "user": edit.user,
                "score": round(float(scores[0]), 6),
                "logit": round(float(logits[0]), 6),
                "decision": decision.action,
                "reasons": decision.reasons,
                "rule_flags": decision.rule_flags,
                "lta_rules": list(decision.lta_rules),
                "auto_threshold": round(decision.threshold, 6),
                "added": one_line(strip_wiki_markup(diff.added), 400),
                "removed": one_line(strip_wiki_markup(diff.removed), 400),
                "diff_url": (
                    f"https://zh.wikipedia.org/w/index.php?diff={edit.revid}"
                    f"&oldid={edit.parentid}"
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
