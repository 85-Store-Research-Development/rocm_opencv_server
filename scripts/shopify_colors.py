"""商品の写真から Clef で色と柄を見て、85store-cms の「カラー・柄」に入れる。

カラー・柄（shopify.color-pattern）は Shopify の絞り込みと Google のショッピングの色に使う。
空の商品を無くすためのもの。新しく撮った商品は、撮影のまとまり（scripts/cms_photo_batches.py）が
下書きを作るときに入れるので、ここは残りの商品用。

  uv run --env-file .env --group clip --group clef-local \\
      python -m scripts.shopify_colors [--limit 50] [--apply]
  # 当たり方を測る（色の入っている商品 N 点を判定して、入っている値と比べる。CMS には書かない）
  uv run ... python -m scripts.shopify_colors --check 30

- 対象は CMS の GET /api/products/colors/targets
  （カラー・柄が空で、アーカイブでなく、写真のある商品）
- 質問と線引きは app/colors.py。正面・全体の写真を 2 枚まで、まとめて聞く
- 既定は確認だけ（data/colors/results.json に保存）。
  --apply で CMS の POST /api/products/colors に送る。
  CMS は、もう色の入っている商品を書き換えない。売り場の商品は Shopify に送られる
"""

import argparse
import json
from pathlib import Path

import httpx2 as httpx

from app import clef, colors
from app.config import settings
from scripts.shopify_classify_photos import _for_clef

OUT = Path("data/colors/results.json")
CMS_URL = "https://cms.85-store.com"
WIDTH = 512


def image_url(url: str) -> str:
    """Shopify の画像は小さくして取る。CMS の画像（/api/… で始まる）は CMS の URL を付ける。"""
    if url.startswith("/"):
        return f"{CMS_URL}{url}"
    if "cdn.shopify.com" in url:
        return f"{url}{'&' if '?' in url else '?'}width={WIDTH}"
    return url


def download(http: httpx.Client, url: str) -> bytes:
    res = http.get(image_url(url))
    res.raise_for_status()
    return res.content


def judge(model, http: httpx.Client, product: dict) -> dict:
    images = colors.pick_images(product["images"])
    pics = [_for_clef(download(http, i["url"])) for i in images]
    return {
        "id": product["id"],
        "title": product["title"],
        "images": [i["url"] for i in images],
        **colors.judge(model, pics),
    }


def targets_from_cms(http: httpx.Client, limit: int) -> list[dict]:
    res = http.get(f"{CMS_URL}/api/products/colors/targets", params={"limit": limit})
    res.raise_for_status()
    return res.json()["docs"]


def colored_from_cms(http: httpx.Client, limit: int) -> list[dict]:
    """当たり方を測るための、色の入っている売り場の商品（新しい順）。"""
    res = http.get(
        f"{CMS_URL}/api/products",
        params={"where[status][equals]": "active", "limit": limit * 2, "depth": 0, "sort": "-id"},
    )
    res.raise_for_status()
    out = []
    for p in res.json()["docs"]:
        images = [
            {"url": i["shopifyUrl"], "label": i.get("autoAltLabel")}
            for i in p.get("images") or []
            if i.get("shopifyUrl")
        ]
        if p.get("colors") and images:
            out.append({"id": p["id"], "title": p["title"], "images": images, "ids": p["colors"]})
    return out[:limit]


def check(model, http: httpx.Client, limit: int) -> None:
    """入っている値と比べる。地の色は、入っている色のどれかに当たれば合っているとする。"""
    res = http.get(f"{CMS_URL}/api/products/colors/targets", params={"limit": 1})
    res.raise_for_status()
    body = res.json()
    known, names = set(body["options"]), body["names"]
    hit = total = 0
    for product in colored_from_cms(http, limit):
        r = judge(model, http, product)
        have = [names.get(i, i) for i in product["ids"]]
        ok = bool(r["colors"]) and r["colors"][0] in have
        total += 1
        hit += ok
        extra = [c for c in r["colors"] if c not in have and c in known]
        judged, entered = "・".join(r["colors"]) or "-", "・".join(have)
        more = "  余分=" + "・".join(extra) if extra else ""
        print(
            f"  {'○' if ok else '×'} 判定={judged}  入力済み={entered}{more}"
            f"  {r['probs']}  {product['title'][:36]}",
            flush=True,
        )
    print(f"地の色が入力済みの値に当たった: {hit} / {total}")


def send(http: httpx.Client, results: list[dict], apply: bool) -> None:
    items = [{"id": r["id"], "colors": r["colors"]} for r in results if r.get("colors")]
    print(f"CMS に送る: {len(items)} / {len(results)}" + ("" if apply else "（確認だけ）"))
    if not apply or not items:
        return
    for start in range(0, len(items), 50):
        res = http.post(f"{CMS_URL}/api/products/colors", json={"items": items[start : start + 50]})
        res.raise_for_status()
        body = res.json()
        print(f"入れた: {body.get('updated')}  飛ばした: {len(body.get('skipped') or [])}")
        for s in body.get("skipped") or []:
            print(f"  飛ばした {s.get('ref')}: {s.get('reason')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=50, help="CMS から読む商品の数")
    parser.add_argument("--apply", action="store_true", help="CMS に送る")
    parser.add_argument(
        "--check", type=int, metavar="N", help="色の入っている商品 N 点で当たり方を測る"
    )
    parser.add_argument(
        "--from-results",
        action="store_true",
        help="判定し直さず、保存した結果を送る（--apply と使う）",
    )
    args = parser.parse_args()

    http = httpx.Client(timeout=60, follow_redirects=True)
    if args.from_results:
        send(http, json.loads(OUT.read_text()), args.apply)
        return
    if args.check:
        check(clef.from_settings(settings), http, args.check)
        return

    targets = targets_from_cms(http, args.limit)
    print(f"対象: {len(targets)} 件", flush=True)
    if not targets:
        return
    model = clef.from_settings(settings)
    results = []
    for product in targets:
        try:
            r = judge(model, http, product)
        except httpx.HTTPError as e:  # 写真が消えている商品（URL が 404）で、全体を止めない
            print(f"  （飛ばした: 写真を読めません {e}）"[:160], product["title"][:40], flush=True)
            continue
        results.append(r)
        skipped = f"（入れない: {r.get('reason', '')}）"
        print(f"  {'・'.join(r['colors']) or skipped}  {r['probs']}  {r['title'][:40]}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(f"保存: {OUT}")
    send(http, results, args.apply)


if __name__ == "__main__":
    main()
