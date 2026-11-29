"""余白を足す前に残した元の画像（FIT_BACKUP_DIR）で、Shopify の商品画像を戻す。

  uv run --env-file .env python -m scripts.shopify_restore_images --product <ID|ハンドル> [--apply]
--apply を付けないときは、戻す画像を表示するだけ。
画像の ID・並び順・alt は変わらない（fileUpdate）。
"""

import argparse

from app import shopify
from app.config import settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--product", action="append", required=True, help="商品の ID（gid・数字）またはハンドル"
    )
    parser.add_argument("--backup-dir", default=settings.fit_backup_dir)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    client = shopify.Shopify(
        settings.shopify_store,
        settings.shopify_client_id,
        settings.shopify_client_secret,
        settings.shopify_admin_token,
    )
    restored = 0
    for search in (shopify.product_search(p) for p in args.product):
        for product in client.products(search):
            for media in product["media"]["nodes"]:
                image = media.get("image")
                if not image:
                    continue
                mime_type = media.get("mimeType") or ""
                path = shopify.backup_path(args.backup_dir, media["id"], mime_type)
                if not path.exists():
                    continue
                label = f"{product['handle']} {media['id']}"
                if not args.apply:
                    print(f"戻す: {label} ← {path}")
                    restored += 1
                    continue
                mime = "image/png" if path.suffix == ".png" else "image/jpeg"
                resource_url = client.stage_upload(path.read_bytes(), path.name, mime)
                new_image = client.replace_image(media["id"], resource_url)
                print(f"戻した: {label} → {new_image['width']}x{new_image['height']}")
                restored += 1
    print(f"{'戻した' if args.apply else '戻す'}: {restored} 枚")


if __name__ == "__main__":
    main()
