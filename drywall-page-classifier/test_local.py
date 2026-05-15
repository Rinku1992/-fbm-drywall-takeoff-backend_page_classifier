"""
test_local.py — smoke test for the classifier service.

Usage examples:

  # Local test (after `uvicorn app.main:app --port 8080`):
  python test_local.py --image_dir ./test_pngs --pages 0,1,2

  # Cloud Run test:
  URL=$(gcloud run services describe drywall-page-classifier \\
          --region=us-central1 --format='value(status.url)')
  TOKEN=$(gcloud auth print-identity-token)
  python test_local.py --url $URL --token $TOKEN \\
      --image_dir ./test_pngs --pages 0,1,2,3,4
"""
import argparse
import json
import time
from pathlib import Path

import requests


def test_root(base_url, headers):
    print(f"\n─── GET / ───")
    r = requests.get(f"{base_url}/", headers=headers, timeout=10)
    print(f"  Status: {r.status_code}")
    print(f"  Body:   {r.json()}")
    return r.status_code == 200


def test_healthz(base_url, headers):
    print(f"\n─── GET /healthz ───")
    r = requests.get(f"{base_url}/healthz", headers=headers, timeout=30)
    print(f"  Status: {r.status_code}")
    print(f"  Body:   {r.json()}")
    return r.status_code == 200


def test_classify(base_url, headers, image_paths, page_numbers):
    print(f"\n─── POST /classify_pages ───")
    print(f"  Images: {len(image_paths)}")
    for p in image_paths:
        print(f"    - {p} ({p.stat().st_size / 1e6:.2f} MB)")

    # Build multipart form
    files = []
    for img_path in image_paths:
        files.append(("images", (img_path.name, open(img_path, "rb"), "image/png")))
    metadata = json.dumps({"page_numbers": page_numbers})
    data = {"metadata": metadata}

    # Strip Content-Type from headers — requests sets multipart boundary itself
    h = {k: v for k, v in headers.items() if k.lower() != "content-type"}

    t0 = time.time()
    r = requests.post(f"{base_url}/classify_pages",
                      headers=h, files=files, data=data, timeout=600)
    elapsed = time.time() - t0

    print(f"  Status: {r.status_code} (elapsed: {elapsed:.2f}s)")
    if r.status_code == 200:
        body = r.json()
        print(f"  Inference time:  {body['inference_time_seconds']}s")
        print(f"  Total time:      {body['total_time_seconds']}s")
        print(f"  Pages returned:  {len(body['pages'])}")
        for p in body["pages"]:
            demoted = " [DEMOTED]" if p.get("threshold_demoted") else ""
            print(f"    page {p['page_number']:>3}: "
                  f"{p['plan_type']:<25} conf={p['confidence']:.3f}{demoted}")
    else:
        print(f"  Error body: {r.text}")
    return r.status_code == 200


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--token", default=None,
                        help="Bearer token (gcloud auth print-identity-token)")
    parser.add_argument("--image_dir", required=False,
                        help="Folder with PNG files to send. Files sorted by name.")
    parser.add_argument("--pages", default=None,
                        help="Comma-separated page numbers (one per image, in order). "
                             "Default: 0..N-1.")
    parser.add_argument("--max_images", type=int, default=10,
                        help="Max images to send (default 10 = production batch size)")
    args = parser.parse_args()

    headers = {}
    if args.token:
        headers["Authorization"] = f"Bearer {args.token}"

    print(f"Testing {args.url}")

    ok = True
    ok &= test_root(args.url, headers)
    ok &= test_healthz(args.url, headers)

    if args.image_dir:
        image_dir = Path(args.image_dir)
        all_imgs = sorted(image_dir.glob("*.png"))[:args.max_images]
        if not all_imgs:
            print(f"\n⚠️  No PNG files found in {image_dir}")
        else:
            if args.pages:
                pages = [int(p) for p in args.pages.split(",")]
            else:
                pages = list(range(len(all_imgs)))
            if len(pages) != len(all_imgs):
                print(f"\n⚠️  --pages count ({len(pages)}) != image count "
                      f"({len(all_imgs)}); truncating to min")
                m = min(len(pages), len(all_imgs))
                pages = pages[:m]
                all_imgs = all_imgs[:m]
            ok &= test_classify(args.url, headers, all_imgs, pages)
    else:
        print("\n⚠️  Skipping /classify_pages (no --image_dir provided)")

    print(f"\n{'═' * 50}")
    print(f"{'ALL TESTS PASSED ✓' if ok else 'SOME TESTS FAILED ✗'}")
    print(f"{'═' * 50}")


if __name__ == "__main__":
    main()
