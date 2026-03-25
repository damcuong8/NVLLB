import os
import re
import time
import json
import random
import sys
from urllib.parse import urljoin, urlparse, parse_qs, unquote

import requests
from bs4 import BeautifulSoup


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ==================== CẤU HÌNH CRAWL ====================
BASE = "https://gialaitv.vn"

CATEGORIES = [
    "https://gialaitv.vn/category/tieng-dan-toc/tong-hop-bahnar/",
    "https://gialaitv.vn/category/tieng-dan-toc/thoi-su-bahnar/",
]

MATCHED_FILE = "existing_videos.json"
NEW_VIDEOS_FILE = "new_videos.json"
MAX_PAGES = 4

session = requests.Session()
session.headers.update(
    {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Referer": BASE + "/",
    }
)


def is_article_link(href: str) -> bool:
    if not href:
        return False
    parsed = urlparse(urljoin(BASE, href))
    if parsed.netloc and "gialaitv.vn" not in parsed.netloc:
        return False

    path = parsed.path or ""

    if path.startswith("/category/") or path.startswith("/tag/"):
        return False
    if re.search(r"/page/\d+/?$", path):
        return False
    if path.startswith("/wp-content/"):
        return False
    if path in ("/", ""):
        return False

    if re.search(r"\.(jpg|jpeg|png|gif|webp|pdf|mp4|mp3|m4a|wav)$", path, flags=re.I):
        return False

    return True


def norm_url(href: str) -> str:
    return urljoin(BASE, href)


def find_article_links_from_soup(soup: BeautifulSoup):
    links = set()
    selectors = [
        "h1.entry-title a",
        "h2.entry-title a",
        "h3.entry-title a",
        "article a",
        ".entry-title a",
        ".td-module-thumb a",
        "a.more-link",
        ".post-title a",
    ]
    for sel in selectors:
        for a in soup.select(sel):
            href = a.get("href")
            if is_article_link(href):
                links.add(norm_url(href))

    if not links:
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if is_article_link(href):
                links.add(norm_url(href))

    return sorted(links)


def find_mp4_in_text(text: str, base: str = BASE):
    m = re.search(r"https?://[^\s'\"<>]+\.mp4", text)
    if m:
        return m.group(0)
    m2 = re.search(r"/wp-content/uploads/[^\s'\"<>]+\.mp4", text)
    if m2:
        return urljoin(base, m2.group(0))
    return None


def extract_video_url_from_article(html: str, page_url: str):
    soup = BeautifulSoup(html, "html.parser")

    vtag = soup.find("video")
    if vtag:
        src_tag = vtag.find("source")
        if src_tag and src_tag.get("src"):
            return urljoin(page_url, src_tag.get("src"))
        if vtag.get("src"):
            return urljoin(page_url, vtag.get("src"))

    for iframe in soup.find_all("iframe"):
        src = iframe.get("src") or ""
        if ".mp4" in src:
            try:
                qs = parse_qs(urlparse(src).query)
                if "l" in qs:
                    return unquote(qs["l"][0])
            except Exception:
                pass
            if src.startswith("http"):
                return src
            return urljoin(page_url, src)

    mp4 = find_mp4_in_text(html, base=page_url)
    if mp4:
        return mp4
    return None


def load_existing_videos(filepath: str):
    existing_data = []
    existing_filenames = set()

    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
                for item in existing_data:
                    if "filename" in item:
                        existing_filenames.add(item["filename"])
            print(f"📚 Đã tải {len(existing_data)} video từ {filepath}")
        except Exception as e:
            print(f"⚠️ Lỗi đọc file {filepath}: {e}. Sẽ tạo mới.")
    else:
        print(f"ℹ️ Chưa có file {filepath}. Sẽ tạo mới.")

    return existing_data, existing_filenames


def crawl_categories():
    matched_videos, existing_filenames = load_existing_videos(MATCHED_FILE)

    print("\n🔍 Bắt đầu crawl links...\n")

    article_to_category = {}

    for category in CATEGORIES:
        print(f"\n===== CATEGORY: {category} =====")
        for p in range(MAX_PAGES):
            if p == 0:
                page_url = category.rstrip("/")
            else:
                page_url = urljoin(category, f"page/{p + 1}/")

            print(f"📄 Đang crawl trang {p + 1}: {page_url}")
            try:
                time.sleep(random.uniform(1.0, 3.0))
                r = session.get(page_url, timeout=30)
                print(f"   [HTTP {r.status_code}] Response size: {len(r.text):,} chars")

                if r.status_code == 403:
                    print("   ❌ 403 Forbidden — có thể bị chặn. Thử VPN/proxy hoặc chạy lại sau.")
                    break
                if r.status_code == 404:
                    print("   ❌ Không tìm thấy trang, dừng lại category này")
                    break
                if r.status_code != 200:
                    print(f"   ❌ Lỗi HTTP {r.status_code}")
                    break

                soup = BeautifulSoup(r.text, "html.parser")
                links = find_article_links_from_soup(soup)

                new_count = 0
                for link in links:
                    if link not in article_to_category:
                        article_to_category[link] = category
                        new_count += 1

                print(
                    f"   ✅ Tìm thấy {len(links)} links, {new_count} links thêm vào hàng đợi (tổng: {len(article_to_category)})"
                )

            except Exception as e:
                print(f"   ❌ Lỗi: {e}\n")
                break

    all_article_links = sorted(article_to_category.keys())
    print(f"\n📊 Tổng cộng: {len(all_article_links)} bài viết cần kiểm tra\n")
    print("=" * 80)

    new_videos_found = []

    for idx, article in enumerate(all_article_links, 1):
        print(f"\n[{idx}/{len(all_article_links)}] 🔗 {article}")

        try:
            time.sleep(random.uniform(0.5, 1.5))
            r = session.get(article, timeout=30)
            r.raise_for_status()

            mp4_url = extract_video_url_from_article(r.text, article)

            if mp4_url:
                mp4_url = mp4_url.strip().strip('"').strip("'")
                filename = os.path.basename(urlparse(mp4_url).path)

                if filename in existing_filenames:
                    print(f"   ⏩ Đã tồn tại: {filename}")
                else:
                    new_item = {
                        "filename": filename,
                        "article_url": article,
                        "video_url": mp4_url,
                        "category": article_to_category.get(article, ""),
                    }
                    new_videos_found.append(new_item)
                    existing_filenames.add(filename)
                    matched_videos.append(new_item)
                    print(f"   ✅ Video MỚI: {filename}")
            else:
                print("   ❌ Không tìm thấy video")

        except Exception as e:
            print(f"   ❌ Lỗi: {e}")
            continue

    print("\n" + "=" * 80)
    print(f"🎬 KẾT QUẢ: Tìm thấy {len(new_videos_found)} video mới.")

    if new_videos_found:
        with open(NEW_VIDEOS_FILE, "w", encoding="utf-8") as f:
            json.dump(new_videos_found, f, indent=4, ensure_ascii=False)
        print(f"💾 Đã lưu các video mới vào: {NEW_VIDEOS_FILE}")

        with open(MATCHED_FILE, "w", encoding="utf-8") as f:
            json.dump(matched_videos, f, indent=4, ensure_ascii=False)
        print(f"💾 Đã cập nhật file tổng: {MATCHED_FILE}")
    else:
        print("💤 Không có video mới nào được thêm vào.")

    return new_videos_found


if __name__ == "__main__":
    crawl_categories()
