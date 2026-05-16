"""
SHL Catalog Scraper
-------------------
Scrapes Individual Test Solutions from https://www.shl.com/solutions/products/product-catalog/
and saves them to catalog.json.

Run once before starting the server:
    python scraper.py
"""

import requests
from bs4 import BeautifulSoup
import json
import time
import re
from urllib.parse import urljoin

BASE_URL = "https://www.shl.com"
CATALOG_BASE = f"{BASE_URL}/solutions/products/product-catalog/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def get_page(url: str, retries: int = 3) -> BeautifulSoup | None:
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, timeout=20)
            if resp.status_code == 200:
                return BeautifulSoup(resp.text, "html.parser")
            print(f"  [warn] {url} -> HTTP {resp.status_code}")
            time.sleep(2 ** attempt)
        except Exception as e:
            print(f"  [error] {url}: {e}")
            time.sleep(2 ** attempt)
    return None


def scrape_listing_page(start: int) -> tuple[list[dict], bool]:
    """
    Scrapes one page of the catalog listing (12 items per page).
    Returns (items, has_next).
    """
    url = (
        f"{CATALOG_BASE}?action_doFilteringForm=Search"
        f"&f=1&type=1&start={start}"
    )
    soup = get_page(url)
    if not soup:
        return [], False

    items = []
    # The table rows contain each assessment
    table = soup.find("table")
    if not table:
        # Try alternate selector — SHL sometimes wraps in div
        rows = soup.select("div.custom__table-row, tr")
    else:
        rows = table.find_all("tr")

    for row in rows:
        # Find the anchor link with the product name
        link_tag = row.find("a", href=re.compile(r"/solutions/products/product-catalog/view/"))
        if not link_tag:
            link_tag = row.find("a", href=re.compile(r"/products/product-catalog/view/"))
        if not link_tag:
            continue

        name = link_tag.get_text(strip=True)
        href = link_tag.get("href", "")
        url_full = urljoin(BASE_URL, href)

        # Parse the cells for remote_testing, adaptive, test_type
        cells = row.find_all("td")
        remote_testing = False
        adaptive = False
        test_types = []

        if len(cells) >= 4:
            # Cell 1 = name, cell 2 = remote, cell 3 = adaptive, cell 4 = test type
            def has_check(cell):
                return bool(
                    cell.find("span", class_=re.compile(r"catalogue__circle|check|yes", re.I))
                    or cell.find("img", alt=re.compile(r"yes|check", re.I))
                    or "✓" in cell.get_text()
                    or "yes" in cell.get_text(strip=True).lower()
                )

            remote_testing = has_check(cells[1]) if len(cells) > 1 else False
            adaptive = has_check(cells[2]) if len(cells) > 2 else False

            if len(cells) > 3:
                type_text = cells[3].get_text(strip=True)
                # Test types are single letters: A B C D E K P S
                test_types = re.findall(r"\b[ABCDEKPS]\b", type_text)

        items.append({
            "name": name,
            "url": url_full,
            "remote_testing": remote_testing,
            "adaptive_irt": adaptive,
            "test_types": test_types,
            "description": "",  # filled in detail scrape
            "job_levels": [],
            "languages": [],
        })

    # Check if there's a next page
    next_link = soup.find("a", string=re.compile(r"next", re.I))
    if not next_link:
        # Check pagination numbers
        pagination = soup.select("a[href*='start=']")
        current_start = start
        has_next = any(
            int(re.search(r"start=(\d+)", a.get("href", "")).group(1)) > current_start
            for a in pagination
            if re.search(r"start=(\d+)", a.get("href", ""))
        )
    else:
        has_next = True

    return items, has_next


def scrape_detail_page(item: dict) -> dict:
    """Fetches the product detail page to get description, job levels, languages."""
    soup = get_page(item["url"])
    if not soup:
        return item

    # Description — usually in a <p> after the heading
    desc_candidates = soup.select("div.product__content p, .catalogue__description p, main p")
    description_parts = []
    for p in desc_candidates[:3]:
        text = p.get_text(strip=True)
        if len(text) > 40 and "cookie" not in text.lower() and "support" not in text.lower():
            description_parts.append(text)
    item["description"] = " ".join(description_parts[:2])

    # Job levels
    full_text = soup.get_text(" ", strip=True)
    levels = [
        "Entry-Level", "Mid-Professional", "Professional Individual Contributor",
        "Manager", "Front Line Manager", "Director", "Executive", "Graduate",
        "General Population", "Supervisor"
    ]
    item["job_levels"] = [lvl for lvl in levels if lvl.lower() in full_text.lower()]

    # Languages — look for a language section
    lang_section = soup.find(string=re.compile(r"language", re.I))
    if lang_section:
        parent = lang_section.find_parent()
        if parent:
            langs_text = parent.get_text(" ", strip=True)
            common_langs = [
                "English (USA)", "English International", "French", "German",
                "Spanish", "Dutch", "Italian", "Portuguese", "Chinese Simplified",
                "Chinese Traditional", "Japanese", "Korean", "Arabic", "Russian",
                "Polish", "Turkish", "Swedish", "Norwegian", "Danish", "Finnish",
                "Latin American Spanish", "Portuguese (Brazil)", "French (Canada)",
            ]
            item["languages"] = [lg for lg in common_langs if lg in langs_text]

    return item


def scrape_all() -> list[dict]:
    print("Scraping SHL Individual Test Solutions catalog...")
    all_items = []
    start = 0
    page_size = 12  # SHL shows 12 per page

    while True:
        print(f"  Fetching listing page start={start}...")
        items, has_next = scrape_listing_page(start)

        if not items:
            print(f"  No items found at start={start}, stopping.")
            break

        print(f"  Found {len(items)} items on this page.")
        for item in items:
            print(f"    -> Fetching detail: {item['name']}")
            item = scrape_detail_page(item)
            all_items.append(item)
            time.sleep(0.5)  # be polite

        if not has_next:
            break

        start += page_size
        time.sleep(1)

    print(f"\nDone. Scraped {len(all_items)} assessments.")
    return all_items


if __name__ == "__main__":
    catalog = scrape_all()

    if not catalog:
        print("WARNING: No items scraped. Check network / site structure.")
    else:
        with open("catalog.json", "w", encoding="utf-8") as f:
            json.dump(catalog, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(catalog)} items to catalog.json")
