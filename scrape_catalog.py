"""
SHL Catalog Scraper
Fetches all Individual Test Solutions from https://www.shl.com/solutions/products/product-catalog/
Saves to catalog.json for use by the agent.

Run once before starting the server:
    python scrape_catalog.py
"""

import requests
from bs4 import BeautifulSoup
import json
import time
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

BASE_URL = "https://www.shl.com"
CATALOG_URL = f"{BASE_URL}/solutions/products/product-catalog/"
PAGE_SIZE = 12  # SHL returns 12 items per page

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


def fetch_page(start: int, session: requests.Session) -> Optional[BeautifulSoup]:
    """Fetch one page of the catalog (type=1 means Individual Test Solutions)."""
    params = {
        "type": "1",
        "start": str(start),
        "action_doFilteringForm": "Search",
        "f": "1",
    }
    try:
        resp = session.get(CATALOG_URL, params=params, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "html.parser")
    except requests.RequestException as e:
        log.error(f"Failed to fetch page at start={start}: {e}")
        return None


def parse_products(soup: BeautifulSoup) -> list[dict]:
    """Extract product rows from a catalog page."""
    products = []

    # SHL catalog renders products as table rows or card elements
    # Try table rows first (the catalog uses a table with class patterns)
    rows = soup.select("table.custom-table tbody tr")
    if not rows:
        # Try alternate selectors
        rows = soup.select("[data-course-id], .product-catalogue__row, .catalogue-row")

    for row in rows:
        try:
            # Name and URL
            link = row.select_one("a[href]")
            if not link:
                continue
            name = link.get_text(strip=True)
            href = link.get("href", "")
            url = href if href.startswith("http") else BASE_URL + href

            # Remote testing indicator
            cols = row.find_all("td")

            remote = False
            adaptive = False
            test_types = []

            if len(cols) >= 2:
                # Column markers - SHL uses checkmark images or text
                for col in cols[1:]:
                    text = col.get_text(strip=True)
                    img = col.find("img")
                    has_check = bool(img and "yes" in (img.get("alt", "").lower() + img.get("src", "").lower())) or text in ("●", "✓", "Yes", "yes")

                    classes = " ".join(col.get("class", []))
                    if "remote" in classes.lower() and has_check:
                        remote = True
                    elif "adaptive" in classes.lower() and has_check:
                        adaptive = True

            # Test type badges
            for badge in row.select(".badge, .test-type, span[class*='type']"):
                code = badge.get_text(strip=True).upper()
                if code in TEST_TYPE_MAP:
                    test_types.append(code)

            # Fallback: look for single-letter codes in any span
            if not test_types:
                for span in row.find_all("span"):
                    t = span.get_text(strip=True).upper()
                    if t in TEST_TYPE_MAP:
                        test_types.append(t)

            if name:
                products.append(
                    {
                        "name": name,
                        "url": url,
                        "remote_testing": remote,
                        "adaptive_irt": adaptive,
                        "test_types": test_types,
                        "test_type_labels": [TEST_TYPE_MAP.get(t, t) for t in test_types],
                    }
                )
        except Exception as e:
            log.warning(f"Error parsing row: {e}")

    return products


def get_total_count(soup: BeautifulSoup) -> int:
    """Try to extract total product count from the page."""
    # Look for pagination or count text
    for selector in [".total-count", ".results-count", ".catalogue-count"]:
        el = soup.select_one(selector)
        if el:
            text = el.get_text()
            import re
            nums = re.findall(r"\d+", text)
            if nums:
                return int(nums[-1])

    # Count pagination links
    pages = soup.select(".pagination a, .pager a")
    if pages:
        last = pages[-1].get_text(strip=True)
        import re
        nums = re.findall(r"\d+", last)
        if nums:
            return int(nums[0]) * PAGE_SIZE

    return 0


def scrape_catalog() -> list[dict]:
    """Scrape all Individual Test Solutions from the SHL catalog."""
    session = requests.Session()
    all_products = []
    start = 0
    max_pages = 50  # safety cap

    log.info("Starting SHL catalog scrape...")

    first_page = fetch_page(0, session)
    if not first_page:
        log.error("Could not fetch first page. Check network access.")
        return []

    total = get_total_count(first_page)
    log.info(f"Estimated total products: {total or 'unknown'}")

    products = parse_products(first_page)
    log.info(f"Page 1: found {len(products)} products")
    all_products.extend(products)

    page = 2
    while page <= max_pages:
        start += PAGE_SIZE
        time.sleep(1.5)  # polite delay

        soup = fetch_page(start, session)
        if not soup:
            break

        products = parse_products(soup)
        if not products:
            log.info(f"Page {page}: no products found, stopping.")
            break

        log.info(f"Page {page}: found {len(products)} products")
        all_products.extend(products)
        page += 1

        if total and start + PAGE_SIZE >= total:
            break

    # Deduplicate by URL
    seen = set()
    unique = []
    for p in all_products:
        if p["url"] not in seen:
            seen.add(p["url"])
            unique.append(p)

    log.info(f"Total unique products scraped: {len(unique)}")
    return unique


def enrich_with_details(products: list[dict], session: requests.Session) -> list[dict]:
    """
    Optionally fetch each product's detail page to get full description.
    Only runs if the product page is reachable. Skips on error.
    """
    enriched = []
    for i, p in enumerate(products):
        try:
            resp = session.get(p["url"], headers=HEADERS, timeout=10)
            if resp.ok:
                soup = BeautifulSoup(resp.text, "html.parser")
                # Try common description selectors
                desc = ""
                for sel in [
                    ".product-description", ".assessment-description",
                    ".content-block p", "article p", ".hero-description",
                    "meta[name='description']",
                ]:
                    el = soup.select_one(sel)
                    if el:
                        if el.name == "meta":
                            desc = el.get("content", "")
                        else:
                            desc = el.get_text(strip=True)
                        if len(desc) > 50:
                            break
                p["description"] = desc[:500]
            log.info(f"[{i+1}/{len(products)}] Enriched: {p['name']}")
        except Exception as e:
            log.warning(f"Could not enrich {p['name']}: {e}")
            p.setdefault("description", "")
        time.sleep(0.8)
        enriched.append(p)
    return enriched


if __name__ == "__main__":
    products = scrape_catalog()

    if not products:
        log.warning("Scraper returned 0 products. Using fallback catalog.")
        # The app/catalog.json fallback will be used instead.
    else:
        # Optionally enrich (comment out if too slow)
        # session = requests.Session()
        # products = enrich_with_details(products, session)
        pass

    output = "app/catalog.json"
    with open(output, "w") as f:
        json.dump(products, f, indent=2)
    log.info(f"Saved {len(products)} products to {output}")
