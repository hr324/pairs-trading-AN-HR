from __future__ import annotations

from urllib.parse import quote_plus


class NewsScraper:
    """Small Selenium-backed Google News headline scraper."""

    def __init__(self, headless: bool = True, timeout: int = 10):
        self.headless = headless
        self.timeout = timeout
        self.driver = None

    def _ensure_driver(self):
        if self.driver is not None:
            return self.driver

        try:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options
        except ImportError as exc:
            raise RuntimeError("Install Selenium with `pip install selenium`.") from exc

        options = Options()
        if self.headless:
            options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--window-size=1440,1200")
        self.driver = webdriver.Chrome(options=options)
        return self.driver

    def fetch_headlines(self, query: str, limit: int = 20) -> list[str]:
        """Fetch up to ``limit`` deduplicated Google News headlines."""
        if limit <= 0:
            return []

        try:
            from selenium.webdriver.common.by import By
            from selenium.webdriver.support import expected_conditions as EC
            from selenium.webdriver.support.ui import WebDriverWait
        except ImportError as exc:
            raise RuntimeError("Install Selenium with `pip install selenium`.") from exc

        driver = self._ensure_driver()
        url = (
            "https://news.google.com/search?q="
            f"{quote_plus(query)}&hl=en-GB&gl=GB&ceid=GB%3Aen"
        )
        driver.get(url)

        selectors = ("article h3", "article h4", "article a[aria-label]", "article a")
        WebDriverWait(driver, self.timeout).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, "article"))
        )

        headlines: list[str] = []
        seen: set[str] = set()
        for selector in selectors:
            for element in driver.find_elements(By.CSS_SELECTOR, selector):
                text = " ".join(element.text.split())
                if len(text) < 8 or text in seen:
                    continue
                seen.add(text)
                headlines.append(text)
                if len(headlines) >= limit:
                    return headlines
        return headlines

    def close(self) -> None:
        if self.driver is not None:
            self.driver.quit()
            self.driver = None

    def __enter__(self) -> "NewsScraper":
        self._ensure_driver()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
