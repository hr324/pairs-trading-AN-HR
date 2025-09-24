# Optional: wire this up when you’re ready.
from __future__ import annotations

class NewsScraper:
    def __init__(self, headless: bool = True):
        self.headless = headless
        self.driver = None  # create Selenium driver here when you enable it

    def fetch_headlines(self, query: str) -> list[str]:
        # TODO: implement actual scraping with Selenium/WebDriverWait
        return []
