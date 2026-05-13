from bs4 import BeautifulSoup
import requests


def extract_article_from_url(url: str, timeout: int = 10) -> str:
    response = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0 FakeNewsDetector/1.0"},
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    paragraphs = [paragraph.get_text(" ", strip=True) for paragraph in soup.find_all("p")]
    article_text = " ".join(paragraphs)
    article_text = " ".join(article_text.split())

    if len(article_text) < 40:
        raise ValueError("Could not extract enough readable article text from the URL.")

    return article_text

