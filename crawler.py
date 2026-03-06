import requests
from bs4 import BeautifulSoup


def crawl_website(url):

    response = requests.get(url)

    soup = BeautifulSoup(response.text, "html.parser")

    text = soup.get_text()
    text = " ".join(text.split())

    return text