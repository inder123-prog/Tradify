import re


KNOWN_COMPANIES: dict[str, str] = {
    "NVIDIA": "NVDA",
    "Nvidia": "NVDA",
    "Advanced Micro Devices": "AMD",
    "AMD": "AMD",
    "Microsoft": "MSFT",
    "Apple": "AAPL",
    "Alphabet": "GOOGL",
    "Google": "GOOGL",
    "Tesla": "TSLA",
    "Meta": "META",
    "Amazon": "AMZN",
    "Intel": "INTC",
    "Super Micro": "SMCI",
    "Broadcom": "AVGO",
}

STOP_WORDS = {"CEO", "CFO", "SEC", "USA", "Fed", "AI", "ETF", "IPO"}
TICKER_PATTERN = re.compile(r"(?<![A-Za-z])\$?([A-Z]{2,5})(?![A-Za-z])")


def extract_tickers(text: str, tracked_tickers: list[str]) -> list[str]:
    tracked = set(tracked_tickers)
    found = {match.group(1) for match in TICKER_PATTERN.finditer(text) if match.group(1) not in STOP_WORDS}
    for company, ticker in KNOWN_COMPANIES.items():
        if company.lower() in text.lower():
            found.add(ticker)
    return sorted(found & tracked)


def extract_companies(text: str) -> list[str]:
    companies = {company for company in KNOWN_COMPANIES if company.lower() in text.lower() and len(company) > 3}
    return sorted(companies)
