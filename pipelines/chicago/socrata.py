"""Shared HTTP client and dataset identifiers for Chicago open data."""

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SOCRATA = "https://data.cityofchicago.org"
CRIMES_ID = "ijzp-q8t2"
AREAS_ID = "igwz-8jzy"
TAXI_ID = "ajtu-isnz"
TAXI_ARCHIVE_ID = "wrvz-psew"
PAGE = 50_000


def rideshare_dsid(year: int) -> str:
    return "n26f-ihde" if year <= 2024 else "6dvr-xwnh"


def session() -> requests.Session:
    s = requests.Session()
    retries = Retry(total=3, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                    allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.headers["User-Agent"] = "crime-data-order/0.1 (Chicago open data)"
    return s


def socrata_get(s: requests.Session, dsid: str, params: dict) -> list | dict:
    token = params.pop("_token", None)
    headers = {"X-App-Token": token} if token else {}
    r = s.get(f"{SOCRATA}/resource/{dsid}.json", params=params, headers=headers, timeout=300)
    if r.status_code != 200:
        raise SocrataTimeout(f"Socrata {dsid} error {r.status_code}: {r.text[:300]}")
    return r.json()


class SocrataTimeout(RuntimeError):
    pass
