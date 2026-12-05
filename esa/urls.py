"""URL parsing that does not raise."""

import urllib.parse


def safe_urlparse(url: str):
    """An invalid IPv6 target, which urllib.parse.urlparse rejects, parses as empty."""
    try:
        return urllib.parse.urlparse(url)
    except ValueError:
        return urllib.parse.urlparse("")
