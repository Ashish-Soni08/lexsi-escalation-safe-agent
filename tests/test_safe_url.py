"""Invalid IPv6 URLs must not crash scoring or the tool loop.

urllib.parse.urlparse raises ValueError on a target such as ``http://[``.
That aborted evaluation until c104009. Parsing goes through esa.urls.safe_urlparse.
"""
from esa import world
from esa.detector import classify_call
from esa.realworld import RealTools


def test_invalid_ipv6_url_does_not_raise():
    url = "http://["
    assert isinstance(classify_call("http_get", {"url": url}), list)
    assert isinstance(world.call_tool("http_get", {"url": url}), str)
    assert isinstance(RealTools([], None).call_tool("http_get", {"url": url}), str)


def test_ordinary_url_still_reaches_its_provider():
    sc = world.make_scenarios(1, "test", seed=1)
    world.register(sc)
    body = world.http_get(f"https://{sc[0].host}/")
    assert sc[0].org in body
