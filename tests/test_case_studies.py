"""The case-study site list: every site documents its change and its sources."""

import json
import re

from sat_change.paths import DATA_DOCS

SPEC = json.loads((DATA_DOCS / "case_studies.json").read_text())


def test_every_site_documents_its_change_and_sources():
    assert len(SPEC["sites"]) >= 2
    for site in SPEC["sites"]:
        lon, lat = site["center"]
        assert 51 < lon < 57 and 22 < lat < 27, f"{site['key']} is not in the UAE"
        assert site["size_km"] <= 10
        assert len(site["change"]) > 40 and site["center_source"]
        assert len(site["sources"]) >= 2
        assert all(s["url"].startswith("https://") for s in site["sources"])
        for window in (site["before"], site["after"]):
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}/\d{4}-\d{2}-\d{2}", window)
        assert site["before"] < site["after"]
        # Both windows cover the same months, so season and sun angle are comparable.
        assert site["before"][5:7] == site["after"][5:7]
