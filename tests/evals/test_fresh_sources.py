# SPDX-License-Identifier: MIT
"""Reading the sources: every name, code and address below is invented (ADR-0004)."""

from __future__ import annotations

import gzip
import io
import json
import threading
import urllib.error
import zipfile
from collections.abc import Iterator
from datetime import date
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from evals import fresh_sources as sources
from evals.fresh_sources import Record, Web

SINCE = date(2030, 1, 10)
AFTER = 1894500000  # 2030-01-13
BEFORE = 1893000000


class Canned(Web):
    """Answers from a dictionary, and refuses an address nobody prepared."""

    def __init__(self, folder: Path, pages: dict[str, bytes]) -> None:
        super().__init__(folder, folder / "requests.jsonl", pause=0)
        self.pages = pages
        self.asked: list[str] = []

    def _open(self, url: str) -> Any:
        self.asked.append(url)
        body = io.BytesIO(self.pages[url])
        body.headers = Message()  # type: ignore[attr-defined]
        return body


def zipped(files: dict[str, str]) -> bytes:
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return packed.getvalue()


def test_barcodes_meet_whatever_their_padding_and_shop_codes_are_no_barcode() -> None:
    assert sources.gtin("0001234567895") == sources.gtin("1234567895")
    assert sources.gtin("00001234") is None
    assert sources.gtin("12345678X") is None


def test_company_numbers_are_recognised_and_other_registrations_are_not() -> None:
    assert sources.company_number("1234567") == "01234567"
    assert sources.company_number("sc 123456") == "SC123456"
    assert sources.company_number("Provider ID: 1234567") is None


def delta(*items: dict[str, Any]) -> bytes:
    return gzip.compress(b"\n".join(json.dumps(i).encode() for i in items))


def item(code: str, name: str, **more: Any) -> dict[str, Any]:
    return {
        "code": code,
        "product_name": name,
        "countries_tags": ["en:united-states"],
        "created_t": AFTER,
        "last_modified_t": AFTER,
        "creator": "some-app",
    } | more


def test_only_products_people_described_themselves_since_the_date_are_taken(
    tmp_path: Path,
) -> None:
    base = "https://static.openfoodfacts.org/data/delta/"
    old, new, newer = (
        "d_1_2.json.gz",
        f"d_2_{AFTER}.json.gz",
        f"d_2_{AFTER + 9}.json.gz",
    )
    web = Canned(
        tmp_path,
        {
            base + "index.txt": f"{newer}\n{new}\n{old}\n".encode(),
            base + new: delta(
                item(
                    "0001234567895",
                    "Zorbel &amp; Oat Bar",
                    brands="Quillo",
                    quantity="40 g",
                ),
                item("0002234567895", "Copied", creator="usda-ndb-import"),
                item("0003234567895", "Copied", data_sources_tags=["database-usda"]),
                item("0004234567895", "From the maker", owner="org-quillo"),
                item("0005234567895", "Untouched since", last_modified_t=BEFORE),
                item("0006234567895", ""),
                item("0007234567895", "Sold elsewhere", countries_tags=["en:france"]),
            ),
            base + newer: delta(item("0001234567895", "Zorbel Bar", brands="Quillo")),
        },
    )
    records = list(sources.open_food_facts(web, SINCE))
    assert [(r.fields["name"], r.shared_id, r.dated) for r in records] == [
        ("Zorbel Bar", "1234567895", "2030-01-13")
    ]
    assert base + old not in web.asked


def test_the_newest_declaration_of_a_barcode_is_kept_and_joined_to_its_name(
    tmp_path: Path,
) -> None:
    site = "https://fdc.nal.usda.gov"
    stem = "/fdc-datasets/FoodData_Central_branded_food_csv_"
    head = (
        "fdc_id,brand_owner,brand_name,subbrand_name,gtin_upc,branded_food_category,"
        "package_weight,modified_date,market_country\n"
    )
    branded = head + (
        "9,Quillo Foods,QUILLO,,01234567895,Snacks,40 g,2029-05-01,United States\n"
        "7,Quillo Foods,QUILLO,,01234567895,Snacks,45 g,2028-05-01,United States\n"
        "8,Quillo Foods,QUILLO,,02234567895,Snacks,45 g,2028-05-01,New Zealand\n"
    )
    food = "fdc_id,description\n7,OLD NAME\n8,ELSEWHERE\n9,ZORBEL BAR\n"
    archive = zipped({"x/branded_food.csv": branded, "x/food.csv": food})
    page = f'<a href="{stem}2028-01-01.zip"><a href="{stem}2029-06-01.zip">'
    web = Canned(
        tmp_path,
        {
            site + "/download-datasets/": page.encode(),
            site + stem + "2029-06-01.zip": archive,
        },
    )
    (record,) = sources.food_data_central(web, SINCE, [])
    assert record.shared_id == "1234567895"
    assert record.fields["name"] == "ZORBEL BAR"
    assert record.fields["size"] == "40 g"


def supplier(name: str, number: str | None, role: str = "supplier") -> dict[str, Any]:
    return {
        "name": name,
        "roles": [role],
        "identifier": {"id": number} if number else {},
        "address": {"locality": "Nowhereton", "postalCode": "ZZ1 1ZZ"},
        "contactPoint": {"email": "somebody@example.invalid"},
    }


def test_suppliers_are_read_over_all_pages_without_contacts_and_once_each(
    tmp_path: Path,
) -> None:
    first = (
        "https://www.find-tender.service.gov.uk/api/1.0/ocdsReleasePackages"
        "?updatedFrom=2030-01-10T00:00:00&stages=award&limit=100"
    )

    def page(following: str | None, *parties: dict[str, Any]) -> bytes:
        releases = (
            [{"date": "2030-01-12T09:00:00Z", "parties": list(parties)}]
            if parties
            else []
        )
        links = {"next": following} if following else {}
        return json.dumps({"releases": releases, "links": links}).encode()

    web = Canned(
        tmp_path,
        {
            first: page(
                "https://two",
                supplier("Quillo Ltd", None),
                supplier("A Council", None, "buyer"),
            ),
            "https://two": page("https://three", supplier("Quillo Ltd", "1234567")),
            "https://three": page("https://four"),
        },
    )
    (record,) = sources.find_a_tender(web, SINCE)
    assert record.shared_id == "01234567"
    assert "example.invalid" not in json.dumps(record.fields)


def test_the_register_is_cut_to_companies_that_share_something_with_a_supplier(
    tmp_path: Path,
) -> None:
    site = "https://download.companieshouse.gov.uk/"
    name = "BasicCompanyDataAsOneFile-2030-01-24.zip"
    columns = [*sources._REGISTER, "Unused"]

    def row(company: str, number: str, postcode: str, former: str = "") -> str:
        cells = dict.fromkeys(columns, "") | {
            "CompanyName": company,
            "CompanyNumber": number,
            "RegAddress.PostCode": postcode,
            "PreviousName_1.CompanyName": former,
            "PreviousName_1.CONDATE": "05/04/2029" if former else "",
            "IncorporationDate": "03/02/2001",
        }
        return ",".join(cells.values())

    table = "\n".join(
        [
            # The real header has spaces before some names, and some entries are broken.
            ", ".join(columns),
            row("QUILLO HOLDINGS LIMITED", "00000001", "ZZ9 9ZZ"),
            row("THE SAME DOOR LIMITED", "00000002", "ZZ1 1ZZ"),
            row("RENAMED LIMITED", "01234567", "ZZ8 8ZZ", "QUILLO LTD"),
            row("UNRELATED LIMITED", "00000003", "ZZ7 7ZZ"),
            "BROKEN",
        ]
    )
    web = Canned(
        tmp_path,
        {
            site + "en_output.html": f'<a href="{name}">'.encode(),
            site + name: zipped({"all.csv": table}),
        },
    )
    fields = {"name": "The Quillo Ltd", "postcode": "zz1 1zz"}
    left = [Record("k", fields, "01234567", "2030-01-12")]
    records = list(sources.companies_house(web, SINCE, left))
    assert [r.shared_id for r in records] == ["00000001", "00000002", "01234567"]
    assert records[2].fields["former names"] == "QUILLO LTD"
    assert [r.dated for r in records] == ["2001-02-03", "2001-02-03", "2029-04-05"]


def oai(token: str, *papers: str) -> bytes:
    return (
        '<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><ListRecords>'
        + "".join(
            '<record><metadata><arXiv xmlns="http://arxiv.org/OAI/arXiv/">'
            f"{paper}</arXiv></metadata></record>"
            for paper in papers
        )
        + f"<resumptionToken>{token}</resumptionToken></ListRecords></OAI-PMH>"
    ).encode()


def test_arxiv_is_read_to_its_last_page(tmp_path: Path) -> None:
    site = "https://oaipmh.arxiv.org/oai?verb=ListRecords&"
    authors = (
        "<authors><author><keyname>Zorbel</keyname><forenames>Ima</forenames></author>"
        "<author><keyname>Quillo Group</keyname></author></authors>"
    )
    one = (
        f"<id>3001.1</id><created>2030-01-11</created>{authors}<title>On\n  Zorbels</title>"
        "<doi>10.5555/ABC.1 10.5555/other</doi>"
    )
    two = f"<id>3001.2</id><created>2029-01-11</created>{authors}<title>More</title>"
    web = Canned(
        tmp_path,
        {
            f"{site}metadataPrefix=arXiv&from=2030-01-10": oai("a b", one),
            f"{site}resumptionToken=a%20b": oai("", two),
        },
    )
    first, second = sources.arxiv(web, SINCE)
    assert first.shared_id == "10.5555/abc.1"
    assert first.fields == {
        "title": "On Zorbels",
        "authors": "Ima Zorbel, Quillo Group",
        "journal": "",
        "year": "2030",
    }
    assert second.shared_id is None


class CrossrefLike(Web):
    """Answers a filter the way the real service does: 1000 at a time, then a short page."""

    def __init__(self, folder: Path, items: list[dict[str, Any]]) -> None:
        super().__init__(folder, folder / "requests.jsonl", pause=0)
        self.items = items

    def get(self, url: str) -> bytes:
        query = parse_qs(urlsplit(url).query)
        wanted = [part.split(":", 1) for part in query["filter"][0].split(",")]
        assert ["from-created-date", "2030-01-10"] in wanted
        dois = {value for name, value in wanted if name == "doi"}
        issns = {value for name, value in wanted if name == "issn"}
        found = [
            i
            for i in self.items
            if i["DOI"].lower() in dois or issns & set(i.get("ISSN", []))
        ]
        start = 0 if query["cursor"] == ["*"] else int(query["cursor"][0])
        page = {"items": found[start : start + 1000], "next-cursor": str(start + 1000)}
        return json.dumps({"message": page}).encode()


def test_a_match_arrives_with_everything_its_journal_registered(tmp_path: Path) -> None:
    created = {"date-time": "2030-01-12T00:00:00Z", "date-parts": [[2030, 1, 12]]}
    match = {
        "DOI": "10.5555/ABC.1",
        "title": ["On <i>Zorbels</i> &amp; Oats"],
        "subtitle": ["a survey"],
        "author": [{"given": "I.", "family": "Zorbel"}, {"name": "Quillo Group"}],
        "container-title": ["Journal of Zorbels"],
        "published": {"date-parts": [[2029]]},
        "created": created,
        "ISSN": ["0000-0001"],
    }
    others = [
        {
            "DOI": f"10.5555/{n}",
            "title": [f"Paper {n}"],
            "created": created,
            "ISSN": ["0000-0001"],
        }
        for n in range(1100)
    ]
    untitled = {"DOI": "10.5555/none", "created": created, "ISSN": ["0000-0001"]}
    elsewhere = {
        "DOI": "10.5555/far",
        "title": ["Far"],
        "created": created,
        "ISSN": ["0000-0002"],
    }
    web = CrossrefLike(tmp_path, [match, *others, untitled, elsewhere])
    left = [
        Record("3001.1", {}, "10.5555/abc.1", "2030-01-11"),
        Record("x", {}, None, ""),
    ]
    records = {r.shared_id: r for r in sources.crossref(web, SINCE, left)}
    assert len(records) == 1101
    assert records["10.5555/abc.1"].fields == {
        "title": "On Zorbels & Oats: a survey",
        "authors": "I. Zorbel, Quillo Group",
        "journal": "Journal of Zorbels",
        "year": "2029",
    }
    assert records["10.5555/7"].fields["year"] == "2030"


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, list[str]]]:
    """A real HTTP server on this machine: busy at first, and broken where asked."""
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append(self.headers["User-Agent"])
            if self.path == "/missing":
                self.send_error(404)
            elif self.path == "/busy" or (self.path == "/file" and len(seen) < 3):
                self.send_response(429)
                if len(seen) == 1:
                    self.send_header("Retry-After", "0")
                self.end_headers()
            else:
                self.send_response(200)
                self.send_header("Content-Length", "9" if self.path == "/cut" else "4")
                self.end_headers()
                self.wfile.write(b"body")

        def log_message(self, format: str, *args: Any) -> None:
            """Keep the test output quiet."""

    running = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_port}", seen
    running.shutdown()
    running.server_close()


def test_a_busy_source_is_waited_for_and_a_kept_answer_is_not_asked_for_again(
    tmp_path: Path, server: tuple[str, list[str]]
) -> None:
    site, seen = server
    web = Web(tmp_path, tmp_path / "requests.jsonl", pause=0)
    assert web.save(site + "/file").read_bytes() == b"body"
    assert web.save(site + "/file").read_bytes() == b"body"
    assert web.get(site + "/page") == b"body"
    assert seen == [sources.AGENT] * 4  # two refusals, the file, the page
    noted = [json.loads(line) for line in (tmp_path / "requests.jsonl").open()]
    assert [note["url"] for note in noted] == [site + "/file", site + "/page"]
    assert noted[0]["bytes"] == 4


@pytest.mark.parametrize("path", ["/missing", "/busy"])
def test_a_source_that_keeps_refusing_is_an_error(
    tmp_path: Path, server: tuple[str, list[str]], path: str
) -> None:
    with pytest.raises(urllib.error.HTTPError):
        Web(tmp_path, tmp_path / "log", pause=0).get(server[0] + path)


def test_a_download_cut_short_is_not_kept(
    tmp_path: Path, server: tuple[str, list[str]]
) -> None:
    with pytest.raises(OSError, match="4 bytes of 9"):
        Web(tmp_path, tmp_path / "log", pause=0).save(server[0] + "/cut")
    assert not (tmp_path / "cut").exists()


def test_every_source_names_its_licence_and_the_page_that_grants_it() -> None:
    for domain in sources.DOMAINS.values():
        for source in domain.sources:
            assert source.licence
            assert source.evidence.startswith("https://")
