# SPDX-License-Identifier: MIT
"""Where the fresh pairs come from: two lists per domain, written by different people.

Every source here was checked on 2026-12-28 for a licence that allows this use, and each
``evidence`` link is the page that says so. Records are data from strangers: they are parsed
and never executed, and archives are read as streams and never unpacked.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import html
import io
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from operator import itemgetter
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree

AGENT = "record-matching-research/1.0"
_PAUSE = {"oaipmh.arxiv.org": 3.0}  # its terms: one request every three seconds
_TRIES = 6


@dataclass(frozen=True, slots=True)
class Record:
    """One entry of a list. ``shared_id`` never reaches the engine or a labeller."""

    key: str
    fields: dict[str, str]
    shared_id: str | None
    dated: str


@dataclass(frozen=True, slots=True)
class Source:
    name: str
    licence: str
    evidence: str


@dataclass
class Web:
    """One request at a time, spaced out, and each one written down in ``log``.

    Every answer is kept in ``folder``, so a run that was cut short does not ask twice.
    """

    folder: Path
    log: Path
    pause: float = 1.2
    _last: dict[str, float] = field(default_factory=dict)

    def _open(self, url: str) -> Any:
        host = urlsplit(url).netloc
        request = urllib.request.Request(url, headers={"User-Agent": AGENT})
        for attempt in range(_TRIES):
            due = self._last.get(host, 0.0) + min(self.pause, 1.0) * _PAUSE.get(
                host, 1.2
            )
            time.sleep(max(0.0, due - time.monotonic()))
            try:
                return urllib.request.urlopen(request, timeout=90)
            except urllib.error.HTTPError as error:
                if error.code not in (429, 503) or attempt == _TRIES - 1:
                    raise
                asked = error.headers.get("Retry-After", "")
                time.sleep(
                    int(asked) if asked.isdigit() else self.pause * 4 * 2**attempt
                )
            finally:
                self._last[host] = time.monotonic()
        raise AssertionError("unreachable")

    def _note(self, url: str, size: int, digest: str) -> None:
        at = datetime.now(UTC).isoformat(timespec="seconds")
        line = json.dumps({"at": at, "url": url, "bytes": size, "sha256": digest})
        with self.log.open("a", encoding="utf-8") as out:
            out.write(line + "\n")

    def get(self, url: str) -> bytes:
        return self.save(url, hashlib.sha256(url.encode()).hexdigest()).read_bytes()

    def save(self, url: str, name: str | None = None) -> Path:
        target = self.folder / (name or url.rsplit("/", 1)[1])
        if not target.exists():
            part = target.with_name(target.name + ".part")
            digest, size = hashlib.sha256(), 0
            with self._open(url) as response, part.open("wb") as out:
                while block := response.read(1 << 20):
                    out.write(block)
                    digest.update(block)
                    size += len(block)
                expected = response.headers.get("Content-Length")
            if expected is not None and int(expected) != size:
                raise OSError(f"{url}: {size} bytes of {expected}")
            part.rename(target)
            self._note(url, size, digest.hexdigest())
        return target


def _text(value: object) -> str:
    """Plain text on one line; publishers deposit titles with markup in them."""
    return " ".join(
        html.unescape(re.sub(r"</?[a-zA-Z][^<>]*>", "", str(value or ""))).split()
    )


def _table(
    archive: Path, ending: str, columns: Sequence[str]
) -> Iterator[dict[str, str]]:
    with zipfile.ZipFile(archive) as opened:
        name = next(n for n in opened.namelist() if n.endswith(ending))
        with opened.open(name) as raw:
            rows = csv.reader(io.TextIOWrapper(raw, "utf-8", newline=""))
            header = [column.strip() for column in next(rows)]
            pick = itemgetter(*(header.index(column) for column in columns))
            for row in rows:
                # The register holds a few entries broken over two lines.
                if len(row) == len(header):
                    yield dict(zip(columns, pick(row), strict=True))


# Products: what shoppers typed from the packet, against what the maker declared.


def gtin(code: str) -> str | None:
    """A barcode without its padding. Short codes are a shop's own and mean nothing outside."""
    digits = code.strip().lstrip("0")
    return digits if digits.isdigit() and 8 <= len(digits) <= 14 else None


def open_food_facts(web: Web, since: date) -> Iterator[Record]:
    """Products sold in the United States that somebody created or changed since the date."""
    base = "https://static.openfoodfacts.org/data/delta/"
    start = datetime(since.year, since.month, since.day, tzinfo=UTC).timestamp()
    latest: dict[str, Record] = {}
    for name in sorted(web.get(base + "index.txt").decode().split()):
        if int(name.split(".")[0].rsplit("_", 1)[1]) < start:
            continue
        with gzip.open(web.save(base + name), "rb") as lines:
            for line in lines:
                if b'"en:united-states"' not in line:
                    continue
                item = json.loads(line)
                origin = " ".join(
                    [*(item.get("data_sources_tags") or []), str(item.get("creator"))]
                )
                # Entries loaded from the USDA's own list, or by the maker, are copies of the
                # other side and not a second description.
                if (
                    "usda" in origin
                    or item.get("owner")
                    or not item.get("product_name")
                ):
                    continue
                if (item.get("last_modified_t") or 0) < start:
                    continue
                code = str(item["code"])
                latest[code] = Record(
                    code,
                    {
                        "name": _text(item["product_name"]),
                        "brand": _text(item.get("brands")),
                        "size": _text(item.get("quantity")),
                    },
                    gtin(code),
                    datetime.fromtimestamp(item["created_t"], UTC).date().isoformat(),
                )
    yield from latest.values()


_BRANDED = [
    "fdc_id",
    "gtin_upc",
    "market_country",
    "brand_name",
    "subbrand_name",
    "brand_owner",
    "package_weight",
    "branded_food_category",
    "modified_date",
]


def food_data_central(web: Web, since: date, left: list[Record]) -> Iterator[Record]:
    """The newest entry for each barcode in the USDA's branded foods."""
    site = "https://fdc.nal.usda.gov"
    page = web.get(site + "/download-datasets/").decode()
    links = re.findall(
        r"/fdc-datasets/FoodData_Central_branded_food_csv_[\d-]+\.zip", page
    )
    archive = web.save(site + max(links))
    newest: dict[str, dict[str, str]] = {}
    for row in _table(archive, "/branded_food.csv", _BRANDED):
        code = gtin(row["gtin_upc"])
        if code and row["market_country"] in ("United States", "US"):
            kept = newest.get(code)
            if kept is None or int(row["fdc_id"]) > int(kept["id"]):
                newest[code] = {
                    "id": row["fdc_id"],
                    "brand": row["brand_name"],
                    "range": row["subbrand_name"],
                    "maker": row["brand_owner"],
                    "size": row["package_weight"],
                    "category": row["branded_food_category"],
                    "changed": row["modified_date"],
                }
    codes = {row["id"]: code for code, row in newest.items()}
    for row in _table(archive, "/food.csv", ("fdc_id", "description")):
        if code := codes.get(row["fdc_id"]):
            found = newest[code]
            names = ("brand", "range", "maker", "size", "category")
            fields = {"name": _text(row["description"])} | {
                n: _text(found[n]) for n in names
            }
            yield Record(row["fdc_id"], fields, code, found["changed"])


# Companies: suppliers as a public buyer typed them, against the company register.

_STREET = ("RegAddress.CareOf", "RegAddress.AddressLine1", "RegAddress.AddressLine2")
_FORMER = tuple(f"PreviousName_{n}.CompanyName" for n in range(1, 11))
_PLACE = ("RegAddress.PostTown", "RegAddress.PostCode", "RegAddress.Country")
_RENAMED = tuple(f"PreviousName_{n}.CONDATE" for n in range(1, 11))
_REGISTER = (
    "CompanyName",
    "CompanyNumber",
    "IncorporationDate",
    *_STREET,
    *_PLACE,
    *_FORMER,
    *_RENAMED,
)
_COMPANY = re.compile(r"\d{8}|(?:SC|NI|OC|SO|NC|R0|FC|IP|SP|RS|LP|SL|NL)\d{6}")
_FIRST_WORD = re.compile(r"(?:the\s+)?[^a-z0-9]*([a-z0-9]+)")


def company_number(text: str) -> str | None:
    number = text.replace(" ", "").upper()
    number = number.zfill(8) if number.isdigit() and len(number) >= 6 else number
    return number if _COMPANY.fullmatch(number) else None


def find_a_tender(web: Web, since: date, until: date | None = None) -> Iterator[Record]:
    """Suppliers named in United Kingdom contract awards published since the date."""
    site = "https://www.find-tender.service.gov.uk/api/1.0/ocdsReleasePackages"
    end = f"&updatedTo={until}T23:59:59" if until else ""
    url: str | None = f"{site}?updatedFrom={since}T00:00:00{end}&stages=award&limit=100"
    found: dict[str, Record] = {}
    while url:
        package = json.loads(web.get(url))
        for release in package["releases"]:
            for party in release.get("parties", []):
                if "supplier" not in party.get("roles", []):
                    continue
                address = party.get("address", {})
                fields = {
                    "name": _text(party.get("name")),
                    "address": _text(address.get("streetAddress")),
                    "town": _text(address.get("locality")),
                    "postcode": _text(address.get("postalCode")),
                    "country": _text(address.get("countryName")),
                }
                number = company_number(
                    str(party.get("identifier", {}).get("id") or "")
                )
                key = json.dumps(fields)
                if key not in found or not found[key].shared_id:
                    found[key] = Record(key, fields, number, release["date"][:10])
        url = package.get("links", {}).get("next") if package["releases"] else None
    yield from found.values()


def _first_word(name: str) -> str:
    match = _FIRST_WORD.match(name.lower())
    return match[1] if match else ""


def companies_house(web: Web, since: date, left: list[Record]) -> Iterator[Record]:
    """The part of the register that could hold these suppliers.

    Kept: companies sharing a first word, a postcode or a number with any supplier. All 5.7
    million take a quarter of an hour to index and the rest share nothing worth finding.
    """
    site = "https://download.companieshouse.gov.uk/"
    page = web.get(site + "en_output.html").decode()
    archive = web.save(
        site + max(re.findall(r"BasicCompanyDataAsOneFile-[\d-]+\.zip", page))
    )
    numbers = {r.shared_id for r in left}
    words = {_first_word(r.fields["name"]) for r in left} - {""}
    postcodes = {r.fields["postcode"].replace(" ", "").upper() for r in left} - {""}
    for row in _table(archive, ".csv", _REGISTER):
        number, name = row["CompanyNumber"], row["CompanyName"]
        postcode = row["RegAddress.PostCode"]
        if not (
            number in numbers
            or _first_word(name) in words
            or postcode.replace(" ", "") in postcodes
        ):
            continue
        yield Record(
            number,
            {
                "name": _text(name),
                "former names": _text(
                    " / ".join(filter(None, (row[part] for part in _FORMER)))
                ),
                "address": _text(
                    ", ".join(filter(None, (row[part] for part in _STREET)))
                ),
                "town": _text(row["RegAddress.PostTown"]),
                "postcode": _text(postcode),
                "country": _text(row["RegAddress.Country"]),
            },
            number,
            max(
                "-".join(reversed(row[part].split("/")))
                for part in ("IncorporationDate", *_RENAMED)
            ),
        )


# Papers: what authors told arXiv, against what the publisher registered.

_DOI = re.compile(r"10\.\d{4,9}/[^\s;,]+")


def doi(text: str) -> str | None:
    match = _DOI.search(text)
    return match[0].rstrip(".").lower() if match else None


def arxiv(web: Web, since: date, until: date | None = None) -> Iterator[Record]:
    """Every arXiv record added or changed since the date."""
    site = "https://oaipmh.arxiv.org/oai?verb=ListRecords&"
    ns = "{http://arxiv.org/OAI/arXiv/}"
    url: str | None = f"{site}metadataPrefix=arXiv&from={since}"
    if until:
        url = f"{url}&until={until}"
    while url:
        tree = ElementTree.fromstring(web.get(url))
        for item in tree.iter(f"{ns}arXiv"):
            get = {child.tag.removeprefix(ns): _text(child.text) for child in item}
            authors = (
                " ".join(
                    _text(a.findtext(ns + part)) for part in ("forenames", "keyname")
                )
                for a in item.iter(f"{ns}author")
            )
            yield Record(
                get["id"],
                {
                    "title": get["title"],
                    "authors": ", ".join(name.strip() for name in authors),
                    "journal": get.get("journal-ref", ""),
                    "year": get["created"][:4],
                },
                doi(get.get("doi", "")),
                get["created"],
            )
        token = tree.findtext(
            ".//{http://www.openarchives.org/OAI/2.0/}resumptionToken"
        )
        url = f"{site}resumptionToken={quote(token)}" if token else None


def crossref(
    web: Web,
    since: date,
    left: list[Record],
    until: date | None = None,
    named_since: date | None = None,
) -> Iterator[Record]:
    """Articles registered since the date in every journal the arXiv authors name a DOI from.

    Taking whole journals puts each match among its natural neighbours. ``until`` also keeps
    out what was changed later, and ``named_since`` lets the named articles be older.
    """
    fields = "DOI,title,subtitle,author,container-title,published,created,ISSN"
    api = f"https://api.crossref.org/works?rows=1000&select={fields}&filter="
    end = f",until-created-date:{until},until-update-date:{until}" if until else ""
    found: dict[str, dict[str, Any]] = {}

    def ask(start: date, name: str, values: Iterable[str]) -> None:
        created = f"from-created-date:{start}{end}"
        query = ",".join([created, *(f"{name}:{quote(v, safe='/')}" for v in values)])
        cursor = "*"
        while True:
            url = f"{api}{query}&cursor={quote(cursor)}"
            message = json.loads(web.get(url))["message"]
            found.update((item["DOI"].lower(), item) for item in message["items"])
            if len(message["items"]) < 1000:
                return
            cursor = message["next-cursor"]

    named = sorted({r.shared_id for r in left if r.shared_id})
    for at in range(0, len(named), 60):
        ask(named_since or since, "doi", named[at : at + 60])
    journals = sorted(
        {issn for item in found.values() for issn in item.get("ISSN", [])}
    )
    for at in range(0, len(journals), 40):
        ask(since, "issn", journals[at : at + 40])
    for identifier, item in found.items():
        if not item.get("title"):
            continue
        authors = (
            a.get("name") or f"{a.get('given', '')} {a.get('family', '')}".strip()
            for a in item.get("author", [])
        )
        year = (item.get("published") or item["created"])["date-parts"][0][0]
        yield Record(
            identifier,
            {
                "title": _text(
                    ": ".join([*item["title"][:1], *item.get("subtitle", [])[:1]])
                ),
                "authors": _text(", ".join(authors)),
                "journal": _text(next(iter(item.get("container-title", [])), "")),
                "year": str(year or ""),
            },
            identifier,
            item["created"]["date-time"][:10],
        )


@dataclass(frozen=True, slots=True)
class Domain:
    sources: tuple[Source, Source]
    left: Callable[[Web, date], Iterable[Record]]
    right: Callable[[Web, date, list[Record]], Iterable[Record]]


OGL = "Open Government Licence v3.0"
DOMAINS = {
    "products": Domain(
        (
            Source(
                "Open Food Facts daily changes",
                "ODbL 1.0; attribution, and share-alike if the data is passed on",
                "https://world.openfoodfacts.org/data",
            ),
            Source(
                "USDA FoodData Central, branded foods",
                "CC0 1.0",
                "https://fdc.nal.usda.gov/api-guide/",
            ),
        ),
        open_food_facts,
        food_data_central,
    ),
    "companies": Domain(
        (
            Source(
                "Find a Tender contract awards",
                OGL,
                "https://www.find-tender.service.gov.uk/Home/TermsAndConditions",
            ),
            Source(
                "Companies House company data product",
                "no rules imposed on use of the register; Crown copyright pages under "
                + OGL,
                "https://www.gov.uk/guidance/companies-house-data-products",
            ),
        ),
        find_a_tender,
        companies_house,
    ),
    "papers": Domain(
        (
            Source(
                "arXiv metadata", "CC0 1.0", "https://info.arxiv.org/help/api/tou.html"
            ),
            Source(
                "Crossref metadata, without abstracts",
                "facts, usable for any purpose; abstracts may be copyright and are not taken",
                "https://www.crossref.org/documentation/retrieve-metadata/rest-api/",
            ),
        ),
        arxiv,
        crossref,
    ),
}
