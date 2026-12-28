# SPDX-License-Identifier: MIT
"""Readers for the official sanctions lists, from files already on disk.

Nothing here opens a connection: the operator downloads the files, and a file that is not
the list it is read as is refused (ADR-0013).
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from xml.etree import ElementTree
from xml.etree.ElementTree import Element

from joinless.engine.sanctions.countries import country_code
from joinless.engine.sanctions.parties import (
    Birth,
    Kind,
    ListedName,
    ListedParty,
    clean_identifier,
    parse_birth,
)

_OFAC_KINDS = {
    "individual": Kind.PERSON,
    "entity": Kind.ORGANISATION,
    "vessel": Kind.VESSEL,
}
_EU_KINDS = {"person": Kind.PERSON, "enterprise": Kind.ORGANISATION}
_UK_KINDS = {
    "Individual": Kind.PERSON,
    "Entity": Kind.ORGANISATION,
    "Ship": Kind.VESSEL,
}
# OFAC files facts that are not identifiers under the same heading as passports.
_NOT_AN_IDENTIFIER = re.compile(
    r"risk|gender|date|information|website|type|year|e-?mail|model|operator|flag|"
    r"prohibited|determination|phone|gazette|owner",
    re.IGNORECASE,
)
# The Russian KPP says where a company pays tax, so many unrelated companies share one.
_TAX_OFFICE = re.compile(r"\d{4}01\d{3}")
# Words holding a digit, for the fields that mix numbers with prose.
_CODE_RUN = re.compile(r"[^\W_]*\d[^\W_]*(?:-[^\W_]+)*")
_OFAC_LATIN_SCRIPT = "215"


def read_ofac(path: Path, advanced: Path | None = None) -> list[ListedParty]:
    """OFAC's SDN.XML or CONSOLIDATED.XML.

    Those files hold Latin spellings only. ``advanced`` is SDN_ADVANCED.XML, from which the
    names in their own script are added.
    """
    native = _native_names(advanced) if advanced else {}
    return _some(path, (_ofac_party(entry, native) for entry in _root(path, "sdnList")))


def _ofac_party(entry: Element, native: dict[str, list[str]]) -> ListedParty | None:
    kind = entry.findtext("sdnType")
    if kind is None:
        return None
    uid = entry.findtext("uid", "")
    names = [_joined(entry, "firstName", "lastName")]
    weak = [False]
    for aka in entry.iterfind("akaList/aka"):
        names.append(_joined(aka, "firstName", "lastName"))
        weak.append(aka.findtext("category") == "weak")
    for name in native.get(uid, []):
        names.append(name)
        weak.append(False)
    places = [
        *_texts(entry, "nationalityList/nationality/country"),
        *_texts(entry, "citizenshipList/citizenship/country"),
        *_texts(entry, "addressList/address/country"),
        *_texts(entry, "vesselInfo/vesselFlag"),
        *(
            text.split(",")[-1]
            for text in _texts(entry, "placeOfBirthList/*/placeOfBirth")
        ),
    ]
    return _party(
        "OFAC",
        uid,
        _OFAC_KINDS.get(kind.lower(), Kind.UNKNOWN),
        zip(names, weak, strict=True),
        births=_texts(entry, "dateOfBirthList/dateOfBirthItem/dateOfBirth"),
        places=places,
        identifiers=[
            number.findtext("idNumber", "")
            for number in entry.iterfind("idList/id")
            if not _NOT_AN_IDENTIFIER.search(number.findtext("idType", ""))
        ],
    )


def _native_names(path: Path) -> dict[str, list[str]]:
    """Names not in Latin letters, by party. Streamed: the file is over 100 MB."""
    found: dict[str, list[str]] = {}
    for _, element in ElementTree.iterparse(path):
        tag = element.tag.rpartition("}")[2]
        if tag == "DocumentedName":
            parts = [
                part for part in element.iter() if part.tag.endswith("}NamePartValue")
            ]
            if any(part.get("ScriptID") != _OFAC_LATIN_SCRIPT for part in parts):
                text = " ".join(part.text or "" for part in parts)
                found.setdefault(element.get("FixedRef", ""), []).append(text)
        if tag in {"DistinctParty", "Location", "IDRegDocument", "SanctionsEntry"}:
            element.clear()
    if not found:
        raise ValueError(
            f"{path}: no names in their own script; is this SDN_ADVANCED.XML?"
        )
    return found


def read_ofac_csv(sdn: Path, alt: Path, add: Path) -> list[ListedParty]:
    """OFAC's three CSV files. Births and numbers are recovered from the remarks column."""
    aliases: dict[str, list[tuple[str, bool]]] = {}
    for row in _csv_rows(alt, 5):
        aliases.setdefault(row[0], []).append((row[3], False))
    places: dict[str, list[str]] = {}
    for row in _csv_rows(add, 6):
        places.setdefault(row[0], []).append(row[4])

    def parties() -> Iterator[ListedParty]:
        for row in _csv_rows(sdn, 12):
            uid, name, kind, flag, remarks = row[0], row[1], row[2], row[9], row[11]
            facts = [fact.strip().removeprefix("alt. ") for fact in remarks.split(";")]
            weak = re.findall(r"a\.k\.a\. '([^']+)'", remarks)
            yield _party(
                "OFAC",
                uid,
                _OFAC_KINDS.get(kind, Kind.UNKNOWN if kind else Kind.ORGANISATION),
                [
                    (name, False),
                    *aliases.get(uid, []),
                    *((text, True) for text in weak),
                ],
                births=[fact[4:] for fact in facts if fact.startswith("DOB ")],
                places=[
                    *places.get(uid, []),
                    flag,
                    *(
                        fact.split(" ", 1)[1]
                        for fact in facts
                        if fact.startswith(("nationality ", "citizen "))
                    ),
                    *(fact.split(",")[-1] for fact in facts if fact.startswith("POB ")),
                ],
                identifiers=[
                    run
                    for fact in facts
                    if not _NOT_AN_IDENTIFIER.search(fact)
                    and not fact.startswith(("DOB", "POB"))
                    for run in _CODE_RUN.findall(fact)
                ],
            )

    return _some(sdn, parties())


def _csv_rows(path: Path, columns: int) -> Iterator[list[str]]:
    with path.open(encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.reader(handle):
            if row == ["\x1a"]:  # the end-of-file mark OFAC still writes
                continue
            if len(row) != columns:
                raise ValueError(
                    f"{path}: a row has {len(row)} columns, expected {columns}"
                )
            yield ["" if cell.strip() == "-0-" else cell.strip() for cell in row]


def read_un(path: Path) -> list[ListedParty]:
    """The UN Security Council consolidated list."""
    root = _root(path, "CONSOLIDATED_LIST")
    people = (_un_party(entry, Kind.PERSON) for entry in root.iterfind("INDIVIDUALS/*"))
    others = (
        _un_party(entry, Kind.ORGANISATION) for entry in root.iterfind("ENTITIES/*")
    )
    return _some(path, (*people, *others))


def _un_party(entry: Element, kind: Kind) -> ListedParty | None:
    prefix = entry.tag
    parts = ("FIRST_NAME", "SECOND_NAME", "THIRD_NAME", "FOURTH_NAME")
    names = [(_joined(entry, *parts), False)]
    names += [(text, False) for text in _texts(entry, "NAME_ORIGINAL_SCRIPT")]
    names += [
        (text, alias.findtext("QUALITY") == "Low")
        for alias in entry.iterfind(f"{prefix}_ALIAS")
        for text in alias.findtext("ALIAS_NAME", "").split(";")
    ]
    births = []
    for item in entry.iterfind("INDIVIDUAL_DATE_OF_BIRTH"):
        about = "circa " if item.findtext("TYPE_OF_DATE") == "APPROXIMATELY" else ""
        births.append(about + _joined(item, "DATE", "YEAR", "FROM_YEAR", "TO_YEAR"))
    reference = entry.findtext("REFERENCE_NUMBER", "").strip()
    return _party(
        "UN",
        reference,
        kind,
        names,
        births=births,
        places=[
            *_texts(entry, "NATIONALITY/VALUE"),
            *_texts(entry, f"{prefix}_ADDRESS/COUNTRY"),
            *_texts(entry, "INDIVIDUAL_PLACE_OF_BIRTH/COUNTRY"),
        ],
        identifiers=_texts(entry, "INDIVIDUAL_DOCUMENT/NUMBER"),
        un_reference=reference,
    )


def read_eu(path: Path) -> list[ListedParty]:
    """The EU consolidated financial sanctions list, format 1.1."""
    return _some(path, (_eu_party(entry) for entry in _root(path, "export")))


def _eu_party(entry: Element) -> ListedParty | None:
    subject = entry.find("subjectType")
    if subject is None:
        return None
    return _party(
        "EU",
        entry.get("euReferenceNumber", ""),
        _EU_KINDS.get(subject.get("code", ""), Kind.UNKNOWN),
        [
            (
                alias.get("wholeName", ""),
                "low quality" in alias.findtext("remark", "").lower(),
            )
            for alias in entry.iterfind("nameAlias")
        ],
        births=[
            f"{'circa ' if birth.get('circa') == 'true' else ''}{birth.get('birthdate', '')} "
            f"{birth.get('year', '')} {birth.get('yearRangeFrom', '')} "
            f"{birth.get('yearRangeTo', '')}"
            for birth in entry.iterfind("birthdate")
            if birth.get("calendarType") == "GREGORIAN"
        ],
        places=[
            place.get("countryIso2Code", "")
            for place in entry
            if place.tag in {"citizenship", "address", "birthdate"}
        ],
        identifiers=[
            document.get("number", "") for document in entry.iterfind("identification")
        ],
        un_reference=entry.get("unitedNationId", ""),
    )


def read_uk(path: Path) -> list[ListedParty]:
    """The UK Sanctions List, which replaced OFSI's consolidated list in January 2026."""
    return _some(path, (_uk_party(entry) for entry in _root(path, "Designations")))


def _uk_party(entry: Element) -> ListedParty | None:
    kind = entry.findtext("IndividualEntityShip")
    if kind is None:
        return None
    # The main name can appear anywhere in the list of names.
    names = sorted(
        entry.iterfind("Names/Name"),
        key=lambda name: name.findtext("NameType", "").lower() != "primary name",
    )
    parts = ("Name1", "Name2", "Name3", "Name4", "Name5", "Name6")
    detail = "IndividualDetails/Individual"
    return _party(
        "UK",
        entry.findtext("UniqueID", ""),
        _UK_KINDS.get(kind, Kind.UNKNOWN),
        [
            *(
                (
                    _joined(name, *parts),
                    name.findtext("AliasStrength", "").startswith("Low"),
                )
                for name in names
            ),
            *((text, False) for text in _texts(entry, ".//NameNonLatinScript")),
        ],
        births=_texts(entry, f"{detail}/DOBs/DOB"),
        places=[
            *_texts(entry, f"{detail}/Nationalities/Nationality"),
            *_texts(entry, "Addresses/Address/AddressCountry"),
            *_texts(entry, f"{detail}/BirthDetails/Location/CountryOfBirth"),
            *_texts(entry, ".//CurrentBelievedFlagOfShip"),
        ],
        identifiers=[
            run
            for tag in (
                "PassportNumber",
                "NationalIdentifierNumber",
                "BusinessRegistrationNumber",
                "IMONumber",
            )
            for text in _texts(entry, f".//{tag}")
            for run in ([text] if len(text) <= 20 else _CODE_RUN.findall(text))
        ],
        un_reference=entry.findtext("UNReferenceNumber", "").strip(),
    )


def _root(path: Path, expected: str) -> Element:
    """The file's root element, with namespaces dropped so that paths stay readable."""
    root = ElementTree.parse(path).getroot()
    for element in root.iter():
        element.tag = element.tag.rpartition("}")[2]
    if root.tag != expected:
        raise ValueError(f"{path}: expected a <{expected}> file, found <{root.tag}>")
    return root


def _some(path: Path, parties: Iterable[ListedParty | None]) -> list[ListedParty]:
    """Refuse an empty result: screening against nothing clears everybody."""
    found = [party for party in parties if party is not None]
    if not found:
        raise ValueError(f"{path}: holds no listed parties")
    return found


def _party(
    source: str,
    party_id: str,
    kind: Kind,
    names: Iterable[tuple[str, bool]],
    *,
    births: Iterable[str],
    places: Iterable[str],
    identifiers: Iterable[str],
    un_reference: str = "",
) -> ListedParty:
    spellings: dict[str, bool] = {}
    for text, weak in names:
        if text := " ".join(text.split()):
            spellings.setdefault(text, weak)
    if not spellings:
        raise ValueError(f"{source} entry {party_id!r} has no name")
    dates: list[Birth] = [birth for text in births if (birth := parse_birth(text))]
    codes = [
        code
        for text in identifiers
        if len(code := clean_identifier(text)) >= 5 and not _TAX_OFFICE.fullmatch(code)
    ]
    return ListedParty(
        source=source,
        id=party_id,
        kind=kind,
        names=tuple(ListedName(text, weak) for text, weak in spellings.items()),
        births=tuple(dict.fromkeys(dates)),
        countries=tuple(dict.fromkeys(filter(None, map(country_code, places)))),
        identifiers=tuple(dict.fromkeys(codes)),
        un_reference=un_reference,
    )


def _texts(entry: Element, path: str) -> list[str]:
    return [element.text.strip() for element in entry.iterfind(path) if element.text]


def _joined(entry: Element, *tags: str) -> str:
    return " ".join(text for tag in tags if (text := entry.findtext(tag, "").strip()))
