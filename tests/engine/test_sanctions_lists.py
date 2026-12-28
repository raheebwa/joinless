# SPDX-License-Identifier: MIT
"""The list readers: every party, name, birth, country and number, or a refusal.

Every party here is invented (ADR-0004); only the file layouts are real.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from joinless.engine.sanctions import (
    Birth,
    Kind,
    ListedName,
    ListedParty,
    read_eu,
    read_ofac,
    read_ofac_csv,
    read_uk,
    read_un,
)
from joinless.engine.sanctions.countries import country_code, country_name
from joinless.engine.sanctions.parties import identifier_codes, parse_birth

OFAC = """<?xml version="1.0"?>
<sdnList xmlns="https://example.test/XML">
  <publshInformation><Record_Count>4</Record_Count></publshInformation>
  <sdnEntry>
    <uid>1</uid><firstName>Orvel</firstName><lastName>TANZIMOV</lastName>
    <sdnType>Individual</sdnType>
    <idList>
      <id><idType>Passport</idType><idNumber>AB 123-4567</idNumber></id>
      <id><idType>Gender</idType><idNumber>Male</idNumber></id>
      <id><idType>Tax ID No.</idType><idNumber>12</idNumber></id>
    </idList>
    <akaList>
      <aka><category>strong</category><firstName>Orwel</firstName><lastName>TANZIMOFF</lastName></aka>
      <aka><category>weak</category><lastName>THE BAKER</lastName></aka>
      <aka><category>strong</category><firstName>Orvel</firstName><lastName>TANZIMOV</lastName></aka>
    </akaList>
    <nationalityList><nationality><country>Russia</country></nationality></nationalityList>
    <addressList>
      <address><country>Iran</country></address><address><country>Region: Nowhere</country></address>
    </addressList>
    <dateOfBirthList><dateOfBirthItem><dateOfBirth>10 Dec 1948</dateOfBirth></dateOfBirthItem></dateOfBirthList>
    <placeOfBirthList><placeOfBirthItem><placeOfBirth>Minsk, Belarus</placeOfBirth></placeOfBirthItem></placeOfBirthList>
  </sdnEntry>
  <sdnEntry><uid>2</uid><lastName>VELTRO ZINC LLC</lastName><sdnType>Entity</sdnType></sdnEntry>
  <sdnEntry>
    <uid>3</uid><lastName>QUILLON STAR</lastName><sdnType>Vessel</sdnType>
    <idList><id><idType>Vessel Registration Identification</idType><idNumber>IMO 1234567</idNumber></id></idList>
    <vesselInfo><vesselFlag>Panama</vesselFlag></vesselInfo>
  </sdnEntry>
  <sdnEntry><uid>4</uid><lastName>ZZ-ABC</lastName><sdnType>Aircraft</sdnType></sdnEntry>
</sdnList>
"""

ADVANCED = """<?xml version="1.0"?>
<Sanctions xmlns="https://example.test/ADVANCED_XML">
  <Locations><Location ID="9"/></Locations>
  <DistinctParties>
    <DistinctParty FixedRef="1">
      <DocumentedName FixedRef="1"><DocumentedNamePart>
        <NamePartValue ScriptID="215">TANZIMOV</NamePartValue>
      </DocumentedNamePart></DocumentedName>
      <DocumentedName FixedRef="1">
        <DocumentedNamePart><NamePartValue ScriptID="220">Танзимов</NamePartValue></DocumentedNamePart>
        <DocumentedNamePart><NamePartValue ScriptID="220">Орвел</NamePartValue></DocumentedNamePart>
      </DocumentedName>
    </DistinctParty>
  </DistinctParties>
</Sanctions>
"""


def write(folder: Path, name: str, text: str) -> Path:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def test_ofac_xml_gives_every_fact_a_screening_needs(tmp_path: Path) -> None:
    person, company, ship, aircraft = read_ofac(write(tmp_path, "sdn.xml", OFAC))

    assert person == ListedParty(
        source="OFAC",
        id="1",
        kind=Kind.PERSON,
        names=(
            ListedName("Orvel TANZIMOV"),
            ListedName("Orwel TANZIMOFF"),
            ListedName("THE BAKER", weak=True),
        ),
        births=(Birth(1948, 1948, 12, 10),),
        countries=("RU", "IR", "BY"),
        identifiers=("AB1234567",),
    )
    assert (company.kind, company.names) == (
        Kind.ORGANISATION,
        (ListedName("VELTRO ZINC LLC"),),
    )
    assert (ship.kind, ship.countries, ship.identifiers) == (
        Kind.VESSEL,
        ("PA",),
        ("1234567",),
    )
    assert aircraft.kind is Kind.UNKNOWN


def test_ofac_names_in_their_own_script_come_from_the_advanced_file(
    tmp_path: Path,
) -> None:
    advanced = write(tmp_path, "advanced.xml", ADVANCED)
    person = read_ofac(write(tmp_path, "sdn.xml", OFAC), advanced)[0]
    assert person.names[-1] == ListedName("Танзимов Орвел")


def test_an_advanced_file_without_native_names_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"SDN_ADVANCED\.XML"):
        read_ofac(write(tmp_path, "sdn.xml", OFAC), write(tmp_path, "wrong.xml", OFAC))


def test_ofac_csv_recovers_births_and_numbers_from_the_remarks(tmp_path: Path) -> None:
    sdn = write(
        tmp_path,
        "sdn.csv",
        '1,"TANZIMOV, Orvel","individual","X",-0- ,-0- ,-0- ,-0- ,-0- ,-0- ,-0- ,'
        '"DOB 10 Dec 1948; alt. DOB 1950; POB Minsk, Belarus; nationality Russia; Gender Male; '
        "Passport AB1234567 (Iran); a.k.a. 'THE BAKER'; Secondary sanctions risk: 13224.\"\n"
        '2,"VELTRO ZINC LLC",-0- ,"X",-0- ,-0- ,-0- ,-0- ,-0- ,-0- ,-0- ,-0- \n'
        '3,"QUILLON STAR","vessel","X",-0- ,"CALL",-0- ,-0- ,-0- ,"Panama",-0- ,'
        '"Vessel Registration Identification IMO 1234567."\n'
        '4,"ZZ-ABC","aircraft","X",-0- ,-0- ,-0- ,-0- ,-0- ,-0- ,-0- ,-0- \n'
        "\x1a\n",
    )
    alt = write(tmp_path, "alt.csv", '1,7,"aka","TANZIMOFF, Orwel",-0- \n')
    add = write(tmp_path, "add.csv", '2,8,"1 Invented Way","Nowhere","Cyprus",-0- \n')

    person, company, ship, aircraft = read_ofac_csv(sdn, alt, add)

    assert [name.text for name in person.names] == [
        "TANZIMOV, Orvel",
        "TANZIMOFF, Orwel",
        "THE BAKER",
    ]
    assert person.births == (Birth(1948, 1948, 12, 10), Birth(1950, 1950))
    assert person.countries == ("RU", "BY")
    assert "AB1234567" in person.identifiers
    assert (company.kind, company.countries) == (Kind.ORGANISATION, ("CY",))
    assert (ship.kind, ship.countries) == (Kind.VESSEL, ("PA",))
    assert "1234567" in ship.identifiers
    assert aircraft.kind is Kind.UNKNOWN


def test_a_csv_file_with_the_wrong_columns_is_refused(tmp_path: Path) -> None:
    short = write(tmp_path, "alt.csv", "1,2,3\n")
    with pytest.raises(ValueError, match="3 columns, expected 5"):
        read_ofac_csv(short, short, short)


def test_the_un_list_gives_people_and_entities(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "un.xml",
        """<CONSOLIDATED_LIST>
  <INDIVIDUALS><INDIVIDUAL>
    <FIRST_NAME>Orvel</FIRST_NAME><SECOND_NAME>Tanzimov</SECOND_NAME>
    <REFERENCE_NUMBER>ZZi.001</REFERENCE_NUMBER>
    <NAME_ORIGINAL_SCRIPT>Орвел Танзимов</NAME_ORIGINAL_SCRIPT>
    <NATIONALITY><VALUE>Iran (Islamic Republic of)</VALUE></NATIONALITY>
    <INDIVIDUAL_ALIAS><QUALITY>Low</QUALITY><ALIAS_NAME>Baker; Miller</ALIAS_NAME></INDIVIDUAL_ALIAS>
    <INDIVIDUAL_ALIAS><QUALITY/><ALIAS_NAME/></INDIVIDUAL_ALIAS>
    <INDIVIDUAL_ADDRESS><COUNTRY>Yemen</COUNTRY></INDIVIDUAL_ADDRESS>
    <INDIVIDUAL_DATE_OF_BIRTH><TYPE_OF_DATE>EXACT</TYPE_OF_DATE><DATE>1973-08-20</DATE></INDIVIDUAL_DATE_OF_BIRTH>
    <INDIVIDUAL_DATE_OF_BIRTH><TYPE_OF_DATE>APPROXIMATELY</TYPE_OF_DATE><YEAR>1970</YEAR></INDIVIDUAL_DATE_OF_BIRTH>
    <INDIVIDUAL_DATE_OF_BIRTH><TYPE_OF_DATE>BETWEEN</TYPE_OF_DATE><FROM_YEAR>1960</FROM_YEAR><TO_YEAR>1965</TO_YEAR></INDIVIDUAL_DATE_OF_BIRTH>
    <INDIVIDUAL_DOCUMENT><NUMBER>OB 0243318</NUMBER></INDIVIDUAL_DOCUMENT>
  </INDIVIDUAL></INDIVIDUALS>
  <ENTITIES><ENTITY>
    <FIRST_NAME>VELTRO ZINC</FIRST_NAME><REFERENCE_NUMBER>ZZe.001</REFERENCE_NUMBER>
    <ENTITY_ALIAS><QUALITY>a.k.a.</QUALITY><ALIAS_NAME>Veltro Metals</ALIAS_NAME></ENTITY_ALIAS>
    <ENTITY_ADDRESS><COUNTRY>Cyprus</COUNTRY></ENTITY_ADDRESS>
  </ENTITY></ENTITIES>
</CONSOLIDATED_LIST>""",
    )
    person, entity = read_un(path)

    assert person.names == (
        ListedName("Orvel Tanzimov"),
        ListedName("Орвел Танзимов"),
        ListedName("Baker", weak=True),
        ListedName("Miller", weak=True),
    )
    assert person.births == (
        Birth(1973, 1973, 8, 20),
        Birth(1969, 1971),
        Birth(1960, 1965),
    )
    assert (person.countries, person.identifiers) == (("IR", "YE"), ("OB0243318",))
    assert (person.id, person.un_reference) == ("ZZi.001", "ZZi.001")
    assert (entity.kind, entity.countries) == (Kind.ORGANISATION, ("CY",))
    assert entity.names[1] == ListedName("Veltro Metals")


def test_the_eu_list_gives_every_fact(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "eu.xml",
        """<export xmlns="http://example.test/export">
  <notice/>
  <sanctionEntity euReferenceNumber="EU.1.2"><nameAlias wholeName="Veltro Zinc"/>
    <identification number="770401001"><remark>KPP</remark></identification>
    <identification number="7704734000"><remark>INN, see KPP</remark></identification>
  </sanctionEntity>
  <sanctionEntity euReferenceNumber="EU.1.1" unitedNationId="ZZi.001">
    <subjectType code="person"/>
    <nameAlias wholeName="Orvel Tanzimov"/>
    <nameAlias wholeName="Baker"><remark>Low quality alias</remark></nameAlias>
    <citizenship countryIso2Code="RU"/><address countryIso2Code="00"/>
    <birthdate calendarType="GREGORIAN" circa="false" birthdate="1973-08-20" year="1973" countryIso2Code="BY"/>
    <birthdate calendarType="GREGORIAN" circa="true" year="1970" countryIso2Code="00"/>
    <birthdate calendarType="ISLAMIC" circa="false" year="1350" countryIso2Code="00"/>
    <identification number="111122223333"/><identification number="770401001"/>
  </sanctionEntity>
</export>""",
    )
    company, party = read_eu(path)
    assert company.kind is Kind.UNKNOWN
    assert company.identifiers == ("7704734000",)
    assert party == ListedParty(
        source="EU",
        id="EU.1.1",
        kind=Kind.PERSON,
        names=(ListedName("Orvel Tanzimov"), ListedName("Baker", weak=True)),
        births=(Birth(1973, 1973, 8, 20), Birth(1969, 1971)),
        countries=("RU", "BY"),
        identifiers=("111122223333", "770401001"),
        un_reference="ZZi.001",
    )


def test_the_uk_list_puts_the_primary_name_first(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "uk.xml",
        """<Designations><DateGenerated>01/01/2000</DateGenerated>
  <Designation><UniqueID>ZZZ0001</UniqueID><UNReferenceNumber>ZZi.001</UNReferenceNumber>
    <Names>
      <Name><Name6>Baker</Name6><NameType>Alias</NameType><AliasStrength>Low quality a.k.a</AliasStrength></Name>
      <Name><Name1>Orvel</Name1><Name6>TANZIMOV</Name6><NameType>Primary Name</NameType></Name>
    </Names>
    <NonLatinNames><NonLatinName><NameNonLatinScript>Орвел Танзимов</NameNonLatinScript></NonLatinName></NonLatinNames>
    <IndividualEntityShip>Individual</IndividualEntityShip>
    <Addresses><Address><AddressCountry>Iran</AddressCountry></Address></Addresses>
    <IndividualDetails><Individual>
      <DOBs><DOB>dd/mm/1963</DOB><DOB>10/12/1948</DOB></DOBs>
      <PassportDetails><Passport><PassportNumber>AB 1234567</PassportNumber></Passport></PassportDetails>
      <Nationalities><Nationality>Russia</Nationality></Nationalities>
    </Individual></IndividualDetails>
  </Designation>
  <Designation><UniqueID>ZZZ0002</UniqueID>
    <Names><Name><Name6>VELTRO ZINC</Name6><NameType>Primary name</NameType></Name></Names>
    <IndividualEntityShip>Entity</IndividualEntityShip>
    <EntityDetails><BusinessRegistrationNumber>tax: 190950894 (Belarus), 7704734000/112233</BusinessRegistrationNumber></EntityDetails>
  </Designation>
  <Designation><UniqueID>ZZZ0003</UniqueID>
    <Names><Name><Name6>QUILLON STAR</Name6><NameType>Primary Name</NameType></Name></Names>
    <IndividualEntityShip>Ship</IndividualEntityShip>
    <ShipDetails><IMONumber>IMO1234567</IMONumber><CurrentBelievedFlagOfShip>Panama</CurrentBelievedFlagOfShip></ShipDetails>
  </Designation>
</Designations>""",
    )
    person, company, ship = read_uk(path)

    assert person.names == (
        ListedName("Orvel TANZIMOV"),
        ListedName("Baker", weak=True),
        ListedName("Орвел Танзимов"),
    )
    assert person.births == (Birth(1963, 1963), Birth(1948, 1948, 12, 10))
    assert (person.countries, person.identifiers) == (("RU", "IR"), ("AB1234567",))
    assert person.un_reference == "ZZi.001"
    assert set(company.identifiers) >= {"190950894", "7704734000", "112233"}
    assert (ship.kind, ship.countries, ship.identifiers) == (
        Kind.VESSEL,
        ("PA",),
        ("1234567",),
    )


def test_a_file_that_is_another_list_is_refused(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError, match="expected a <Designations> file, found <sdnList>"
    ):
        read_uk(write(tmp_path, "sdn.xml", OFAC))


def test_a_list_that_holds_nobody_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no listed parties"):
        read_uk(write(tmp_path, "uk.xml", "<Designations/>"))


def test_an_entry_without_a_name_is_refused(tmp_path: Path) -> None:
    text = (
        "<sdnList><sdnEntry><uid>7</uid><sdnType>Entity</sdnType></sdnEntry></sdnList>"
    )
    with pytest.raises(ValueError, match="'7' has no name"):
        read_ofac(write(tmp_path, "sdn.xml", text))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1973-08-20", Birth(1973, 1973, 8, 20)),
        ("20 August 1973", Birth(1973, 1973, 8, 20)),
        ("20/08/1973", Birth(1973, 1973, 8, 20)),
        ("08/20/1973", Birth(1973, 1973, 8, 20)),
        ("01 Jan 1973", Birth(1973, 1973)),
        ("99/99/1973", Birth(1973, 1973)),
        ("12 Foo 1973", Birth(1973, 1973)),
        ("circa 1973", Birth(1972, 1974)),
        ("1970 to 1973", Birth(1970, 1973)),
        ("unknown", None),
    ],
)
def test_births_are_read_in_every_format_the_lists_use(
    text: str, expected: Birth | None
) -> None:
    assert parse_birth(text) == expected


def test_a_birth_is_written_as_precisely_as_it_is_known() -> None:
    written = [
        str(Birth(1973, 1973, 8, 20)),
        str(Birth(1973, 1973)),
        str(Birth(1970, 1973)),
    ]
    assert written == ["1973-08-20", "1973", "1970-1973"]


@pytest.mark.parametrize("text", ["IR", "irn", "Iran", "IRAN (ISLAMIC REPUBLIC OF)"])
def test_one_country_has_one_code_however_it_is_written(text: str) -> None:
    assert country_code(text) == "IR"
    assert country_name("IR") == "Iran"


def test_an_unknown_country_has_no_code() -> None:
    assert country_code("Atlantis") == ""


@pytest.mark.parametrize(
    ("text", "codes"),
    [
        ("AB 123-4567", ("AB1234567",)),
        ("12345-6789012-3", ("1234567890123",)),
        ("123401567", ("123401567",)),  # a passport may be shaped like a tax office
        ("Nowhere diplomatic passport no. D00000898", ("D00000898",)),
        ("travel document (\u201cFoo\u201d) A 0139243", ("0139243", "A0139243")),
        ("INN: 9731115927", ("9731115927",)),
        ("TIN 9731115927", ("9731115927",)),
        ("OGRN 1027700035769\nINN 7708004767", ("1027700035769", "7708004767")),
        ("INN 4706036197; KPP: 470601001", ("4706036197",)),
        ("7704734000/ 770301001", ("7704734000",)),
        ("PPC \u2013 784101001", ()),
        ("\u041a\u041f\u041f 784101001", ()),
        (
            "0308791  1099181  1505678",
            ("0308791", "1099181", "1505678", "030879110991811505678"),
        ),
        ("C668668(E)", ("C668668", "C668668E")),
        ("ABCDKPPY", ("ABCDKPPY",)),
        ("\u0410\u0412 1234567", ("AB1234567",)),
        ("\u0661\u0662\u0663\u0664\u0665\u0666", ("123456",)),
        ("IMO 1234567", ("1234567",)),
        ("12", ()),
        ("N/A", ()),
    ],
)
def test_a_number_is_found_however_the_list_words_it(
    text: str, codes: tuple[str, ...]
) -> None:
    found = identifier_codes(text)
    whole = "".join(char for char in text.upper() if char.isalnum())
    assert set(codes) <= set(found)
    assert set(found) - set(codes) <= {whole, *("INN4706036197KPP",)}


def test_a_field_is_also_kept_whole() -> None:
    assert identifier_codes("QUIL188401") == ("QUIL188401",)
    assert "QUIL188401" in identifier_codes("QUIL 188401")


def test_an_entry_that_does_not_say_what_it_is_is_still_listed(tmp_path: Path) -> None:
    ofac = (
        "<sdnList><sdnEntry><uid>7</uid><lastName>Zelqa</lastName></sdnEntry></sdnList>"
    )
    (party,) = read_ofac(write(tmp_path, "sdn.xml", ofac))
    assert (party.id, party.kind) == ("7", Kind.UNKNOWN)
    uk = (
        "<Designations><Designation><Names><Name><Name6>Zelqa</Name6></Name></Names>"
        "</Designation></Designations>"
    )
    (party,) = read_uk(write(tmp_path, "uk.xml", uk))
    assert party.kind is Kind.UNKNOWN
