# SPDX-License-Identifier: MIT
"""Country names as the sanctions lists and payment files write them, to one code.

Each line is ISO alpha-2, alpha-3, then the spellings seen. Places without an ISO code
(Crimea, Donetsk) are absent on purpose: which country they count as is not ours to say.
"""

from __future__ import annotations

import re
import unicodedata

_TABLE = """
AE ARE United Arab Emirates|UAE
AF AFG Afghanistan
AL ALB Albania
AM ARM Armenia
AO AGO Angola
AR ARG Argentina
AT AUT Austria
AU AUS Australia
AZ AZE Azerbaijan
BA BIH Bosnia and Herzegovina|Bosnia
BB BRB Barbados
BD BGD Bangladesh
BE BEL Belgium
BF BFA Burkina Faso
BG BGR Bulgaria
BH BHR Bahrain
BI BDI Burundi
BJ BEN Benin
BM BMU Bermuda
BN BRN Brunei|Brunei Darussalam
BO BOL Bolivia|Bolivia Plurinational State of
BR BRA Brazil
BS BHS Bahamas|The Bahamas|Bahamas The
BW BWA Botswana
BY BLR Belarus|Republic of Belarus
BZ BLZ Belize
CA CAN Canada
CD COD Democratic Republic of the Congo|Congo Democratic Republic of the|DR Congo|DRC
CF CAF Central African Republic
CG COG Congo|Republic of the Congo|Congo Republic of the
CH CHE Switzerland
CI CIV Cote d'Ivoire|Ivory Coast
CK COK Cook Islands
CL CHL Chile
CM CMR Cameroon
CN CHN China|People's Republic of China|PRC
CO COL Colombia
CR CRI Costa Rica
CU CUB Cuba
CV CPV Cape Verde|Cabo Verde
CW CUW Curacao
CY CYP Cyprus
CZ CZE Czech Republic|Czechia
DE DEU Germany
DJ DJI Djibouti
DK DNK Denmark
DM DMA Dominica
DO DOM Dominican Republic
DZ DZA Algeria
EC ECU Ecuador
EE EST Estonia
EG EGY Egypt
ER ERI Eritrea
ES ESP Spain
ET ETH Ethiopia
FI FIN Finland
FJ FJI Fiji
FR FRA France
GA GAB Gabon
GB GBR United Kingdom|Great Britain|UK|England|Scotland|Wales|Northern Ireland|United Kingdom of Great Britain and Northern Ireland
GE GEO Georgia
GH GHA Ghana
GI GIB Gibraltar
GM GMB Gambia|The Gambia|Gambia The
GN GIN Guinea
GQ GNQ Equatorial Guinea
GR GRC Greece
GT GTM Guatemala
GW GNB Guinea-Bissau
GY GUY Guyana
HK HKG Hong Kong|Hong Kong SAR
HN HND Honduras
HR HRV Croatia
HT HTI Haiti
HU HUN Hungary
ID IDN Indonesia
IE IRL Ireland
IL ISR Israel
IM IMN Isle of Man
IN IND India
IQ IRQ Iraq
IR IRN Iran|Iran Islamic Republic of|Islamic Republic of Iran
IS ISL Iceland
IT ITA Italy
JE JEY Jersey
JM JAM Jamaica
JO JOR Jordan
JP JPN Japan
KE KEN Kenya
KG KGZ Kyrgyzstan|Kyrgyz Republic
KH KHM Cambodia
KM COM Comoros|Union of the Comoros
KN KNA Saint Kitts and Nevis|St Kitts and Nevis
KP PRK North Korea|Korea North|Democratic People's Republic of Korea|Korea Democratic People's Republic of|DPRK
KR KOR South Korea|Korea South|Republic of Korea|Korea Republic of
KW KWT Kuwait
KY CYM Cayman Islands
KZ KAZ Kazakhstan
LA LAO Laos|Lao People's Democratic Republic
LB LBN Lebanon
LI LIE Liechtenstein
LK LKA Sri Lanka
LR LBR Liberia
LT LTU Lithuania
LU LUX Luxembourg
LV LVA Latvia
LY LBY Libya|Libyan Arab Jamahiriya
MA MAR Morocco
MC MCO Monaco
MD MDA Moldova|Republic of Moldova|Moldova Republic of
ME MNE Montenegro
MG MDG Madagascar
MH MHL Marshall Islands
MK MKD North Macedonia|Macedonia
ML MLI Mali
MM MMR Myanmar|Burma|Burma Myanmar|Myanmar Burma
MN MNG Mongolia
MO MAC Macau|Macao|Macao SAR
MR MRT Mauritania
MT MLT Malta
MU MUS Mauritius
MV MDV Maldives
MX MEX Mexico
MY MYS Malaysia
MZ MOZ Mozambique
NA NAM Namibia
NE NER Niger
NG NGA Nigeria
NI NIC Nicaragua
NL NLD Netherlands|The Netherlands|Holland
NO NOR Norway
NP NPL Nepal
NZ NZL New Zealand
OM OMN Oman
PA PAN Panama
PE PER Peru
PH PHL Philippines
PK PAK Pakistan
PL POL Poland
PR PRI Puerto Rico
PS PSE Palestine|Palestinian|State of Palestine|Palestinian Territory|Palestinian Territory Occupied|Occupied Palestinian Territories|West Bank|Region Gaza|Gaza
PT PRT Portugal
PW PLW Palau
PY PRY Paraguay
QA QAT Qatar
RO ROU Romania
RS SRB Serbia
RU RUS Russia|Russian Federation
RW RWA Rwanda
SA SAU Saudi Arabia
SC SYC Seychelles
SD SDN Sudan|The Sudan
SE SWE Sweden
SG SGP Singapore
SI SVN Slovenia
SK SVK Slovakia
SL SLE Sierra Leone
SM SMR San Marino
SN SEN Senegal
SO SOM Somalia
SR SUR Suriname
SS SSD South Sudan
SV SLV El Salvador
SY SYR Syria|Syrian Arab Republic
TD TCD Chad
TG TGO Togo
TH THA Thailand
TJ TJK Tajikistan
TM TKM Turkmenistan
TN TUN Tunisia
TR TUR Turkey|Turkiye
TT TTO Trinidad and Tobago
TV TUV Tuvalu
TW TWN Taiwan|Taiwan Province of China
TZ TZA Tanzania|United Republic of Tanzania|Tanzania United Republic of
UA UKR Ukraine
UG UGA Uganda
US USA United States|United States of America
UY URY Uruguay
UZ UZB Uzbekistan
VC VCT Saint Vincent and the Grenadines|St Vincent and the Grenadines
VE VEN Venezuela|Venezuela Bolivarian Republic of
VG VGB British Virgin Islands|Virgin Islands British
VN VNM Vietnam|Viet Nam
VU VUT Vanuatu
WS WSM Samoa
XK XKX Kosovo
YE YEM Yemen
ZA ZAF South Africa
ZM ZMB Zambia
ZW ZWE Zimbabwe
"""


def _plain(text: str) -> str:
    letters = unicodedata.normalize("NFKD", text).replace("’", "'").casefold()
    return " ".join(re.sub(r"[^a-z ]", "", re.sub(r"[-,()/]", " ", letters)).split())


_CODES: dict[str, str] = {}
_NAMES: dict[str, str] = {}
for _line in _TABLE.strip().splitlines():
    _two, _three, _spellings = _line.split(" ", 2)
    _NAMES[_two] = _spellings.split("|")[0]
    for _spelling in (_two, _three, *_spellings.split("|")):
        _CODES[_plain(_spelling)] = _two


def country_code(text: str) -> str:
    """The alpha-2 code for a country's name or code, or empty when it is not known."""
    return _CODES.get(_plain(text), "")


def country_name(code: str) -> str:
    """The everyday name for a code this module returned."""
    return _NAMES[code]
