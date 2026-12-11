"""Offline ISO 3166-1 alpha-3 country validation and MRZ date sanity checks."""

from datetime import date
from typing import Optional

# Standard ISO 3166-1 alpha-3 codes plus ICAO 9303 special travel document codes
ISO_3166_ALPHA3_CODES: frozenset[str] = frozenset(
    {
        "ABW", "AFG", "AGO", "AIA", "ALA", "ALB", "AND", "ARE", "ARG", "ARM",
        "ASM", "ATA", "ATF", "ATG", "AUS", "AUT", "AZE", "BDI", "BEL", "BEN",
        "BES", "BFA", "BGD", "BGR", "BHR", "BHS", "BIH", "BLM", "BLR", "BLZ",
        "BMU", "BOL", "BRA", "BRB", "BRN", "BTN", "BVT", "BWA", "CAF", "CAN",
        "CCK", "CHE", "CHL", "CHN", "CIV", "CMR", "COD", "COG", "COK", "COL",
        "COM", "CPV", "CRI", "CUB", "CUW", "CXR", "CYM", "CYP", "CZE", "DEU",
        "DJI", "DMA", "DNK", "DOM", "DZA", "ECU", "EGY", "ERI", "ESH", "ESP",
        "EST", "ETH", "FIN", "FJI", "FLK", "FRA", "FRO", "FSM", "GAB", "GBR",
        "GEO", "GGY", "GHA", "GIB", "GIN", "GLP", "GMB", "GNB", "GNQ", "GRC",
        "GRD", "GRL", "GTM", "GUF", "GUM", "GUY", "HKG", "HMD", "HND", "HRV",
        "HTI", "HUN", "IDN", "IMN", "IND", "IOT", "IRL", "IRN", "IRQ", "ISL",
        "ISR", "ITA", "JAM", "JEY", "JOR", "JPN", "KAZ", "KEN", "KGZ", "KHM",
        "KIR", "KNA", "KOR", "KWT", "LAO", "LBN", "LBR", "LBY", "LCA", "LIE",
        "LKA", "LSO", "LTU", "LUX", "LVA", "MAC", "MAF", "MAR", "MCO", "MDA",
        "MDG", "MDV", "MEX", "MHL", "MKD", "MLI", "MLT", "MMR", "MNE", "MNG",
        "MNP", "MOZ", "MRT", "MSR", "MTQ", "MUS", "MWI", "MYS", "MYT", "NAM",
        "NCL", "NER", "NFK", "NGA", "NIC", "NIU", "NLD", "NOR", "NPL", "NRU",
        "NZL", "OMN", "PAK", "PAN", "PCN", "PER", "PHL", "PLW", "PNG", "POL",
        "PRI", "PRK", "PRT", "PRY", "PSE", "PYF", "QAT", "REU", "ROU", "RUS",
        "RWA", "SAU", "SDN", "SEN", "SGP", "SGS", "SHN", "SJM", "SLB", "SLE",
        "SLV", "SMR", "SOM", "SPM", "SRB", "SSD", "STP", "SUR", "SVK", "SVN",
        "SWE", "SWZ", "SXM", "SYC", "SYR", "TCA", "TCD", "TGO", "THA", "TJK",
        "TKL", "TKM", "TLS", "TON", "TTO", "TUN", "TUR", "TUV", "TWN", "TZA",
        "UGA", "UKR", "UMI", "URY", "USA", "UZB", "VAT", "VCT", "VEN", "VGB",
        "VIR", "VNM", "VUT", "WLF", "WSM", "YEM", "ZAF", "ZMB", "ZWE",
        # ICAO 9303 special codes and official test code (UTO)
        "D", "GBD", "GBN", "GBO", "GBP", "GBS", "UNA", "UNK", "UNO",
        "XBA", "XCC", "XCE", "XCO", "XEC", "XES", "XMP", "XNS", "XOM",
        "XPO", "XSA", "XXA", "XXB", "XXC", "XXX", "UTO",
    }
)


def validate_mrz_country_code(code: str) -> bool:
    """Return True if the 3-letter (or 'D') MRZ country code is valid per ISO 3166-1 / ICAO 9303."""
    cleaned = code.strip().upper().replace("<", "")
    return bool(cleaned) and cleaned in ISO_3166_ALPHA3_CODES


def parse_mrz_date(
    yymmdd: str,
    *,
    is_dob: bool,
    reference_date: Optional[date] = None,
) -> Optional[date]:
    """Parse a 6-digit YYMMDD MRZ date into a calendar date with century disambiguation."""
    if len(yymmdd) != 6 or not yymmdd.isdigit():
        return None

    ref = reference_date or date.today()
    yy = int(yymmdd[0:2])
    mm = int(yymmdd[2:4])
    dd = int(yymmdd[4:6])

    if is_dob:
        year = 2000 + yy if (2000 + yy) <= ref.year else 1900 + yy
    else:
        # Passport expiry dates typically fall between 1980 and 2079
        year = 2000 + yy if yy < 80 else 1900 + yy

    try:
        return date(year, mm, dd)
    except ValueError:
        return None


def validate_mrz_dates(
    dob_raw: str,
    expiry_raw: str,
    *,
    reference_date: Optional[date] = None,
) -> dict:
    """Validate MRZ DOB and expiration dates for calendar validity, future DOB, and expiry."""
    ref = reference_date or date.today()
    dob_date = parse_mrz_date(dob_raw, is_dob=True, reference_date=ref)
    exp_date = parse_mrz_date(expiry_raw, is_dob=False, reference_date=ref)

    warnings: list[str] = []
    dob_valid = dob_date is not None and dob_date <= ref
    if dob_date is None:
        warnings.append(f"Invalid date of birth in MRZ: '{dob_raw}'.")
    elif dob_date > ref:
        warnings.append(f"Date of birth ({dob_date.isoformat()}) is in the future.")

    exp_valid = exp_date is not None
    is_expired = False
    if exp_date is None:
        warnings.append(f"Invalid expiration date in MRZ: '{expiry_raw}'.")
    else:
        if exp_date < ref:
            is_expired = True
            warnings.append(f"Document expired on {exp_date.isoformat()}.")
        if dob_date is not None and exp_date <= dob_date:
            exp_valid = False
            warnings.append("Expiration date is on or before date of birth.")

    dates_syntactically_valid = dob_valid and exp_valid

    if not dates_syntactically_valid:
        date_status = "INVALID"
    elif is_expired:
        date_status = "EXPIRED"
    else:
        date_status = "VALID"

    return {
        "dob_iso": dob_date.isoformat() if dob_date else None,
        "expiration_iso": exp_date.isoformat() if exp_date else None,
        "dob_valid": dob_valid,
        "expiry_valid": exp_valid,
        "is_expired": is_expired,
        "dates_syntactically_valid": dates_syntactically_valid,
        "date_status": date_status,
        "warnings": warnings,
    }
