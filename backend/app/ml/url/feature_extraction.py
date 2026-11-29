
import re
import ipaddress

import pandas as pd

from urllib.parse import urlsplit


# --------------------------------------------------
# FEATURE DEFINITIONS
# --------------------------------------------------

FEATURE_COLUMNS = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDigitsInURL",
    "DigitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpecialCharRatioInURL",
    "IsHTTPS",
]


# --------------------------------------------------
# URL PARSING
# --------------------------------------------------

def parse_url(url: str):
    """Parse URL without making any network request."""

    value = str(url).strip()

    if not value:
        raise ValueError("URL cannot be empty.")

    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("URL contains control characters.")

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        value = "http://" + value

    parsed = urlsplit(value)

    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    hostname = parsed.hostname

    if not hostname:
        raise ValueError("URL does not contain a valid hostname.")

    hostname = hostname.lower().rstrip(".")

    return value, parsed, hostname


# --------------------------------------------------
# IP ADDRESS DETECTION
# --------------------------------------------------

def is_ip_address(hostname: str) -> int:

    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        return 0


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_url_features(url: str) -> dict:
    """
    Extract URL-only features.

    No website requests, DNS lookups or page downloads.
    """

    value, parsed, hostname = parse_url(url)

    url_length = len(value)

    domain_length = len(hostname)

    ip_indicator = is_ip_address(hostname)

    domain_parts = hostname.split(".")

    tld = domain_parts[-1] if domain_parts else ""

    # Simple subdomain estimate.
    # This is a heuristic, not a public-suffix-aware count.
    if ip_indicator:
        subdomain_count = 0
    else:
        subdomain_count = max(0, len(domain_parts) - 2)

    letters = sum(char.isalpha() for char in value)

    digits = sum(char.isdigit() for char in value)

    equals_count = value.count("=")

    question_count = value.count("?")

    ampersand_count = value.count("&")

    special_chars = sum(
        not char.isalnum() for char in value
    )

    # Potential obfuscation indicators
    obfuscated_count = (
        value.count("%")
        + value.count("@")
        + value.count("\\")
        + len(re.findall(r"0x[0-9a-fA-F]+", value))
    )

    has_obfuscation = int(obfuscated_count > 0)

    features = {
        "URLLength": url_length,

        "DomainLength": domain_length,

        "IsDomainIP": ip_indicator,

        "TLDLength": len(tld),

        "NoOfSubDomain": subdomain_count,

        "HasObfuscation": has_obfuscation,

        "NoOfObfuscatedChar": obfuscated_count,

        "ObfuscationRatio": (
            obfuscated_count / max(url_length, 1)
        ),

        "NoOfLettersInURL": letters,

        "LetterRatioInURL": (
            letters / max(url_length, 1)
        ),

        "NoOfDigitsInURL": digits,

        "DigitRatioInURL": (
            digits / max(url_length, 1)
        ),

        "NoOfEqualsInURL": equals_count,

        "NoOfQMarkInURL": question_count,

        "NoOfAmpersandInURL": ampersand_count,

        "NoOfOtherSpecialCharsInURL": special_chars,

        "SpecialCharRatioInURL": (
            special_chars / max(url_length, 1)
        ),

        "IsHTTPS": int(parsed.scheme.lower() == "https"),
    }

    return features


# --------------------------------------------------
# BATCH FEATURE EXTRACTION
# --------------------------------------------------

def extract_features_batch(urls):

    records = []

    for url in urls:
        records.append(extract_url_features(url))

    return pd.DataFrame(
        records,
        columns=FEATURE_COLUMNS
    )


# --------------------------------------------------
# MANUAL TESTING
# --------------------------------------------------

def main():

    test_urls = [
        "https://www.google.com",

        "https://www.microsoft.com",

        "http://192.168.1.1/login",

        "https://example.com/login?user=test&id=123",

        "http://example.com/%40admin",

        "https://sub.example.com/account",
    ]

    print("=" * 55)
    print("TRUSTSHIELD AI - URL FEATURE EXTRACTION")
    print("=" * 55)

    for url in test_urls:

        print("\nURL:", url)

        try:
            features = extract_url_features(url)

            for name, value in features.items():
                print(f"{name}: {value}")

        except ValueError as error:
            print("Invalid URL:", error)

    print("\nFEATURE EXTRACTION TEST COMPLETED.")


if __name__ == "__main__":
    main()
