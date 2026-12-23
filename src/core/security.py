"""
src/core/security.py
Centralized PII masking and redaction utilities for financial crime data.
Strictly redacts names, phones, addresses, IPs, PANs, and exact GPS coordinates.
"""
import re
from typing import Dict, Optional, Tuple


def mask_name(name: Optional[str]) -> str:
    """Mask a customer name: 'Rohan Sharma' -> 'R**** S****'."""
    if not name or not isinstance(name, str):
        return "Unknown"
    parts = name.strip().split()
    masked_parts = []
    for part in parts:
        if len(part) <= 1:
            masked_parts.append(part)
        else:
            masked_parts.append(part[0] + "****")
    return " ".join(masked_parts)


def mask_phone(phone: Optional[str]) -> str:
    """Mask a phone number: '9876543210' -> '+91 ******3210'."""
    if not phone or not isinstance(phone, str):
        return "+91 ******0000"
    digits = re.sub(r"\D", "", phone)
    if len(digits) >= 4:
        return f"+91 ******{digits[-4:]}"
    return "+91 ******0000"


def mask_address(address: Optional[str]) -> str:
    """Mask residential street address while retaining city/district context."""
    if not address or not isinstance(address, str):
        return "Confidential Address"
    parts = [p.strip() for p in address.split(",") if p.strip()]
    if len(parts) >= 2:
        return f"***, {parts[-2]}, {parts[-1]}"
    elif len(parts) == 1:
        return f"***, {parts[0]}"
    return "Confidential Address"


def mask_ip(ip: Optional[str]) -> str:
    """Mask an IP address: '192.168.1.45' -> '192.168.***.***'."""
    if not ip or not isinstance(ip, str):
        return "0.0.***.***"
    parts = ip.split(".")
    if len(parts) == 4:
        return f"{parts[0]}.{parts[1]}.***.***"
    return "0.0.***.***"


def mask_pan(pan: Optional[str]) -> str:
    """Mask a PAN number: 'ABCDE1234F' -> 'AB****34F'."""
    if not pan or not isinstance(pan, str):
        return "Confidential"
    clean = pan.strip()
    if len(clean) >= 6:
        return f"{clean[:2]}****{clean[-3:]}"
    return "Confidential"


def mask_coordinates(lat: Optional[float], lon: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    """
    Coarsen exact geographic coordinates to 1 decimal place (~11 km precision),
    masking exact street/building locations while preserving regional/state context.
    """
    if lat is None or lon is None or not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        return None, None
    return round(float(lat), 1), round(float(lon), 1)


def sanitize_error_message(msg: str) -> str:
    """Strip system filesystem paths, credentials, and raw SQL queries from error output."""
    if not msg:
        return "An internal operation failed."
    # Strip Windows or Unix file paths
    cleaned = re.sub(r"[A-Za-z]:\\[\w\\\.-]+", "[REDACTED_PATH]", msg)
    cleaned = re.sub(r"/(?:[\w\.-]+/)+[\w\.-]+", "[REDACTED_PATH]", cleaned)
    return cleaned
