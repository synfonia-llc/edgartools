"""
Functions for retrieving entity submission data from the SEC.
"""
import json
from typing import Any, Dict, Optional

import httpx2

from edgar.core import log
from edgar.entity.data import parse_entity_submissions
from edgar.exceptions import LocalDataNotFoundError, TransportError, http_status
from edgar.httprequests import download_json
from edgar.storage import get_edgar_data_directory, is_using_local_storage

_ORIG_IS_USING_LOCAL_STORAGE = is_using_local_storage


def _using_local_storage() -> bool:
    import edgar.storage as _storage
    if is_using_local_storage is not _ORIG_IS_USING_LOCAL_STORAGE:
        return is_using_local_storage()
    return _storage.is_using_local_storage()

__all__ = [
    'get_entity_submissions',
    'download_entity_submissions_from_sec',
    'load_company_submissions_from_local',
    'create_entity_from_submissions_json',
    'create_entity_from_file',
    'create_company_from_file'
]


_SUBMISSIONS_FILING_KEYS = (
    'accessionNumber',
    'filingDate',
    'reportDate',
    'acceptanceDateTime',
    'act',
    'form',
    'fileNumber',
    'items',
    'size',
    'isXBRL',
    'isInlineXBRL',
    'primaryDocument',
    'primaryDocDescription',
)


def _merge_additional_local_filings(
    submissions_json: Dict[str, Any],
    submissions_dir,
    *,
    strict_offline: bool = False,
    cik: Optional[int] = None,
) -> None:
    """
    Merge additional pagination files into the main submissions JSON.

    The SEC bulk submissions download includes pagination files (e.g.,
    CIK0000034088-submissions-001.json) alongside the main file. This function
    reads those local files and merges their filing data into filings.recent,
    so all filings are available without needing network requests.

    Modifies submissions_json in place. Keeps only unmerged files in the files array.
    """
    if not isinstance(submissions_json, dict):
        return
    filings_obj = submissions_json.get('filings')
    if not isinstance(filings_obj, dict):
        return
    files = filings_obj.get('files', [])
    if not files:
        return

    recent = filings_obj.get('recent')
    if not isinstance(recent, dict):
        return
    merged_count = 0
    remaining_files = []

    for file_ref in files:
        additional_file = submissions_dir / file_ref['name']
        if not additional_file.exists():
            remaining_files.append(file_ref)
            continue
        try:
            raw_additional = additional_file.read_text(encoding='utf-8')
            additional_data = json.loads(raw_additional)
            if (
                not isinstance(additional_data, dict)
                or not all(isinstance(additional_data.get(k), list) for k in _SUBMISSIONS_FILING_KEYS)
            ):
                raise json.JSONDecodeError(
                    f"Expected JSON object of column lists in {additional_file.name}",
                    raw_additional,
                    0,
                )
            row_count = len(additional_data['accessionNumber'])
            if any(len(additional_data[k]) != row_count for k in _SUBMISSIONS_FILING_KEYS) or any(
                not isinstance(additional_data[k], list) or len(additional_data[k]) != row_count
                for k, v in recent.items()
                if isinstance(v, list) and k in additional_data
            ):
                raise json.JSONDecodeError(
                    f"Mismatched column list lengths in {additional_file.name}",
                    raw_additional,
                    0,
                )
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            if strict_offline:
                resolved_cik = cik if cik is not None else submissions_json.get('cik')
                cik_val = int(resolved_cik) if resolved_cik is not None else None
                raise LocalDataNotFoundError(
                    f"Corrupted submissions pagination file {additional_file.name}"
                    + (f" for CIK {cik_val}" if cik_val is not None else "")
                    + " in local storage and network fallback is disabled (allow_network_fallback=False).",
                    cik=cik_val,
                    suggestions=[
                        "download_edgar_data(submissions=True)",
                        "use_local_storage(..., allow_network_fallback=True)",
                    ],
                ) from e
            log.warning(f"Skipping corrupted local file: {additional_file}")
            remaining_files.append(file_ref)
            continue

        # Merge each field by extending the recent arrays
        for key, recent_vals in recent.items():
            if not isinstance(recent_vals, list):
                continue
            if key in additional_data:
                recent_vals.extend(additional_data[key])
            else:
                recent_vals.extend([None] * row_count)

        merged_count += row_count

    submissions_json['filings']['files'] = remaining_files
    if merged_count > 0:
        log.debug(f"Merged {merged_count} additional filings from local storage")


def load_company_submissions_from_local(cik: int) -> Optional[Dict[str, Any]]:
    """
    Load company submissions from local data.

    If the cached file is corrupted or empty, it will be re-downloaded automatically
    when network fallback is allowed. When ``allow_network_fallback=False``, missing
    or corrupted local submissions raise ``LocalDataNotFoundError``.
    Also merges any additional pagination files (e.g., -submissions-001.json) that
    exist locally from the bulk submissions download.
    """
    import edgar.storage as _storage
    strict_offline = _using_local_storage() and not _storage.is_network_fallback_allowed()
    cik_int = int(cik) if isinstance(cik, str) else cik
    submissions_dir = get_edgar_data_directory() / "submissions"
    if not submissions_dir.exists():
        if strict_offline:
            raise LocalDataNotFoundError(
                cik=cik_int,
                context={"cik": cik_int, "submissions_dir": str(submissions_dir)},
                suggestions=[
                    "download_edgar_data(submissions=True)",
                    "use_local_storage(..., allow_network_fallback=True)",
                ],
            )
        return None
    submissions_file = submissions_dir / f"CIK{cik_int:010}.json"

    # If file doesn't exist, download it when fallback is allowed
    if not submissions_file.exists():
        if strict_offline:
            raise LocalDataNotFoundError(
                cik=cik_int,
                context={"cik": cik_int, "submissions_file": submissions_file.name},
                suggestions=[
                    "download_edgar_data(submissions=True)",
                    "use_local_storage(..., allow_network_fallback=True)",
                ],
            )
        submissions_json = download_entity_submissions_from_sec(cik)
        if submissions_json:
            with open(submissions_file, "w", encoding='utf-8') as f:
                json.dump(submissions_json, f)
        return submissions_json

    # File exists, try to parse it
    try:
        raw_submissions = submissions_file.read_text(encoding='utf-8')
        submissions_json = json.loads(raw_submissions)
        filings_obj = submissions_json.get('filings') if isinstance(submissions_json, dict) else None
        recent_obj = filings_obj.get('recent') if isinstance(filings_obj, dict) else None
        if (
            not isinstance(submissions_json, dict)
            or 'cik' not in submissions_json
            or 'addresses' not in submissions_json
            or not isinstance(recent_obj, dict)
            or not isinstance(recent_obj.get('accessionNumber'), list)
            or (
                recent_obj['accessionNumber']
                and any(
                    not isinstance(recent_obj.get(k), list)
                    or len(recent_obj[k]) != len(recent_obj['accessionNumber'])
                    for k in _SUBMISSIONS_FILING_KEYS
                )
            )
        ):
            raise json.JSONDecodeError(
                f"Expected valid submissions JSON object in {submissions_file.name}",
                raw_submissions,
                0,
            )
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        if strict_offline:
            raise LocalDataNotFoundError(
                f"Corrupted submissions file {submissions_file.name} for CIK {cik_int} in local storage "
                f"and network fallback is disabled (allow_network_fallback=False).",
                cik=cik_int,
                suggestions=[
                    "download_edgar_data(submissions=True)",
                    "use_local_storage(..., allow_network_fallback=True)",
                ],
            ) from e
        # File is corrupted, log warning and re-download
        log.warning(f"Corrupted submissions cache file for CIK {cik}: {e}. Re-downloading...")
        try:
            submissions_json = download_entity_submissions_from_sec(cik)
            if submissions_json:
                # Write the fresh data to cache
                with open(submissions_file, "w", encoding='utf-8') as f:
                    json.dump(submissions_json, f)
                return submissions_json
            else:
                # If download failed, remove the corrupted file
                submissions_file.unlink(missing_ok=True)
                return None
        except Exception as download_error:
            log.error(f"Failed to re-download submissions for CIK {cik}: {download_error}")
            # Remove the corrupted file so it can be retried later
            submissions_file.unlink(missing_ok=True)
            return None

    # Merge additional pagination files from local storage
    _merge_additional_local_filings(
        submissions_json,
        submissions_dir,
        strict_offline=strict_offline,
        cik=cik_int,
    )
    return submissions_json


def download_entity_submissions_from_sec(cik: int) -> Optional[Dict[str, Any]]:
    """
    Get the company filings for a given cik.

    Note: This function no longer uses @lru_cache (removed in Issue #471 fix) to allow
    HttpxThrottleCache to control freshness. The HTTP cache now has a 30-second TTL
    for submissions, providing a balance between freshness and performance.

    Args:
        cik: The company CIK

    Returns:
        Optional[Dict[str, Any]]: The entity submissions JSON data, or None if not found
    """
    try:
        from edgar.urls import build_submissions_url
        submission_json = download_json(build_submissions_url(cik))
    except (httpx2.HTTPStatusError, TransportError) as e:
        # Handle the case where the cik is invalid and not found on Edgar.
        # Only a 404 becomes None — an outage must not read as "no such CIK".
        if http_status(e) == 404:
            return None
        else:
            raise
    return submission_json


def get_entity_submissions(cik: int) -> Optional[Any]:
    """
    Get the entity data from the SEC submissions endpoint.

    Note: This function no longer uses @lru_cache (removed in Issue #471 fix) to allow
    HttpxThrottleCache to control freshness with a 30-second TTL.

    Args:
        cik: The company CIK

    Returns:
        Optional[EntityData]: The entity data, or None if not found
    """
    # Check the environment var EDGAR_USE_LOCAL_DATA
    import edgar.storage as _storage
    if _using_local_storage():
        submissions_json = load_company_submissions_from_local(cik)
        if not submissions_json:
            if not _storage.is_network_fallback_allowed():
                cik_int = int(cik) if isinstance(cik, str) else cik
                raise LocalDataNotFoundError(
                    cik=cik_int,
                    suggestions=[
                        "download_edgar_data(submissions=True)",
                        "use_local_storage(..., allow_network_fallback=True)",
                    ],
                )
            submissions_json = download_entity_submissions_from_sec(cik)
    else:
        submissions_json = download_entity_submissions_from_sec(cik)
    if submissions_json:
        return parse_entity_submissions(submissions_json)


def create_entity_from_submissions_json(
    submissions_json: Dict[str, Any],
    entity_type: str = 'auto'
) -> Any:
    """
    Create an Entity object from a submissions JSON dictionary.

    This is particularly useful for testing, as it allows creating
    Entity objects from local JSON files or mock data, without
    making any API calls.

    Args:
        submissions_json: The submissions JSON dictionary (either from a file or API)
        entity_type: The type of entity to create ('company', 'fund', or 'auto' to detect)

    Returns:
        An Entity, Company, or Fund object, depending on the entity_type parameter.
        If entity_type is 'auto', it tries to detect the entity type from the data.
    """
    # Import locally to avoid circular imports
    from edgar.entity.core import Company, Entity
    from edgar.entity.data import parse_entity_submissions
    from edgar.funds import FundCompany

    # First, parse the submissions JSON to get the entity data
    entity_data = parse_entity_submissions(submissions_json)

    # Create the appropriate entity object based on the entity_type parameter
    if entity_type == 'auto':
        # Try to detect the entity type - if it has tickers or exchanges, it's likely a company
        if entity_data.tickers or hasattr(entity_data, 'exchanges') and entity_data.exchanges:
            entity_type = 'company'
        # More detection logic could be added here
        else:
            # Default to generic entity if we can't detect the type
            entity_type = 'entity'

    # Create and return the appropriate entity type
    if entity_type.lower() == 'company':
        entity = Company(entity_data.cik)
    elif entity_type.lower() == 'fund':
        entity = FundCompany(entity_data.cik)
    else:
        entity = Entity(entity_data.cik)

    # Set the data directly to avoid making API calls
    entity._data = entity_data
    entity._data._not_found = False

    # Mark the entity as having already loaded all filings to prevent fetching more
    entity._data._loaded_all_filings = True

    return entity


def create_entity_from_file(
    file_path: str,
    entity_type: str = 'auto'
) -> Any:
    """
    Create an Entity object from a local submissions JSON file.

    This is a convenience function that loads a JSON file and creates
    an Entity object from it, without making any API calls.

    Args:
        file_path: Path to a submissions JSON file
        entity_type: The type of entity to create ('company', 'fund', or 'auto' to detect)

    Returns:
        An Entity, Company, or Fund object, depending on the entity_type parameter.
    """
    import json
    from pathlib import Path

    # Load the JSON file
    try:
        with open(Path(file_path).expanduser(), 'r') as f:
            submissions_json = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        log.error(f"Error loading submissions JSON file: {e}")
        return None

    # Create the entity from the loaded JSON
    return create_entity_from_submissions_json(submissions_json, entity_type)


def create_company_from_file(file_path: str) -> Any:
    """
    Create a Company object from a local submissions JSON file.

    This is a convenience function specifically for creating companies,
    which is the most common use case.

    Args:
        file_path: Path to a submissions JSON file

    Returns:
        A Company object
    """
    return create_entity_from_file(file_path, entity_type='company')
