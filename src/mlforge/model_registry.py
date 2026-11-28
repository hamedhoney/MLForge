import json
import os
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen

REPO = "hamedhoney/MLForge"
VERSION_PATTERN = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")

REQUIRED_ASSETS = {
    "best_model.joblib",
    "metadata.json",
    "SHA256SUMS.txt",
}


def _github_headers() -> dict[str, str]:
    """Build GitHub API headers with optional authentication."""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "MLForge",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    token = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")

    if token:
        headers["Authorization"] = f"Bearer {token}"

    return headers


def get_latest_model_version() -> str:
    """Return the pinned version or newest eligible stable release."""
    pinned = os.getenv("MLFORGE_MODEL_VERSION", "").strip()

    if pinned:
        if not VERSION_PATTERN.fullmatch(pinned):
            raise ValueError(
                f"Invalid MLFORGE_MODEL_VERSION: {pinned}"
            )
        return pinned

    candidates = []
    page = 1

    while True:
        url = (
            f"https://api.github.com/repos/{REPO}/releases"
            f"?per_page=100&page={page}"
        )

        request = Request(
            url,
            headers=_github_headers(),
        )

        try:
            with urlopen(request, timeout=30) as response:
                batch = json.load(response)
        except HTTPError as exc:
            if exc.code in (403, 429):
                raise RuntimeError(
                    "GitHub release discovery was rate-limited. "
                    "Set MLFORGE_MODEL_VERSION to a published "
                    "version or configure GH_TOKEN."
                ) from exc
            raise

        if not isinstance(batch, list):
            raise RuntimeError(
                "Unexpected GitHub releases response"
            )

        for release in batch:
            version = release.get("tag_name", "")

            match = VERSION_PATTERN.fullmatch(version)

            if match is None:
                continue

            if release.get("draft") or release.get("prerelease"):
                continue

            assets = {
                asset["name"]
                for asset in release.get("assets", [])
                if isinstance(asset, dict)
                and isinstance(asset.get("name"), str)
            }

            if not REQUIRED_ASSETS.issubset(assets):
                continue

            version_tuple = tuple(
                int(part) for part in match.groups()
            )

            candidates.append((version_tuple, version))

        if len(batch) < 100:
            break

        page += 1

    if not candidates:
        raise RuntimeError(
            "No valid MLForge model release found"
        )

    return max(candidates)[1]
