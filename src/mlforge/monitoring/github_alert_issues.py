import argparse
import json
import os
import re
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://api.github.com"
VERSION_RE = re.compile(r"^v\d+\.\d+\.\d+$")
RULE_RE = re.compile(r"^[a-z][a-z0-9_]{0,127}$")


class GitHubAPIError(RuntimeError):
    """GitHub API operation failed."""


def github_request(
    method: str,
    path: str,
    payload: dict | None = None,
) -> dict | list:
    """Make an authenticated GitHub REST API request."""
    token = os.environ["GH_TOKEN"]

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "MLForge-Monitoring",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    data = None

    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    request = Request(
        f"{API}{path}",
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as exc:
        raise GitHubAPIError(f"GitHub API returned HTTP {exc.code}") from exc


def validate_report(report: dict) -> list[dict]:
    """Return valid critical alerts from a monitoring report."""
    if not isinstance(report, dict):
        raise ValueError("Invalid monitoring report")

    version = report.get("model_version")

    if not isinstance(version, str) or not VERSION_RE.fullmatch(version):
        raise ValueError("Invalid model version")

    alerts = report.get("alerts")

    if not isinstance(alerts, list):
        raise ValueError("Invalid alerts")

    if report.get("alert_count") != len(alerts):
        raise ValueError("Alert count mismatch")

    skipped = report.get("skipped_rules")

    if not isinstance(skipped, list):
        raise ValueError("Invalid skipped rules")

    critical = []
    seen = set()

    for alert in alerts:
        if not isinstance(alert, dict):
            raise ValueError("Invalid alert entry")

        rule = alert.get("rule_id")

        if not isinstance(rule, str) or not RULE_RE.fullmatch(rule):
            raise ValueError("Invalid rule identifier")

        if rule in seen:
            raise ValueError("Duplicate monitoring rule")

        seen.add(rule)

        if rule in skipped:
            raise ValueError("Alert belongs to skipped rule")

        if alert.get("model_version") != version:
            raise ValueError("Alert model mismatch")

        severity = alert.get("severity")

        if severity not in ("warning", "critical"):
            raise ValueError("Invalid severity")

        for field in ("metric", "message", "timestamp"):
            if not isinstance(alert.get(field), str):
                raise ValueError(f"Invalid alert {field}")

        for field in ("observed_value", "threshold"):
            import math

            value = alert.get(field)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"Invalid alert {field}")

        if severity == "critical":
            critical.append(alert)

    return critical


def issue_marker(version: str, rule: str) -> str:
    """Stable marker used for issue deduplication."""
    return f"<!-- mlforge-alert:{version}:{rule} -->"


def issue_title(version: str, rule: str) -> str:
    return f"[MLForge Critical] {version} - {rule}"


def issue_body(
    alert: dict,
    *,
    run_id: int,
    repository: str,
) -> str:
    """Build a traceable, human-readable incident report."""
    version = alert["model_version"]
    rule = alert["rule_id"]

    run_url = f"https://github.com/{repository}/actions/runs/{run_id}"

    return "\n".join(
        [
            issue_marker(version, rule),
            "## MLForge Critical Monitoring Alert",
            "",
            f"**Model:** `{version}`",
            f"**Rule:** `{rule}`",
            f"**Metric:** `{alert['metric']}`",
            f"**Observed:** `{alert['observed_value']}`",
            f"**Critical threshold:** `{alert['threshold']}`",
            f"**Observed at:** `{alert['timestamp']}`",
            "",
            "### Monitoring message",
            "",
            alert["message"][:2000],
            "",
            "### Evidence",
            "",
            f"[GitHub Actions monitoring run]({run_url})",
            "",
            "### Response checklist",
            "",
            "- [ ] Review monitoring evidence",
            "- [ ] Confirm sufficient sample coverage",
            "- [ ] Investigate the affected metric",
            "- [ ] Document findings and corrective action",
            "- [ ] Close this issue after resolution",
            "",
            "This issue does not trigger automatic model rollback.",
        ]
    )


def find_existing_issue(
    repository: str,
    marker: str,
) -> dict | None:
    """Find an existing issue, including previously closed ones."""
    for page in range(1, 11):
        params = urlencode(
            {
                "state": "all",
                "per_page": 100,
                "page": page,
            }
        )

        issues = github_request(
            "GET",
            f"/repos/{repository}/issues?{params}",
        )

        if not isinstance(issues, list):
            raise GitHubAPIError("Invalid issues response")

        for issue in issues:
            if "pull_request" in issue:
                continue

            if marker in (issue.get("body") or ""):
                return issue

        if len(issues) < 100:
            return None

    raise GitHubAPIError("Issue search exceeded pagination limit")


def process_alerts(
    *,
    report: dict,
    repository: str,
    run_id: int,
) -> dict:
    """Create or update issues for critical monitoring alerts."""
    if not re.fullmatch(
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
        repository,
    ):
        raise ValueError("Invalid repository")

    if run_id <= 0:
        raise ValueError("Invalid run ID")

    critical = validate_report(report)

    result = {
        "critical_alerts": len(critical),
        "created": 0,
        "updated": 0,
        "closed_existing": 0,
        "issues": [],
    }

    for alert in critical:
        version = alert["model_version"]
        rule = alert["rule_id"]

        marker = issue_marker(version, rule)
        existing = find_existing_issue(repository, marker)

        title = issue_title(version, rule)
        body = issue_body(
            alert,
            run_id=run_id,
            repository=repository,
        )

        if existing is None:
            issue = github_request(
                "POST",
                f"/repos/{repository}/issues",
                {
                    "title": title,
                    "body": body,
                },
            )
            result["created"] += 1

        elif existing["state"] == "open":
            number = existing["number"]

            issue = github_request(
                "POST",
                f"/repos/{repository}/issues/{number}/comments",
                {
                    "body": ("Critical alert detected again.\n\n" + body),
                },
            )

            result["updated"] += 1

        else:
            # Do not reopen manually resolved incidents.
            # A new incident policy can be added in Phase 8F.
            result["closed_existing"] += 1
            result["issues"].append(existing["html_url"])
            continue

        result["issues"].append(issue.get("html_url", ""))

    return result


def main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--repository",
        required=True,
    )
    parser.add_argument(
        "--run-id",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))

        result = process_alerts(
            report=report,
            repository=args.repository,
            run_id=args.run_id,
        )

        print(json.dumps(result, indent=2))

        summary = os.getenv("GITHUB_STEP_SUMMARY")

        if summary:
            with open(
                summary,
                "a",
                encoding="utf-8",
            ) as output:
                output.write("\n## MLForge Critical Alert Issues\n\n")
                output.write("| Property | Value |\n")
                output.write("|---|---|\n")

                for key in (
                    "critical_alerts",
                    "created",
                    "updated",
                    "closed_existing",
                ):
                    output.write(f"| {key} | {result[key]} |\n")

        return 0

    except Exception as exc:
        print(
            f"Alert issue processing failed: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
