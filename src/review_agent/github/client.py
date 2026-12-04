"""Minimal typed GitHub REST client with bounded retries and explicit errors."""

import asyncio
import logging
from typing import Any, Self

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr, field_validator, model_validator

logger = logging.getLogger(__name__)

_RETRY_STATUS = {429, 500, 502, 503, 504}
_PER_PAGE = 100
_MAX_PAGES = 30


class GitHubAPIError(RuntimeError):
    """GitHub API failure carrying the HTTP status and a truncated message."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        self.message = message
        super().__init__(f"GitHub API error {status_code}: {message}")


class GitHubAuthError(GitHubAPIError):
    """Missing or insufficient token / repository permission."""


class GitHubNotFoundError(GitHubAPIError):
    """Unknown repository, pull request or comment id."""


class GitHubValidationError(GitHubAPIError):
    """HTTP 422: at least one inline comment is not part of the PR diff."""


class GitHubRateLimitError(GitHubAPIError):
    """Rate limit still active after retries."""


class PullRequestMeta(BaseModel):
    """The subset of pull request metadata the reviewer needs."""

    model_config = ConfigDict(extra="ignore")

    number: int
    title: str = ""
    html_url: str = ""
    base_ref: str = ""
    base_sha: str
    head_ref: str = ""
    head_sha: str
    draft: bool = False

    @model_validator(mode="before")
    @classmethod
    def flatten_refs(cls, value: Any) -> Any:
        """Accept GitHub's nested base/head objects as well as flat test payloads."""
        if not isinstance(value, dict):
            return value
        data = dict(value)
        for side in ("base", "head"):
            ref = data.get(side)
            if isinstance(ref, dict):
                data.setdefault(f"{side}_sha", ref.get("sha", ""))
                data.setdefault(f"{side}_ref", ref.get("ref", ""))
        return data


class PullFile(BaseModel):
    """One entry of `GET /pulls/{number}/files`; patch may be absent for binaries."""

    model_config = ConfigDict(extra="ignore")

    filename: str
    status: str = "modified"
    patch: str = ""
    additions: int = 0
    deletions: int = 0
    previous_filename: str | None = None

    @field_validator("patch", mode="before")
    @classmethod
    def missing_patch_is_empty(cls, value: Any) -> Any:
        return "" if value is None else value


class ReviewComment(BaseModel):
    """An existing inline review comment, flattened to the fields used for dedup."""

    model_config = ConfigDict(extra="ignore")

    id: int
    path: str = ""
    body: str = ""
    line: int | None = None
    start_line: int | None = None
    original_line: int | None = None
    user: str = ""

    @field_validator("user", mode="before")
    @classmethod
    def flatten_login(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return value.get("login") or ""
        return "" if value is None else value


class IssueComment(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int
    body: str = ""


def _error(response: httpx.Response) -> GitHubAPIError:
    detail = response.text.strip()
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("message"), str):
        detail = payload["message"]
    detail = detail[:500] or response.reason_phrase
    status = response.status_code
    if status == 422:
        return GitHubValidationError(status, detail)
    if status == 404:
        return GitHubNotFoundError(status, detail)
    rate_limited = status == 429 or (
        status == 403 and response.headers.get("x-ratelimit-remaining") == "0"
    )
    if rate_limited:
        return GitHubRateLimitError(status, detail)
    if status in {401, 403}:
        return GitHubAuthError(status, detail)
    return GitHubAPIError(status, detail)


class GitHubClient:
    """Async REST client scoped to one repository.

    Only GET requests are safe to repeat. POST/PATCH are retried solely for 429,
    because a retried 5xx could create a duplicate review on GitHub.
    """

    def __init__(
        self,
        token: str | SecretStr,
        *,
        repository: str,
        api_url: str = "https://api.github.com",
        client: httpx.AsyncClient | None = None,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
    ) -> None:
        owner, _, name = repository.partition("/")
        if not owner or not name or "/" in name or any(char.isspace() for char in repository):
            raise ValueError("repository must look like 'owner/name'")
        secret = token.get_secret_value() if isinstance(token, SecretStr) else token
        if not secret.strip():
            raise ValueError("a GitHub token is required")
        self.repository = repository
        self._token = secret
        self._api_url = api_url.rstrip("/")
        self._client = client if client is not None else httpx.AsyncClient(timeout=30)
        self._owns_client = client is None
        self._max_retries = max(0, max_retries)
        self._backoff = backoff_seconds

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, int] | None = None,
    ) -> Any:
        url = f"{self._api_url}/repos/{self.repository}{path}"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        attempt = 0
        while True:
            attempt += 1
            try:
                response = await self._client.request(
                    method, url, headers=headers, json=json, params=params
                )
            except httpx.TransportError as exc:
                if method != "GET" or attempt > self._max_retries:
                    raise GitHubAPIError(0, f"network error: {type(exc).__name__}") from exc
                await asyncio.sleep(self._backoff * 2 ** (attempt - 1))
                continue
            if response.status_code in _RETRY_STATUS:
                retryable = method == "GET" or response.status_code == 429
                if retryable and attempt <= self._max_retries:
                    delay = self._retry_delay(response, attempt)
                    logger.warning(
                        "GitHub %s %s returned %s; retry %s/%s in %.1fs",
                        method,
                        path,
                        response.status_code,
                        attempt,
                        self._max_retries,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
            if response.is_success:
                return response.json() if response.content else {}
            raise _error(response)

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float:
        header = response.headers.get("retry-after", "")
        if header.isdigit():
            return min(60.0, float(header))
        return min(60.0, self._backoff * 2 ** (attempt - 1))

    async def _paginate(self, path: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for page in range(1, _MAX_PAGES + 1):
            batch = await self._request("GET", path, params={"per_page": _PER_PAGE, "page": page})
            if not isinstance(batch, list):
                raise GitHubAPIError(0, f"unexpected response shape for {path}")
            items.extend(item for item in batch if isinstance(item, dict))
            if len(batch) < _PER_PAGE:
                break
        return items

    async def get_pull(self, number: int) -> PullRequestMeta:
        data = await self._request("GET", f"/pulls/{number}")
        if not isinstance(data, dict):
            raise GitHubAPIError(0, f"unexpected response shape for pull #{number}")
        return PullRequestMeta.model_validate(data)

    async def list_pull_files(self, number: int) -> list[PullFile]:
        items = await self._paginate(f"/pulls/{number}/files")
        return [PullFile.model_validate(item) for item in items]

    async def list_review_comments(self, number: int) -> list[ReviewComment]:
        return [
            ReviewComment.model_validate(item)
            for item in await self._paginate(f"/pulls/{number}/comments")
        ]

    async def list_issue_comments(self, number: int) -> list[IssueComment]:
        return [
            IssueComment.model_validate(item)
            for item in await self._paginate(f"/issues/{number}/comments")
        ]

    async def create_review(
        self,
        number: int,
        *,
        commit_id: str,
        comments: list[dict[str, Any]],
        body: str = "",
        pending: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "commit_id": commit_id,
            "comments": comments,
        }
        if not pending:
            payload["event"] = "COMMENT"
        if body:
            payload["body"] = body
        data = await self._request("POST", f"/pulls/{number}/reviews", json=payload)
        return data if isinstance(data, dict) else {}

    async def delete_pending_review(self, number: int, review_id: int) -> None:
        """Remove a validation draft without publishing a review notification."""
        await self._request("DELETE", f"/pulls/{number}/reviews/{review_id}")

    async def create_issue_comment(self, number: int, body: str) -> dict[str, Any]:
        data = await self._request("POST", f"/issues/{number}/comments", json={"body": body})
        return data if isinstance(data, dict) else {}

    async def update_issue_comment(self, comment_id: int, body: str) -> dict[str, Any]:
        data = await self._request("PATCH", f"/issues/comments/{comment_id}", json={"body": body})
        return data if isinstance(data, dict) else {}
