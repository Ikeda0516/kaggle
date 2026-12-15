#!/usr/bin/env python3
"""Fetch all Kaggle discussion topics + messages for a competition via the
official Kaggle API (kaggle.api.kaggle_api_extended.KaggleApi) and dump them
into a directory: one Markdown file per topic, plus an index.md.

Usage:
    python3 fetch_discussions.py [competition] [output_dir]

Defaults to the kaggriculture competition and ./discussion next to this file.
Requires Kaggle API credentials (~/.kaggle/access_token or ~/.kaggle/kaggle.json).
Re-running overwrites files for topics it (re-)fetches but does not delete
stale files for topics that were removed/merged upstream.
"""

import os
import re
import sys
import time

from requests.exceptions import HTTPError

from kaggle.api.kaggle_api_extended import KaggleApi

DEFAULT_COMPETITION = "biohub-cell-tracking-during-development"
DEFAULT_OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "discussion"
)

TOPIC_PAGE_SIZE = 20  # fixed server-side page size for competition_list_topics
REQUEST_INTERVAL_SEC = 1.0  # pacing between API calls to avoid 429s
MAX_RETRIES = 6


def _with_retry(fn, *args, **kwargs):
    """Call fn(*args, **kwargs), retrying with exponential backoff on HTTP 429."""
    delay = 5.0
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status == 429 and attempt < MAX_RETRIES:
                retry_after = None
                if e.response is not None:
                    retry_after = e.response.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else delay
                print(
                    f"    429 rate limited, retrying in {wait:.0f}s (attempt {attempt}/{MAX_RETRIES})"
                )
                time.sleep(wait)
                delay *= 2
                continue
            raise


def fetch_all_topics(api, competition):
    """Page through every discussion topic for a competition."""
    topics = []
    page = 1
    while True:
        resp = _with_retry(api.competition_list_topics, competition, page=page)
        page_topics = resp.topics or []
        topics.extend(page_topics)
        time.sleep(REQUEST_INTERVAL_SEC)
        if not page_topics or page * TOPIC_PAGE_SIZE >= resp.total_count:
            break
        page += 1
    return topics


def fetch_all_messages(api, competition, topic_id):
    """Fetch the full (nested) message tree for one topic."""
    resp = _with_retry(
        api.competition_list_topic_messages,
        competition,
        topic_id,
        page_size=-1,
    )
    time.sleep(REQUEST_INTERVAL_SEC)
    return resp.messages or []


def slugify(title, max_len=60):
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", title).strip("-").lower()
    return slug[:max_len] or "topic"


def render_message(m, depth=0):
    indent = "  " * depth
    author = m.author_name or "(anonymous)"
    body = (m.raw_markdown or m.content or "").strip()
    header = f"{indent}- [{m.id}] {author} | {m.post_date} | votes: {m.votes}"
    lines = [header]
    for line in body.splitlines() or [""]:
        lines.append(f"{indent}    {line}")
    for reply in m.replies or []:
        lines.append(render_message(reply, depth + 1))
    return "\n".join(lines)


def render_topic_file(api, competition, topic):
    lines = []
    lines.append(f"# [{topic.id}] {topic.title}")
    lines.append("")
    lines.append(
        f"- author: {topic.author_name or '(anonymous)'}\n"
        f"- comments: {topic.comment_count}\n"
        f"- votes: {topic.votes}\n"
        f"- posted: {topic.post_date}\n"
        f"- url: https://www.kaggle.com/competitions/{competition}/discussion/{topic.id}"
    )
    lines.append("")
    lines.append("## Messages")
    lines.append("")
    messages = fetch_all_messages(api, competition, topic.id)
    if not messages:
        lines.append("(本文なし/コメントなし)")
    for m in messages:
        lines.append(render_message(m))
    lines.append("")
    return "\n".join(lines)


def main():
    competition = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_COMPETITION
    output_dir = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    api = KaggleApi()
    api.authenticate()

    topics = fetch_all_topics(api, competition)
    print(f"Found {len(topics)} topics for competition '{competition}'")

    index_lines = [
        f"# Kaggle Discussion index: {competition}",
        f"Source: https://www.kaggle.com/competitions/{competition}/discussion",
        f"Fetched via fetch_discussions.py (kaggle.api.kaggle_api_extended.KaggleApi)",
        f"Topic count: {len(topics)}",
        "",
        "| id | title | comments | votes | posted | file |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for i, topic in enumerate(topics, 1):
        print(
            f"  [{i}/{len(topics)}] fetching messages for topic {topic.id}: {topic.title!r}"
        )
        filename = f"{topic.id}-{slugify(topic.title)}.md"
        filepath = os.path.join(output_dir, filename)
        content = render_topic_file(api, competition, topic)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        title_escaped = topic.title.replace("|", "\\|")
        index_lines.append(
            f"| {topic.id} | {title_escaped} | {topic.comment_count} | {topic.votes} "
            f"| {topic.post_date} | [{filename}](./{filename}) |"
        )
        # Write/refresh the index after every topic too, so a partial run still
        # leaves a usable (if incomplete) index alongside whatever files landed.
        with open(
            os.path.join(output_dir, "index.md"), "w", encoding="utf-8"
        ) as f:
            f.write("\n".join(index_lines) + "\n")

    print(f"Saved {len(topics)} topic files + index.md to {output_dir}")


if __name__ == "__main__":
    main()
