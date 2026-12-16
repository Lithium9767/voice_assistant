"""北洋维基（https://wiki.tjubot.cn/）定向爬虫与口语化语音问答生成脚本。

用法（在 voice_assistant 目录下运行）：
    python qa/data/crawl_peiyang_wiki.py

产物：
- qa/data/peiyang_wiki_raw.jsonl        清洗后的原始词条与章节文本
- qa/data/peiyang_wiki_faq.csv          适配语音播报的口语化天大校园 QA 候选表（question,answer）
- qa/data/peiyang_wiki_faq_meta.csv     带分类和来源 URL 的元信息表，方便人工复核
- qa/data/peiyang_hotwords_suggested.txt 建议追加到 asr/hotwords.txt 的天大专名热词
"""

from __future__ import annotations

import argparse
import csv
import html as html_lib
import json
import re
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Tuple

BASE_URL = "https://wiki.tjubot.cn"

# 精选 11 个最适合校园语音向导演示的高共鸣分类
DEFAULT_CATEGORIES: Tuple[Tuple[str, str], ...] = (
    ("tju", "天大概况"),
    ("public-transit", "公共交通"),
    ("canteen", "食堂与餐饮店"),
    ("library", "图书馆"),
    ("classrooms", "自习室"),
    ("dorm", "学生宿舍及设施"),
    ("campus-attractions", "校园景点"),
    ("campus-infrastructure", "校园设施"),
    ("e-life", "电脑与上网"),
    ("cards", "卡片证件"),
    ("express", "快递"),
)

# 过滤过时公告、长篇规章制度等不适合口语播报的词条标题
_SKIP_TITLE_RE = re.compile(
    r"(管理办法|暂行规定|实施细则|评选办法|通知|选拔|招生简章|放假|体检|免修申请|2020|2021|2022|2023)"
)

# 高价值子章节关键词（命中后可生成具体操作类问题）
_USEFUL_HEADING_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("开放时间", "{title}开放时间是什么"),
    ("营业时间", "{title}营业时间是什么"),
    ("通行方式", "{title}怎么通行"),
    ("预约", "{title}怎么预约"),
    ("位置", "{title}在哪里"),
    ("地址", "{title}在哪里"),
    ("路线", "{title}怎么坐车"),
    ("发车", "{title}怎么发车"),
    ("收费", "{title}怎么收费"),
    ("价格", "{title}怎么收费"),
    ("办理", "{title}怎么办理"),
    ("补办", "{title}怎么补办"),
    ("挂失", "{title}丢了怎么挂失"),
    ("连接", "{title}怎么连接"),
    ("登录", "{title}怎么登录"),
    ("使用方法", "{title}怎么使用"),
    ("怎么用", "{title}怎么用"),
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_PAREN_NOISE_RE = re.compile(r"[（(][^（）()]{12,}[）)]")
_MULTISPACE_RE = re.compile(r"\s+")
_REF_RE = re.compile(r"\[\d+\]")
_LEADING_NUM_RE = re.compile(r"^\s*\d+(?:\.\d+)*\s*[、.．]?\s*")


def fetch_html(url: str, *, delay: float = 0.6, retries: int = 4) -> str:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; TJU-VoiceAssistant-Course/1.0)",
                    "Accept-Language": "zh-CN,zh;q=0.9",
                },
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = resp.read().decode("utf-8", "ignore")
            if delay > 0:
                time.sleep(delay)
            return body
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"抓取失败 {url}: {last_err}")


def extract_category_article_urls(cat_slug: str, max_pages: int = 3, delay: float = 0.5) -> List[str]:
    urls: List[str] = []
    seen: set[str] = set()
    pattern = re.compile(rf'href="({re.escape(BASE_URL)}/{re.escape(cat_slug)}/[^"/?#]+)"')
    for page in range(1, max_pages + 1):
        page_url = f"{BASE_URL}/category/{cat_slug}/" if page == 1 else f"{BASE_URL}/category/{cat_slug}/{page}/"
        try:
            page_html = fetch_html(page_url, delay=delay)
        except Exception:
            break
        if "页面没找到" in page_html:
            break
        found_new = 0
        for m in pattern.finditer(page_html):
            u = m.group(1)
            if u not in seen:
                seen.add(u)
                urls.append(u)
                found_new += 1
        if found_new == 0:
            break
    return urls


class _DocContentParser(HTMLParser):
    """提取 <div class="doc_content"> 内的章节标题与纯文本段落，跳过脚本/样式/表格/代码块。"""

    def __init__(self) -> None:
        super().__init__()
        self._in_doc = False
        self._doc_depth = 0
        self._skip_depth = 0
        self._cur_heading = "概述"
        self._in_heading = False
        self._in_para = False
        self._buf: List[str] = []
        self.sections: List[Tuple[str, List[str]]] = [("概述", [])]

    def _flush_text(self) -> str:
        text = "".join(self._buf)
        self._buf.clear()
        text = html_lib.unescape(text)
        text = _URL_RE.sub("", text)
        text = _REF_RE.sub("", text)
        text = _MULTISPACE_RE.sub(" ", text).strip()
        return text

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        if not self._in_doc:
            if tag == "div" and "doc_content" in cls.split():
                self._in_doc = True
                self._doc_depth = 1
            return

        if tag == "div":
            self._doc_depth += 1

        if tag in ("script", "style", "table", "pre", "code", "figure", "svg", "noscript"):
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        if tag in ("h1", "h2", "h3", "h4"):
            self._in_heading = True
            self._buf.clear()
        elif tag in ("p", "li"):
            self._in_para = True
            self._buf.clear()

    def handle_endtag(self, tag: str) -> None:
        if not self._in_doc:
            return
        if tag in ("script", "style", "table", "pre", "code", "figure", "svg", "noscript"):
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth == 0:
            if tag in ("h1", "h2", "h3", "h4") and self._in_heading:
                self._in_heading = False
                h = _LEADING_NUM_RE.sub("", self._flush_text()).strip()
                if h:
                    self._cur_heading = h
                    self.sections.append((h, []))
            elif tag in ("p", "li") and self._in_para:
                self._in_para = False
                p = self._flush_text()
                if len(p) >= 12 and not p.startswith(("表格：", "图：", "注：", "参考", "参见")):
                    self.sections[-1][1].append(p)

        if tag == "div":
            self._doc_depth -= 1
            if self._doc_depth <= 0:
                self._in_doc = False

    def handle_data(self, data: str) -> None:
        if self._in_doc and self._skip_depth == 0 and (self._in_heading or self._in_para):
            self._buf.append(data)


def parse_article(url: str, category: str, page_html: str) -> dict | None:
    m_title = re.search(r"<title>(.*?)</title>", page_html, re.S)
    if not m_title:
        return None
    title = html_lib.unescape(m_title.group(1)).strip()
    title = re.sub(r"\s*[-–—]\s*北洋维基.*$", "", title).strip()
    if not title or "页面没找到" in title or _SKIP_TITLE_RE.search(title):
        return None

    parser = _DocContentParser()
    parser.feed(page_html)
    sections = [(h, ps) for h, ps in parser.sections if ps]
    if not sections:
        return None
    return {
        "title": title,
        "category": category,
        "url": url,
        "sections": [{"heading": h, "paragraphs": ps} for h, ps in sections],
    }


def to_spoken_answer(paragraphs: List[str], *, min_chars: int = 24, max_chars: int = 105) -> str:
    """将维基段落提炼为 1–3 个自然分句的口语播报答案（适配 Matcha-Baker 流式合成）。"""
    joined = " ".join(paragraphs)
    joined = _PAREN_NOISE_RE.sub("", joined)
    joined = re.sub(r"\s*([，。！？；：、])\s*", r"\1", joined)
    joined = re.sub(r"([一-龥])\s+([一-龥])", r"\1\2", joined)
    joined = _MULTISPACE_RE.sub(" ", joined).strip()

    # 按中文句末标点切句，累积到合适播报长度
    sents = [s.strip() for s in re.split(r"(?<=[。！？])", joined) if s.strip()]
    out = ""
    for s in sents:
        if any(bad in s for bad in ("见下表", "如下图所示", "点击", "扫码", "二维码", "链接", "附件")):
            continue
        if len(out) + len(s) <= max_chars:
            out += s
            if len(out) >= 55:
                break
        elif not out:
            # 单句偏长时在逗号处截断
            clauses = [c.strip() for c in re.split(r"(?<=[，；])", s) if c.strip()]
            buf = ""
            for c in clauses:
                if len(buf) + len(c) <= max_chars:
                    buf += c
                else:
                    break
            out = buf.rstrip("，；") + "。" if buf else s[:max_chars].rstrip("，；") + "。"
            break
        else:
            break

    out = out.strip()
    if len(out) < min_chars:
        return ""
    if out[-1] not in "。！？":
        out += "。"
    return out


def build_qa_pairs(articles: List[dict]) -> List[dict]:
    pairs: List[dict] = []
    seen_q: set[str] = set()

    for art in articles:
        title = art["title"]
        cat = art["category"]
        url = art["url"]
        sections = art["sections"]

        # 1. 概述 / 主介绍问答
        overview_paras: List[str] = []
        for sec in sections:
            if "概述" in sec["heading"] or "简介" in sec["heading"] or "介绍" in sec["heading"]:
                overview_paras = sec["paragraphs"]
                break
        if not overview_paras:
            overview_paras = sections[0]["paragraphs"]

        ans = to_spoken_answer(overview_paras)
        if ans:
            q = f"介绍一下{title}" if len(title) <= 10 else f"{title}是什么"
            if q not in seen_q:
                seen_q.add(q)
                pairs.append({"question": q, "answer": ans, "category": cat, "url": url})

        # 2. 高价值子章节问答（开放时间 / 预约 / 位置 / 交通 / 办理等）
        for sec in sections:
            heading = sec["heading"]
            for key, tmpl in _USEFUL_HEADING_PATTERNS:
                if key in heading:
                    sub_ans = to_spoken_answer(sec["paragraphs"])
                    if not sub_ans or sub_ans == ans:
                        break
                    sub_q = tmpl.format(title=title)
                    if sub_q not in seen_q:
                        seen_q.add(sub_q)
                        pairs.append({"question": sub_q, "answer": sub_ans, "category": cat, "url": url})
                    break

    return pairs


def extract_hotword_candidates(articles: List[dict], limit: int = 30) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for art in articles:
        t = re.sub(r"[（(].*?[）)]", "", art["title"]).strip()
        # 仅保留 2–7 字纯中文校园专名，适合 sherpa-onnx 热词提权
        if 2 <= len(t) <= 7 and re.fullmatch(r"[一-龥]+", t) and t not in seen:
            seen.add(t)
            out.append(t)
            if len(out) >= limit:
                break
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="定向抓取北洋维基并生成口语化天大校园 QA 候选表")
    parser.add_argument("--max-per-cat", type=int, default=12, help="每个分类最多抓取词条数（默认 12）")
    parser.add_argument("--delay", type=float, default=0.5, help="每次请求间隔秒数（默认 0.5）")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent), help="输出目录")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    articles: List[dict] = []
    seen_urls: set[str] = set()

    for slug, cat_name in DEFAULT_CATEGORIES:
        print(f"[Crawl] 分类：{cat_name} (/category/{slug}/) ...", flush=True)
        urls = extract_category_article_urls(slug, max_pages=2, delay=args.delay)
        picked = 0
        for u in urls:
            if u in seen_urls or picked >= args.max_per_cat:
                continue
            seen_urls.add(u)
            try:
                art_html = fetch_html(u, delay=args.delay)
            except Exception as exc:
                print(f"  [Skip] {u}: {exc}", flush=True)
                continue
            art = parse_article(u, cat_name, art_html)
            if art is not None:
                articles.append(art)
                picked += 1
                print(f"  + {art['title']} ({len(art['sections'])} 节)", flush=True)

    raw_path = out_dir / "peiyang_wiki_raw.jsonl"
    with raw_path.open("w", encoding="utf-8") as fp:
        for art in articles:
            fp.write(json.dumps(art, ensure_ascii=False) + "\n")

    qa_pairs = build_qa_pairs(articles)
    faq_path = out_dir / "peiyang_wiki_faq.csv"
    meta_path = out_dir / "peiyang_wiki_faq_meta.csv"
    with faq_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        for row in qa_pairs:
            writer.writerow([row["question"], row["answer"]])
    with meta_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["id", "category", "question", "answer", "url"])
        for idx, row in enumerate(qa_pairs):
            writer.writerow([idx, row["category"], row["question"], row["answer"], row["url"]])

    hotwords = extract_hotword_candidates(articles, limit=30)
    hw_path = out_dir / "peiyang_hotwords_suggested.txt"
    with hw_path.open("w", encoding="utf-8") as fp:
        for w in hotwords:
            fp.write(" ".join(w) + " :1.8\n")

    print(
        f"\n[Done] 共抓取 {len(articles)} 篇词条 -> 生成 {len(qa_pairs)} 条天大校园口语 QA，"
        f"{len(hotwords)} 条热词建议。\n"
        f"  原始数据：{raw_path}\n"
        f"  问答候选：{faq_path}\n"
        f"  复核明细：{meta_path}\n"
        f"  热词建议：{hw_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
