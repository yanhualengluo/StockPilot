"""Produce a draft for operator review. Never publishes or contacts external services."""

import argparse
import base64
import json
import re
from io import BytesIO

import pypdfium2 as pdf


def blocks(text, size=480):
    while len(text) > size:
        boundary = max(text.rfind(stop, 0, size) for stop in ("。", "！", "\n"))
        cut = boundary + 1 if boundary >= size // 2 else size
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


def draft(path, model, edition, source, *, vision=False):
    guides = []
    with pdf.PdfDocument(path) as doc:
        for page_no, page in enumerate(doc, 1):
            text_page = page.get_textpage()
            text = text_page.get_text_bounded().strip()
            text_page.close()
            if vision:
                from stockpilot.inference import ml

                data = BytesIO()
                scale = min(2, 1600 / max(page.get_size()))
                page.render(scale=scale).to_pil().convert("RGB").save(data, format="JPEG", quality=90)
                caption = ml("describe", image=base64.b64encode(data.getvalue()).decode(), page=True)
                text = (text + "\n图示转录（待校对） " + caption).strip()
            page.close()
            if not text:
                raise ValueError(f"第 {page_no} 页没有文本，请启用 --vision 或人工转录")
            text = re.sub(r"[ \t]+", " ", text.replace("\r", ""))
            for i, body in enumerate(blocks(text), 1):
                guides.append(
                    {
                        "model": model,
                        "edition": edition,
                        "source": source,
                        "page": page_no,
                        "section": str(i),
                        "title": body.splitlines()[0][:60],
                        "body": body,
                    }
                )
    # A human must check pagination, captions and section boundaries before intake.
    return {"guides": guides, "review_required": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    for arg in ("model", "edition", "source"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--vision", action="store_true")
    print(json.dumps(draft(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
