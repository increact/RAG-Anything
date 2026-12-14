"""Tests for building content blocks straight from text.

Text-like files are cut into content blocks directly, without a PDF render
and an OCR pass in between (after upstream HKUDS/RAG-Anything 1b0e51ad).
Every block is capped in size: the consumer packs blocks into chunks but
never splits one, so an oversized block would become an oversized chunk.
"""
import re

import pytest

parser_mod = pytest.importorskip("raganything.parser")
MineruParser = parser_mod.MineruParser
Parser = parser_mod.Parser

CAP = Parser.TEXT_BLOCK_MAX_CHARS


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


class TestTextToContentBlocks:
    """The block builder: paragraph splitting, headings, line endings."""

    def test_paragraphs_split_on_blank_lines(self):
        blocks = Parser._text_to_content_blocks(
            "First paragraph.\n\nSecond paragraph\nwith a wrapped line.\n",
            is_markdown=False,
        )
        assert [b["text"] for b in blocks] == [
            "First paragraph.",
            "Second paragraph\nwith a wrapped line.",
        ]
        assert all(b["type"] == "text" for b in blocks)
        assert all(b["page_idx"] == 0 for b in blocks)

    def test_crlf_and_cr_line_endings_split_paragraphs(self):
        blocks = Parser._text_to_content_blocks("A.\r\n\r\nB.\r\rC.", is_markdown=False)
        assert [b["text"] for b in blocks] == ["A.", "B.", "C."]

    def test_markdown_headings_get_text_level(self):
        blocks = Parser._text_to_content_blocks(
            "# Title\n\nBody paragraph.\n\n## Section\nSection body.\n###### Deep\n",
            is_markdown=True,
        )
        assert blocks[0] == {
            "type": "text",
            "text": "Title",
            "text_level": 1,
            "page_idx": 0,
        }
        assert "text_level" not in blocks[1]
        assert blocks[2]["text_level"] == 2
        # A heading directly followed by text (no blank line) is still its
        # own block, with the text as a separate paragraph.
        assert blocks[3]["text"] == "Section body."
        assert blocks[4] == {
            "type": "text",
            "text": "Deep",
            "text_level": 6,
            "page_idx": 0,
        }

    def test_plain_text_does_not_read_hash_as_heading(self):
        blocks = Parser._text_to_content_blocks(
            "# not a heading in plain text\n", is_markdown=False
        )
        assert blocks[0]["text"] == "# not a heading in plain text"
        assert "text_level" not in blocks[0]

    @pytest.mark.parametrize("fence", ["```", "~~~"])
    def test_a_comment_inside_a_code_fence_is_not_a_heading(self, fence):
        text = f"# 安裝\n\n{fence}bash\n# install deps\npip install x\n{fence}\n\n## 下一步\n"

        blocks = Parser._text_to_content_blocks(text, is_markdown=True)

        assert [(b["text"], b.get("text_level")) for b in blocks] == [
            ("安裝", 1),
            (f"{fence}bash\n# install deps\npip install x\n{fence}", None),
            ("下一步", 2),
        ]

    def test_a_fence_that_is_never_closed_does_not_hide_later_headings(self):
        text = "# A\n\n```\ncode\n\n# B\n\n## C\n"

        blocks = Parser._text_to_content_blocks(text, is_markdown=True)

        assert [(b["text"], b.get("text_level")) for b in blocks] == [
            ("A", 1),
            ("```\ncode", None),
            ("B", 1),
            ("C", 2),
        ]

    def test_inline_code_at_the_start_of_a_line_opens_no_fence(self):
        text = "```pip install x``` 一行指令\n\n# 下一節\n\n```\n# 註解\n```\n"

        blocks = Parser._text_to_content_blocks(text, is_markdown=True)

        assert [(b["text"], b.get("text_level")) for b in blocks] == [
            ("```pip install x``` 一行指令", None),
            ("下一節", 1),
            ("```\n# 註解\n```", None),
        ]

    def test_blank_text_yields_no_blocks(self):
        assert Parser._text_to_content_blocks("\n\n  \n\t\n", is_markdown=True) == []
        assert Parser._text_to_content_blocks("", is_markdown=False) == []


class TestBlockSizeCap:
    """No block may exceed the cap, and no character may be lost to it."""

    def test_text_without_any_blank_line_is_cut_into_capped_blocks(self):
        line = "這是一行沒有空行分隔的中文內容，用來模擬一份很長的純文字檔。"
        text = "\n".join(f"{i:04d} {line}" for i in range(1500))
        assert len(text) > 50_000

        blocks = Parser._text_to_content_blocks(text, is_markdown=False)

        assert len(blocks) > 40
        assert max(len(b["text"]) for b in blocks) <= CAP
        assert _squash("".join(b["text"] for b in blocks)) == _squash(text)
        # Cut at line ends: every block starts with a line number.
        assert all(re.match(r"^\d{4} ", b["text"]) for b in blocks)

    def test_one_line_longer_than_the_cap_is_cut_at_sentence_ends(self):
        sentence = "第{}句，內容是關於品牌語氣的說明。"
        line = "".join(sentence.format(i) for i in range(400))
        assert "\n" not in line and len(line) > 5 * CAP

        blocks = Parser._text_to_content_blocks(line, is_markdown=False)

        assert max(len(b["text"]) for b in blocks) <= CAP
        assert "".join(b["text"] for b in blocks) == line
        assert all(b["text"].endswith("。") for b in blocks)

    def test_one_line_with_no_sentence_end_is_cut_hard(self):
        line = "x" * (3 * CAP + 17)

        blocks = Parser._text_to_content_blocks(line, is_markdown=True)

        assert [len(b["text"]) for b in blocks] == [CAP, CAP, CAP, 17]
        assert "".join(b["text"] for b in blocks) == line

    def test_text_at_the_cap_is_left_whole(self):
        text = "y" * CAP
        blocks = Parser._text_to_content_blocks(text, is_markdown=False)
        assert [b["text"] for b in blocks] == [text]

    def test_a_long_markdown_table_repeats_its_header_in_every_block(self):
        header = "| 編號 | 名稱 | 備註 |"
        separator = "| --- | --- | --- |"
        rows = [f"| P-{i:04d} | 產品{i} | 第{i}項的說明文字 |" for i in range(600)]
        table = "\n".join([header, separator, *rows])

        blocks = Parser._text_to_content_blocks(table, is_markdown=True)

        assert len(blocks) > 5
        assert max(len(b["text"]) for b in blocks) <= CAP
        seen = []
        for block in blocks:
            lines = block["text"].split("\n")
            assert lines[0] == header
            assert lines[1] == separator
            assert len(lines) > 2
            seen += lines[2:]
        assert seen == rows

    def test_a_table_row_longer_than_the_cap_is_still_cut(self):
        header = "| 編號 | 內容 |"
        separator = "| --- | --- |"
        huge = "| 1 | " + "長" * (2 * CAP) + " |"
        table = "\n".join([header, separator, "| 0 | 短 |", huge, "| 2 | 短 |"])

        blocks = Parser._text_to_content_blocks(table, is_markdown=True)

        assert max(len(b["text"]) for b in blocks) <= CAP
        joined = "".join(b["text"] for b in blocks)
        assert joined.count("長") == 2 * CAP
        assert "| 0 | 短 |" in joined and "| 2 | 短 |" in joined

    def test_a_table_header_wider_than_half_a_block_is_not_repeated(self):
        header = "| " + " | ".join(f"欄位{i}" for i in range(120)) + " |"
        separator = "| " + " | ".join(["---"] * 120) + " |"
        rows = [f"| {i} | 值 |" for i in range(400)]
        assert len(header) > CAP // 2
        table = "\n".join([header, separator, *rows])

        blocks = Parser._text_to_content_blocks(table, is_markdown=True)

        assert max(len(b["text"]) for b in blocks) <= CAP
        joined = "\n".join(b["text"] for b in blocks)
        assert joined.count("欄位119") == 1
        assert sum(len(b["text"]) for b in blocks) <= len(table)
        assert all(row in joined for row in rows)

    def test_a_heading_longer_than_the_cap_is_cut_as_text(self):
        # A file with no line break that happens to start with "# ".
        body = "這是一份沒有換行的文件。" * 500
        blocks = Parser._text_to_content_blocks("# " + body, is_markdown=True)

        assert max(len(b["text"]) for b in blocks) <= CAP
        assert all("text_level" not in b for b in blocks)
        assert "".join(b["text"] for b in blocks) == "# " + body

    def test_a_heading_at_the_cap_is_still_a_heading(self):
        title = "題" * CAP
        blocks = Parser._text_to_content_blocks("## " + title, is_markdown=True)

        assert blocks == [
            {"type": "text", "text": title, "text_level": 2, "page_idx": 0}
        ]

    def test_a_long_run_of_spaces_leaves_no_empty_block(self):
        text = "列A" + " " * (2 * CAP + 500) + "列B"
        blocks = Parser._text_to_content_blocks(text, is_markdown=False)

        assert all(b["text"].strip() for b in blocks)
        joined = "".join(b["text"] for b in blocks)
        assert "列A" in joined and "列B" in joined

    def test_a_custom_cap_is_honoured(self):
        blocks = Parser._text_to_content_blocks(
            "aaaa bbbb.\ncccc dddd.\neeee ffff.", is_markdown=False, max_chars=12
        )
        assert [b["text"] for b in blocks] == ["aaaa bbbb.", "cccc dddd.", "eeee ffff."]


class TestReadTextWithFallback:
    """What the backend lets through: UTF-8, UTF-16 with a BOM, legacy CJK."""

    TRADITIONAL = "產品編號,產品名稱,備註\nP-1001,有機烏龍茶禮盒,中秋節限定包裝\n"
    SIMPLIFIED = "产品编号,产品名称,备注\nP-1001,有机乌龙茶礼盒,中秋节限定包装\n"

    def _read(self, tmp_path, raw: bytes) -> str:
        f = tmp_path / "doc.txt"
        f.write_bytes(raw)
        return Parser._read_text_with_fallback(f)

    def test_utf8(self, tmp_path):
        assert self._read(tmp_path, self.TRADITIONAL.encode("utf-8")) == self.TRADITIONAL

    def test_utf8_bom_is_stripped(self, tmp_path):
        raw = b"\xef\xbb\xbf" + self.TRADITIONAL.encode("utf-8")
        assert self._read(tmp_path, raw) == self.TRADITIONAL

    @pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be"])
    def test_utf16_with_bom(self, tmp_path, encoding):
        bom = {"utf-16-le": b"\xff\xfe", "utf-16-be": b"\xfe\xff"}.get(encoding, b"")
        raw = bom + self.TRADITIONAL.encode(encoding)
        assert self._read(tmp_path, raw) == self.TRADITIONAL

    def test_big5_as_excel_saves_it_on_traditional_chinese_windows(self, tmp_path):
        assert self._read(tmp_path, self.TRADITIONAL.encode("cp950")) == self.TRADITIONAL

    def test_gbk(self, tmp_path):
        assert self._read(tmp_path, self.SIMPLIFIED.encode("gbk")) == self.SIMPLIFIED

    @pytest.mark.parametrize(
        "text, encoding",
        [
            ("茶葉", "cp950"),
            ("茶叶", "gbk"),
            ("涡轮叶片检测报告。", "gbk"),
            ("渦輪葉片檢測報告。", "cp950"),
            ("name,price\nOolong 烏龍茶,388\n", "cp950"),
        ],
    )
    def test_short_legacy_text_is_not_mistaken_for_the_other_encoding(
        self, tmp_path, text, encoding
    ):
        assert self._read(tmp_path, text.encode(encoding)) == text

    @pytest.mark.parametrize(
        "text",
        [
            "深水埗",
            "滙豐銀行",
            "鰂魚涌分店",
            "荃灣綫",
            "我哋嘅產品好好用，喺深水埗同銅鑼灣都有得賣。",
            "分店,地址\n深水埗店,九龍深水埗福華街\n",
        ],
    )
    def test_big5_with_hong_kong_characters(self, tmp_path, text):
        # 埗, 滙, 哋, 嘅, 喺 are in Big5-HKSCS and not in cp950.
        raw = text.encode("big5hkscs")
        with pytest.raises(UnicodeDecodeError):
            raw.decode("cp950")

        assert self._read(tmp_path, raw) == text

    @pytest.mark.parametrize(
        "text",
        ["日语：こんにちは", "α、β、γ 三种", "日本语：はい、そうです。", "面积：120㎡，人数：三人"],
    )
    def test_gbk_with_kana_or_symbols_is_not_read_as_hong_kong_big5(
        self, tmp_path, text
    ):
        # cp950 refuses these bytes; Big5-HKSCS would take them, because it
        # has kana and symbols where GBK has everyday characters (日, 三, 人).
        raw = text.encode("gbk")
        with pytest.raises(UnicodeDecodeError):
            raw.decode("cp950")

        assert self._read(tmp_path, raw) == text

    def test_text_too_short_to_tell_big5_from_gbk_is_read_as_gbk(self, tmp_path):
        # Both bytes pairs are everyday characters in either encoding, so
        # nothing in the file says which it is. GBK is what was tried first
        # before, and stays the answer.
        raw = "價錢".encode("cp950")
        assert raw == "基窥".encode("gbk")

        assert self._read(tmp_path, raw) == "基窥"

    def test_crlf_is_normalised(self, tmp_path):
        assert self._read(tmp_path, b"a\r\nb\rc\n") == "a\nb\nc\n"

    def test_bytes_no_cjk_encoding_accepts_fall_back_to_latin1(self, tmp_path):
        assert self._read(tmp_path, b"caf\xe9 \xff") == "caf\xe9 \xff"


class TestParseTextDirect:
    def test_reads_markdown_into_blocks(self, tmp_path):
        f = tmp_path / "doc.md"
        f.write_text("# 標題\n\n第一段。\n\n第二段。\n", encoding="utf-8")

        blocks = MineruParser().parse_text_direct(f)

        assert [b["text"] for b in blocks] == ["標題", "第一段。", "第二段。"]
        assert blocks[0]["text_level"] == 1

    def test_reads_plain_text_without_headings(self, tmp_path):
        f = tmp_path / "doc.txt"
        f.write_text("# 不是標題\n\n內文。\n", encoding="utf-8")

        blocks = MineruParser().parse_text_direct(f)

        assert [b["text"] for b in blocks] == ["# 不是標題", "內文。"]
        assert all("text_level" not in b for b in blocks)

    def test_writes_the_text_where_the_worker_reads_the_markdown(self, tmp_path):
        src = tmp_path / "upload" / "note.txt"
        src.parent.mkdir()
        src.write_bytes("第一段。\r\n\r\n第二段。".encode("cp950"))
        out = tmp_path / "out"

        MineruParser().parse_text_direct(src, output_dir=str(out))

        assert (out / "note.md").read_text(encoding="utf-8") == "第一段。\n\n第二段。"

    def test_leaves_the_source_alone_when_it_already_is_that_file(self, tmp_path):
        src = tmp_path / "note.md"
        src.write_bytes(b"\xef\xbb\xbf# T\r\n\r\nbody\r\n")
        before = src.read_bytes()

        blocks = MineruParser().parse_text_direct(src, output_dir=str(tmp_path))

        assert src.read_bytes() == before
        assert [b["text"] for b in blocks] == ["T", "body"]

    def test_empty_file_yields_no_blocks(self, tmp_path):
        f = tmp_path / "doc.txt"
        f.write_text("\n\n  \n", encoding="utf-8")
        assert MineruParser().parse_text_direct(f) == []

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            MineruParser().parse_text_direct(tmp_path / "absent.txt")


class TestNoPdfRoundTrip:
    """.md and .txt never touch the PDF path."""

    @pytest.fixture(autouse=True)
    def _forbid_pdf(self, monkeypatch):
        def fail(*args, **kwargs):
            raise AssertionError("text parsing must not render a PDF")

        monkeypatch.setattr(Parser, "convert_text_to_pdf", classmethod(fail))
        monkeypatch.setattr(MineruParser, "parse_pdf", fail)

    def test_parse_document_reads_txt_directly(self, tmp_path):
        f = tmp_path / "doc.txt"
        f.write_text("Direct content.\n", encoding="utf-8")

        blocks = MineruParser().parse_document(f)

        assert blocks == [{"type": "text", "text": "Direct content.", "page_idx": 0}]

    def test_parse_document_reads_md_directly_with_the_worker_arguments(self, tmp_path):
        f = tmp_path / "upload" / "tmpab12cd34.md"
        f.parent.mkdir()
        f.write_text("# 標題\n\n內文。\n", encoding="utf-8")
        out = tmp_path / "out"

        # The arguments the worker passes for every document.
        blocks = MineruParser().parse_document(
            str(f),
            method="auto",
            output_dir=str(out),
            lang="ch",
            device="cpu",
            formula=False,
            table=True,
            backend="pipeline",
        )

        assert [b["text"] for b in blocks] == ["標題", "內文。"]
        assert blocks[0]["text_level"] == 1
        assert (out / "tmpab12cd34.md").read_text(encoding="utf-8") == "# 標題\n\n內文。\n"

    def test_parse_text_file_rejects_a_non_text_extension(self, tmp_path):
        f = tmp_path / "doc.docx"
        f.write_text("not text", encoding="utf-8")
        with pytest.raises(ValueError):
            MineruParser().parse_text_file(f)

    def test_parse_text_file_raises_for_a_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            MineruParser().parse_text_file(tmp_path / "absent.txt")
