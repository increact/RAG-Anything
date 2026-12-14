"""Tests for MineruParser CSV/JSON support.

Verifies the Markdown the two formats are turned into, the content blocks
they are read into (directly: no PDF render, no MinerU subprocess), and that
parse_document routes .csv/.json to the new methods.

Skipped automatically when the raganything package is not importable.
"""
import json
from unittest.mock import patch

import pytest

parser_mod = pytest.importorskip("raganything.parser")
MineruParser = parser_mod.MineruParser
Parser = parser_mod.Parser

CAP = Parser.TEXT_BLOCK_MAX_CHARS


# --- _csv_to_markdown ------------------------------------------------------

def test_csv_to_markdown_basic_table(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("name,age\nAlice,30\nBob,25\n", encoding="utf-8")

    md = MineruParser._csv_to_markdown(csv_path)

    assert md == (
        "| name | age |\n"
        "| --- | --- |\n"
        "| Alice | 30 |\n"
        "| Bob | 25 |\n"
    )


def test_csv_to_markdown_does_not_use_the_file_name(tmp_path):
    # The worker parses a temporary file (tmpab12cd34.csv): its name must
    # not become a heading of the document.
    csv_path = tmp_path / "tmpab12cd34.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")

    assert "tmpab12cd34" not in MineruParser._csv_to_markdown(csv_path)


def test_csv_to_markdown_escapes_pipe(tmp_path):
    csv_path = tmp_path / "pipes.csv"
    csv_path.write_text('col\n"a|b"\n', encoding="utf-8")

    md = MineruParser._csv_to_markdown(csv_path)

    assert "a\\|b" in md


def test_csv_to_markdown_leaves_short_rows_short(tmp_path):
    csv_path = tmp_path / "ragged.csv"
    csv_path.write_text("a,b,c\n1,2\n", encoding="utf-8")

    md = MineruParser._csv_to_markdown(csv_path)

    assert md == "| a | b | c |\n| --- | --- | --- |\n| 1 | 2 |\n"


def test_csv_to_markdown_one_wide_row_does_not_multiply_the_file(tmp_path):
    # Padding every row to the widest one would turn these 12 KB into
    # nine million cells.
    wide = ",".join(["x"] * 3000)
    raw = "a,b,c\n" + wide + "\n" + "y\n" * 3000
    csv_path = tmp_path / "wide.csv"
    csv_path.write_text(raw, encoding="utf-8")

    md = MineruParser._csv_to_markdown(csv_path)

    assert len(md) < 8 * len(raw)
    assert md.count("x") == 3000 and md.count("y") == 3000


def test_csv_to_markdown_keeps_cells_beyond_the_header(tmp_path):
    csv_path = tmp_path / "ragged.csv"
    csv_path.write_text("a,b\n1,2,extra,more\n", encoding="utf-8")

    md = MineruParser._csv_to_markdown(csv_path)

    assert md == (
        "| a | b |  |  |\n"
        "| --- | --- | --- | --- |\n"
        "| 1 | 2 | extra | more |\n"
    )


def test_csv_to_markdown_puts_a_multi_line_cell_on_one_row(tmp_path):
    csv_path = tmp_path / "multiline.csv"
    csv_path.write_text('id,note\n1,"first line\nsecond line"\n', encoding="utf-8")

    md = MineruParser._csv_to_markdown(csv_path)

    assert "| 1 | first line second line |" in md


def test_csv_to_markdown_reads_a_doubled_quote_far_into_the_file(tmp_path):
    # Excel writes a quote inside a cell as two quotes. The first rows have
    # quoted cells and no doubled quote, which is what the format guess sees.
    plain = [f'P-{i:04d},"第{i}號產品","備註, 第{i}項"' for i in range(300)]
    late = 'P-9001,"15"" 顯示器","客人說""很好"", 會再買"'
    multiline = 'P-9002,"鍵盤","第一行\n第二行"'
    csv_path = tmp_path / "export.csv"
    csv_path.write_text(
        "\n".join(["編號,名稱,備註", *plain, late, multiline]) + "\n", encoding="utf-8"
    )

    lines = MineruParser._csv_to_markdown(csv_path).splitlines()

    assert lines[-2] == '| P-9001 | 15" 顯示器 | 客人說"很好", 會再買 |'
    assert lines[-1] == "| P-9002 | 鍵盤 | 第一行 第二行 |"
    assert len(lines) == 2 + 302


def test_csv_to_markdown_reads_a_quoted_cell_after_comma_and_space(tmp_path):
    csv_path = tmp_path / "spaced.csv"
    csv_path.write_text(
        'name, note\nTea, "hot, fresh"\nCake, "sweet, soft"\n', encoding="utf-8"
    )

    md = MineruParser._csv_to_markdown(csv_path)

    assert md == (
        "| name | note |\n"
        "| --- | --- |\n"
        "| Tea | hot, fresh |\n"
        "| Cake | sweet, soft |\n"
    )


def test_csv_to_markdown_of_blank_cells_only_is_empty(tmp_path):
    csv_path = tmp_path / "blank.csv"
    csv_path.write_text("   \n  \n,,\n", encoding="utf-8")

    assert MineruParser._csv_to_markdown(csv_path) == ""


def test_csv_to_markdown_keeps_every_row_after_an_unclosed_quote(tmp_path):
    # The quote swallows the rest of the file into one cell, which is over
    # the csv module's field limit in a file this size.
    rows = [f"{i},第{i}列的備註" for i in range(2, 20002)]
    csv_path = tmp_path / "broken.csv"
    csv_path.write_text(
        "\n".join(["id,note", '1,"unbalanced', *rows]) + "\n", encoding="utf-8"
    )

    lines = MineruParser._csv_to_markdown(csv_path).splitlines()

    assert lines[0] == "| id | note |"
    assert lines[2] == '| 1 | "unbalanced |'
    assert lines[-1] == "| 20001 | 第20001列的備註 |"
    assert len(lines) == 2 + 20001


def test_parse_csv_file_keeps_a_cell_too_long_for_the_csv_module(tmp_path):
    cell = "這個儲存格很長。" * 20000
    csv_path = tmp_path / "huge-cell.csv"
    csv_path.write_text(f"id,note\n1,{cell}\n", encoding="utf-8")

    blocks = MineruParser().parse_csv_file(csv_path)

    assert max(len(b["text"]) for b in blocks) <= CAP
    assert "".join(b["text"] for b in blocks).count("這個儲存格很長。") == 20000


def test_csv_to_markdown_skips_blank_lines(tmp_path):
    csv_path = tmp_path / "gaps.csv"
    csv_path.write_text("a,b\n\n1,2\n\n\n3,4\n", encoding="utf-8")

    md = MineruParser._csv_to_markdown(csv_path)

    assert md.count("\n") == 4


def test_csv_to_markdown_reads_semicolon_separated(tmp_path):
    csv_path = tmp_path / "semi.csv"
    csv_path.write_text("名稱;價格\n烏龍茶;388\n普洱;1280\n", encoding="utf-8")

    md = MineruParser._csv_to_markdown(csv_path)

    assert "| 名稱 | 價格 |" in md
    assert "| 烏龍茶 | 388 |" in md


def test_csv_to_markdown_is_empty_for_an_empty_file(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("", encoding="utf-8")

    assert MineruParser._csv_to_markdown(csv_path) == ""


def test_csv_to_markdown_reads_gbk(tmp_path):
    csv_path = tmp_path / "cn.csv"
    csv_path.write_bytes("姓名,年齡\n王,30\n".encode("gbk"))

    md = MineruParser._csv_to_markdown(csv_path)

    assert "姓名" in md and "年齡" in md and "王" in md


def test_csv_to_markdown_reads_big5(tmp_path):
    csv_path = tmp_path / "hk.csv"
    csv_path.write_bytes("產品名稱,備註\n有機烏龍茶禮盒,中秋節限定包裝\n".encode("cp950"))

    md = MineruParser._csv_to_markdown(csv_path)

    assert "| 產品名稱 | 備註 |" in md
    assert "| 有機烏龍茶禮盒 | 中秋節限定包裝 |" in md


def test_csv_to_markdown_reads_utf16_with_bom(tmp_path):
    csv_path = tmp_path / "unicode.csv"
    csv_path.write_bytes("名稱\t價格\n烏龍茶\t388\n".encode("utf-16"))

    md = MineruParser._csv_to_markdown(csv_path)

    assert "| 名稱 | 價格 |" in md
    assert "| 烏龍茶 | 388 |" in md


# --- _json_to_markdown -----------------------------------------------------

def test_json_to_markdown_pretty_prints_object(tmp_path):
    json_path = tmp_path / "config.json"
    json_path.write_text('{"a":1,"b":[2,3]}', encoding="utf-8")

    md = MineruParser._json_to_markdown(json_path)

    assert md.startswith("```json\n")
    assert md.endswith("\n```\n")
    assert "config" not in md
    assert '"a": 1' in md
    assert '"b": [' in md


def test_json_to_markdown_preserves_unicode(tmp_path):
    json_path = tmp_path / "u.json"
    json_path.write_text('{"name": "咕固顧"}', encoding="utf-8")

    md = MineruParser._json_to_markdown(json_path)

    assert "咕固顧" in md
    assert "\\u" not in md  # ensure_ascii=False


def test_json_to_markdown_rejects_invalid_json(tmp_path):
    json_path = tmp_path / "bad.json"
    json_path.write_text("{not: valid}", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        MineruParser._json_to_markdown(json_path)


# --- parse_csv_file / parse_json_file: read for real, nothing mocked -------

def _no_pdf(*args, **kwargs):
    raise AssertionError("a text-like file must not be rendered to PDF")


def test_parse_csv_file_returns_the_table_as_blocks_and_writes_markdown(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(Parser, "convert_text_to_pdf", classmethod(_no_pdf))
    monkeypatch.setattr(MineruParser, "parse_pdf", _no_pdf)
    csv_path = tmp_path / "upload" / "data.csv"
    csv_path.parent.mkdir()
    csv_path.write_text("h1,h2\nv1,v2\n", encoding="utf-8")
    out = tmp_path / "out"

    blocks = MineruParser().parse_csv_file(csv_path, output_dir=str(out))

    table = "| h1 | h2 |\n| --- | --- |\n| v1 | v2 |"
    assert blocks == [{"type": "text", "text": table, "page_idx": 0}]
    # Where the worker reads the markdown of a parsed document.
    assert (out / "data.md").read_text(encoding="utf-8") == table + "\n"


def test_parse_csv_file_writes_nothing_without_an_output_dir(tmp_path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("h1,h2\nv1,v2\n", encoding="utf-8")

    MineruParser().parse_csv_file(csv_path)

    assert [p.name for p in tmp_path.iterdir()] == ["data.csv"]


def test_parse_csv_file_of_an_empty_file_returns_no_blocks(tmp_path):
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("\n\n", encoding="utf-8")

    assert MineruParser().parse_csv_file(csv_path) == []


def test_parse_csv_file_cuts_a_long_table_into_capped_blocks_with_the_header(tmp_path):
    header = "產品編號,產品名稱,售價,備註"
    rows = [f"P-{i:05d},第{i}號產品,{i * 3},這是第{i}號產品的備註文字" for i in range(3000)]
    csv_path = tmp_path / "catalogue.csv"
    csv_path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")

    blocks = MineruParser().parse_csv_file(csv_path)

    assert len(blocks) > 50
    assert max(len(b["text"]) for b in blocks) <= CAP
    seen = []
    for block in blocks:
        assert block["type"] == "text" and "text_level" not in block
        lines = block["text"].split("\n")
        assert lines[0] == "| 產品編號 | 產品名稱 | 售價 | 備註 |"
        assert lines[1] == "| --- | --- | --- | --- |"
        seen += lines[2:]
    assert seen == [
        f"| P-{i:05d} | 第{i}號產品 | {i * 3} | 這是第{i}號產品的備註文字 |"
        for i in range(3000)
    ]


def test_parse_csv_file_does_not_repeat_a_header_wider_than_a_block(tmp_path):
    # 400 columns: the header alone is longer than a block. Repeating it
    # over every row would multiply the size of the table.
    header = ",".join(f"欄位{i}" for i in range(400))
    rows = [",".join(str(i * j) for j in range(400)) for i in range(300)]
    csv_path = tmp_path / "wide.csv"
    csv_path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    md = MineruParser._csv_to_markdown(csv_path)

    blocks = MineruParser().parse_csv_file(csv_path)

    assert max(len(b["text"]) for b in blocks) <= CAP
    total = sum(len(b["text"]) for b in blocks)
    assert total <= len(md)
    joined = "".join(b["text"] for b in blocks)
    assert joined.count("欄位399") == 1
    assert f"| {299 * 399} |" in joined


def test_parse_json_file_returns_the_json_as_blocks_and_writes_markdown(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(Parser, "convert_text_to_pdf", classmethod(_no_pdf))
    monkeypatch.setattr(MineruParser, "parse_pdf", _no_pdf)
    json_path = tmp_path / "upload" / "spec.json"
    json_path.parent.mkdir()
    json_path.write_text('{"k":"v","n":1}', encoding="utf-8")
    out = tmp_path / "out"

    blocks = MineruParser().parse_json_file(json_path, output_dir=str(out))

    pretty = '{\n  "k": "v",\n  "n": 1\n}'
    assert blocks == [{"type": "text", "text": pretty, "page_idx": 0}]
    assert (out / "spec.md").read_text(encoding="utf-8") == f"```json\n{pretty}\n```\n"


def test_parse_json_file_keeps_every_character_of_a_long_string(tmp_path):
    policy = "".join(f"第{i}條：購買後十四日內憑單據可退換未開封的貨品。" for i in range(120))
    assert len(policy) > 2 * CAP
    json_path = tmp_path / "policy.json"
    json_path.write_text(
        json.dumps({"退換政策": policy, "門市": ["中環", "沙田"]}, ensure_ascii=False),
        encoding="utf-8",
    )

    blocks = MineruParser().parse_json_file(json_path)

    assert max(len(b["text"]) for b in blocks) <= CAP
    joined = "".join(b["text"] for b in blocks)
    assert policy in joined
    assert '"中環"' in joined and '"沙田"' in joined


def _nested(depth: int, leaf):
    data = leaf
    for _ in range(depth):
        data = [data]
    return data


def test_parse_json_file_does_not_indent_deeply_nested_data(tmp_path):
    # Indented, each of the 5,000 values would sit behind 400 spaces.
    data = _nested(200, list(range(5000)))
    raw = json.dumps(data)
    json_path = tmp_path / "deep.json"
    json_path.write_text(raw, encoding="utf-8")

    blocks = MineruParser().parse_json_file(json_path)

    assert max(len(b["text"]) for b in blocks) <= CAP
    joined = "".join(b["text"] for b in blocks)
    assert len(joined) < 2 * len(raw)
    assert json.loads(joined) == data


def test_parse_json_file_writes_data_nested_past_the_depth_limit_on_one_line(tmp_path):
    # Long text under 40 levels: indenting it would not quadruple its size,
    # so only the depth limit applies here.
    data = _nested(40, {"說明": "很長的文字" * 400})
    compact = json.dumps(data, ensure_ascii=False)
    assert len(json.dumps(data, indent=2, ensure_ascii=False)) < 4 * len(compact)
    json_path = tmp_path / "deep-text.json"
    json_path.write_text(compact, encoding="utf-8")

    blocks = MineruParser().parse_json_file(json_path)

    assert "".join(b["text"] for b in blocks) == compact


def test_parse_json_file_does_not_indent_when_indentation_would_dominate(tmp_path):
    # Within the depth limit, but every value is one digit behind 32 spaces.
    data = _nested(15, [1] * 5000)
    raw = json.dumps(data)
    json_path = tmp_path / "padded.json"
    json_path.write_text(raw, encoding="utf-8")

    joined = "".join(b["text"] for b in MineruParser().parse_json_file(json_path))

    assert len(joined) < 2 * len(raw)
    assert json.loads(joined) == data


def test_parse_json_file_indents_ordinary_nesting(tmp_path):
    data = {"門市": [{"地區": "中環", "電話": "2555 0101"}], "層級": {"a": {"b": {"c": 1}}}}
    json_path = tmp_path / "shops.json"
    json_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    blocks = MineruParser().parse_json_file(json_path)

    assert blocks[0]["text"] == json.dumps(data, indent=2, ensure_ascii=False)


def test_parse_json_file_rejects_nesting_the_parser_cannot_follow(tmp_path):
    json_path = tmp_path / "abyss.json"
    json_path.write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        MineruParser().parse_json_file(json_path)


def test_parse_json_file_rejects_invalid_json(tmp_path):
    json_path = tmp_path / "bad.json"
    json_path.write_text("{not: valid}", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        MineruParser().parse_json_file(json_path)


def test_parse_csv_file_raises_for_missing_source(tmp_path):
    parser = MineruParser()
    with pytest.raises(FileNotFoundError):
        parser.parse_csv_file(tmp_path / "nope.csv")


def test_parse_json_file_raises_for_missing_source(tmp_path):
    parser = MineruParser()
    with pytest.raises(FileNotFoundError):
        parser.parse_json_file(tmp_path / "nope.json")


# --- parse_document routing -----------------------------------------------

def test_parse_document_routes_csv(tmp_path):
    csv_path = tmp_path / "r.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")

    parser = MineruParser()
    with patch.object(MineruParser, "parse_csv_file", return_value=[]) as m:
        parser.parse_document(csv_path)
    m.assert_called_once()


def test_parse_document_routes_json(tmp_path):
    json_path = tmp_path / "r.json"
    json_path.write_text('{"a":1}', encoding="utf-8")

    parser = MineruParser()
    with patch.object(MineruParser, "parse_json_file", return_value=[]) as m:
        parser.parse_document(json_path)
    m.assert_called_once()


def test_batch_parser_lists_csv_and_json_as_supported():
    batch_mod = pytest.importorskip("raganything.batch_parser")

    extensions = batch_mod.BatchParser(
        skip_installation_check=True
    ).get_supported_extensions()

    assert {".csv", ".json", ".md", ".txt", ".pdf"} <= set(extensions)


def test_batch_parser_does_not_list_csv_and_json_for_docling():
    # The Docling parser has no branch for them.
    batch_mod = pytest.importorskip("raganything.batch_parser")

    extensions = batch_mod.BatchParser(
        parser_type="docling", skip_installation_check=True
    ).get_supported_extensions()

    assert not {".csv", ".json"} & set(extensions)


def test_parse_document_reads_an_upper_case_extension(tmp_path):
    csv_path = tmp_path / "EXPORT.CSV"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")

    blocks = MineruParser().parse_document(csv_path)

    assert blocks[0]["text"].startswith("| a | b |")
