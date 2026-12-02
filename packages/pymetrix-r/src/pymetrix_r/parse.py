"""The R parser: tokens, a Pratt parser for R's grammar, positions, and recovery at the next top-level line
(docs/design/r-translator.md, section 2, option A).

Written from *R Language Definition* and ``?Syntax``; no R is needed. ``parse_r(text)`` gives a ``Program``: the
text, its lines, its top-level statements (each a ``Node`` tree with its first and last line, or an error with the
reason) and each line's comment, which the script keeps.

Operator precedence, lowest first (``?Syntax``)::

    ?  =  <- <<-  -> ->>  ~  || |  && &  !  comparisons  + -  * /  %any% |>  :  unary + -  ^  $ @  [ [[ (  :: :::

``=`` and ``<-`` group to the right, ``^`` too; ``-2^2`` is -4 and ``-1:2`` is (-1):2. A newline ends an expression
unless a bracket (``(`` or ``[``) is open or the line ends in a binary operator; inside braces each line is a
statement, and an ``else`` may start the next line (at the top level that is an error, as in R).

A node's ``kind``:

- ``num``, ``str``, ``name`` (``value`` the text: a backticked name without its backticks), ``const`` (``TRUE``,
  ``FALSE``, ``NULL``, ``NA``, ``NA_real_``, ``Inf``, ``NaN`` ...);
- ``call``: ``fn`` the function (a node), ``args`` a list of ``Arg`` (``name`` or None, ``value`` or None for an
  empty argument as in ``d[, 1]``);
- ``index`` (``x[...]``) and ``index2`` (``x[[...]]``): ``obj`` and ``args``;
- ``dollar`` (``x$y``) and ``at`` (``x@y``): ``obj`` and ``value`` (the name);
- ``ns``: ``value`` the package, ``name`` the function, ``op`` ``::`` or ``:::``;
- ``binop``: ``op``, ``left``, ``right`` (``~`` with no left side is a ``unary``); ``unary``: ``op``, ``operand``;
- ``assign``: ``op`` (``<-``, ``<<-``, ``=``; ``->`` and ``->>`` are turned round, with ``op`` kept), ``target``,
  ``value``;
- ``function``: ``params`` (``Arg``: name and default), ``body``; ``block`` (``{ }``): ``body`` a list;
  ``paren``: ``operand``; ``if``: ``cond``, ``then``, ``orelse``; ``for``: ``var``, ``seq``, ``body``;
  ``while``: ``cond``, ``body``; ``repeat``: ``body``; ``break`` and ``next``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pymetrix.errors import PyMetrixError

__all__ = ["Arg", "Node", "Program", "RParseError", "RStatement", "parse_r", "show", "tokenize"]

CONSTANTS = frozenset({"TRUE", "FALSE", "T", "F", "NULL", "NA", "NA_real_", "NA_integer_", "NA_character_", "Inf", "NaN"})
KEYWORDS = frozenset({"if", "else", "for", "in", "while", "repeat", "function", "break", "next"})


class RParseError(PyMetrixError):
    """A line of R that does not parse: ``line`` and ``col`` (from 1) say where."""

    def __init__(self, message: str, line: int, col: int = 0) -> None:
        super().__init__(message)
        self.line, self.col = line, col


@dataclass(frozen=True)
class Token:
    kind: str  # num, str, name, op, newline, end
    text: str
    line: int
    col: int
    end_line: int = 0


@dataclass
class Arg:
    """An argument of a call (or a parameter of a function): its ``name`` (None for a positional one) and ``value``
    (None for an empty argument, ``d[, 1]``, or a parameter without a default)."""

    name: str | None
    value: Any


@dataclass
class Node:
    """A node of the tree: its ``kind``, ``line`` and ``col`` (from 1), and its parts by kind (the module's
    docstring)."""

    kind: str
    line: int
    col: int
    value: Any = None
    op: str = ""
    left: Any = None
    right: Any = None
    operand: Any = None
    fn: Any = None
    obj: Any = None
    args: list[Arg] = field(default_factory=list)
    params: list[Arg] = field(default_factory=list)
    body: Any = None
    cond: Any = None
    then: Any = None
    orelse: Any = None
    var: str = ""
    seq: Any = None
    target: Any = None
    name: str = ""
    end_line: int = 0

    # the target of an assignment and its value; a call's argument by name or position

    def arg(self, name: str | None = None, position: int | None = None) -> Any:
        """A call's argument by ``name``, else the ``position``-th one without a name (from 0); None when absent."""
        if name is not None:
            for a in self.args:
                if a.name == name:
                    return a.value
        if position is not None:
            unnamed = [a for a in self.args if a.name is None]
            if position < len(unnamed):
                return unnamed[position].value
        return None

    @property
    def fn_name(self) -> str:
        """A call's function as a name: ``lm``, ``fixest::feols`` as ``feols`` ('' for a function that is not a name)."""
        if self.kind != "call" or self.fn is None:
            return ""
        if self.fn.kind == "name":
            return self.fn.value
        if self.fn.kind == "ns":
            return self.fn.name
        return ""

    @property
    def package(self) -> str:
        """A call's package when written ``pkg::f`` ('' otherwise)."""
        return self.fn.value if self.kind == "call" and self.fn is not None and self.fn.kind == "ns" else ""


@dataclass(frozen=True)
class RStatement:
    """A top-level statement: its ``text`` (comments out), its first and last ``line``, and its tree (``node``), or
    ``problem``, why it does not parse."""

    text: str
    line: int
    last_line: int
    node: Any = None
    problem: str = ""


@dataclass(frozen=True)
class Program:
    """An R script read: its text, lines, statements and each line's comment (by line, without the ``#``)."""

    source: str
    lines: tuple[str, ...]
    statements: tuple[RStatement, ...]
    comments: dict[int, str] = field(default_factory=dict)


# -- tokens ------------------------------------------------------------------------------------------------------------

_OPS = ["<<-", "->>", "|>", "%%", "::", ":::", "<-", "->", "<=", ">=", "==", "!=", "&&", "||", "[[", "**",
        "+", "-", "*", "/", "^", "<", ">", "!", "&", "|", "~", "?", ":", "=", "$", "@", "(", ")", "{", "}", "[", "]",
        ",", ";", "\\"]
_OPS.sort(key=len, reverse=True)
_NUMBER = re.compile(r"0[xX][0-9a-fA-F]+L?|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[Li]?")
_NAME = re.compile(r"(?:[A-Za-z]|\.(?![0-9]))[A-Za-z0-9._]*|\.")
_RAW = re.compile(r"[rR](['\"])(-*)([\[({])")
_CLOSE = {"(": ")", "[": "]", "{": "}"}


def tokenize(text: str) -> tuple[list[Token], dict[int, str]]:
    """The tokens of R text (with ``newline`` tokens) and the comments by line. Raises ``RParseError`` for a string
    that does not end or a character R does not know."""
    tokens: list[Token] = []
    comments: dict[int, str] = {}
    i, line, col0 = 0, 1, 0  # col0: the offset where the line starts
    n = len(text)
    while i < n:
        c = text[i]
        col = i - col0 + 1
        if c == "\n":
            tokens.append(Token("newline", "\n", line, col))
            i += 1
            line += 1
            col0 = i
            continue
        if c in " \t\r\f":
            i += 1
            continue
        if c == "#":
            j = text.find("\n", i)
            j = n if j < 0 else j
            comments[line] = text[i + 1:j].strip()
            i = j
            continue
        raw = _RAW.match(text, i)
        if raw:
            quote, dashes, open_ = raw.groups()
            end = _CLOSE[open_] + dashes + quote
            j = text.find(end, raw.end())
            if j < 0:
                raise RParseError("a raw string that does not end", line, col)
            body = text[raw.end():j]
            tokens.append(Token("str", body, line, col, line + body.count("\n")))
            line += body.count("\n")
            if "\n" in body:
                col0 = raw.end() + body.rfind("\n") + 1
            i = j + len(end)
            continue
        if c in "'\"":
            j, out = i + 1, []
            while j < n and text[j] != c:
                if text[j] == "\\" and j + 1 < n:
                    esc = text[j + 1]
                    out.append({"n": "\n", "t": "\t", "\\": "\\", "'": "'", '"': '"', "0": "\0"}.get(esc, "\\" + esc))
                    j += 2
                    continue
                out.append(text[j])
                j += 1
            if j >= n:
                raise RParseError("a string that does not end", line, col)
            body = "".join(out)
            start_line = line
            line += text[i:j].count("\n")
            if "\n" in text[i:j]:
                col0 = i + text[i:j].rfind("\n") + 1
            tokens.append(Token("str", body, start_line, col, line))
            i = j + 1
            continue
        if c == "`":
            j = text.find("`", i + 1)
            if j < 0:
                raise RParseError("a backticked name that does not end", line, col)
            tokens.append(Token("qname", text[i + 1:j], line, col))
            i = j + 1
            continue
        m = _NUMBER.match(text, i)
        if m and (c.isdigit() or (c == "." and i + 1 < n and text[i + 1].isdigit())):
            tokens.append(Token("num", m.group(), line, col))
            i = m.end()
            continue
        m = _NAME.match(text, i)
        if m and (c.isalpha() or c == "."):
            tokens.append(Token("name", m.group(), line, col))
            i = m.end()
            continue
        if c == "_" and not (i + 1 < n and (text[i + 1].isalnum() or text[i + 1] in "._")):
            tokens.append(Token("name", "_", line, col))  # the placeholder of |> (R 4.2)
            i += 1
            continue
        if c == "%":
            j = text.find("%", i + 1)
            if j < 0 or "\n" in text[i:j]:
                raise RParseError("a %op% operator that does not end", line, col)
            tokens.append(Token("op", text[i:j + 1], line, col))
            i = j + 1
            continue
        for op in _OPS:
            if text.startswith(op, i):
                tokens.append(Token("op", op, line, col))
                i += len(op)
                break
        else:
            raise RParseError(f"{c!r} is not R", line, col)
    tokens.append(Token("end", "", line, i - col0 + 1))
    return tokens, comments


# -- the parser --------------------------------------------------------------------------------------------------------

_BINARY: dict[str, tuple[int, int]] = {  # op: (left binding power, the right side's)
    "?": (1, 2), "=": (3, 2), "<-": (5, 4), "<<-": (5, 4), "->": (6, 7), "->>": (6, 7), "~": (8, 9),
    "||": (10, 11), "|": (10, 11), "&&": (12, 13), "&": (12, 13),
    "==": (16, 17), "!=": (16, 17), "<": (16, 17), ">": (16, 17), "<=": (16, 17), ">=": (16, 17),
    "+": (18, 19), "-": (18, 19), "*": (20, 21), "/": (20, 21), "|>": (22, 23), "%%": (22, 23), ":": (24, 25),
    "^": (28, 27), "**": (28, 27),
}
_NOT, _UNARY_MINUS, _TILDE = 14, 26, 9
_POSTFIX = 30  # ( [ [[ $ @


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.t = tokens
        self.i = 0
        self.depth: list[str] = []  # the open brackets: "(" and "[" ignore newlines, "{" does not

    # tokens

    @property
    def tok(self) -> Token:
        return self.t[self.i]

    def skip_newlines(self) -> None:
        while self.tok.kind == "newline":
            self.i += 1

    def peek(self) -> Token:
        if self.depth and self.depth[-1] in ("(", "["):
            self.skip_newlines()
        return self.tok

    def next(self) -> Token:
        tok = self.peek()
        self.i += 1
        return tok

    def at(self, text: str) -> bool:
        tok = self.peek()
        return tok.kind == "op" and tok.text == text

    def expect(self, text: str) -> Token:
        tok = self.peek()
        if not (tok.kind == "op" and tok.text == text):
            raise RParseError(f"expected {text!r}, found {tok.text or 'the end'!r}", tok.line, tok.col)
        self.i += 1
        return tok

    def fail(self, tok: Token, what: str = "") -> RParseError:
        shown = "the end of the line" if tok.kind in ("newline", "end") else repr(tok.text)
        return RParseError(what or f"unexpected {shown}", tok.line, tok.col)

    # expressions

    def expression(self, bp: int = 0) -> Node:
        tok = self.next()
        left = self.prefix(tok)
        while True:
            tok = self.peek()
            if tok.kind != "op":
                break
            op = tok.text
            if op in ("(", "[", "[[", "$", "@") and _POSTFIX > bp:
                left = self.postfix(left)
                continue
            key = "%%" if op.startswith("%") and len(op) > 1 else op
            if key not in _BINARY:
                break
            lbp, rbp = _BINARY[key]
            if lbp <= bp:
                break
            self.i += 1  # peek() left self.i at the operator
            self.skip_newlines()  # a line that ends in a binary operator continues
            right = self.expression(rbp)
            left = self.binary(op, left, right, tok)
        return left

    def binary(self, op: str, left: Node, right: Node, tok: Token) -> Node:
        if op in ("<-", "<<-", "="):
            return Node("assign", left.line, left.col, op=op, target=left, value=right, end_line=self.last_line())
        if op in ("->", "->>"):
            return Node("assign", left.line, left.col, op=op, target=right, value=left, end_line=self.last_line())
        return Node("binop", left.line, left.col, op="^" if op == "**" else op, left=left, right=right, end_line=self.last_line())

    def last_line(self) -> int:
        return self.t[max(self.i - 1, 0)].end_line or self.t[max(self.i - 1, 0)].line

    def prefix(self, tok: Token) -> Node:
        if tok.kind == "num":
            return Node("num", tok.line, tok.col, value=tok.text, end_line=tok.line)
        if tok.kind == "str":
            return Node("str", tok.line, tok.col, value=tok.text, end_line=tok.end_line or tok.line)
        if tok.kind == "name":
            word = tok.text
            if word in KEYWORDS:
                return self.keyword(tok)
            if self.at("::") or self.at(":::"):
                op = self.next().text
                name = self.next()
                if name.kind not in ("name", "qname", "str"):
                    raise self.fail(name, f"{op} takes a name after it")
                return Node("ns", tok.line, tok.col, value=word, name=name.text, op=op, end_line=name.line)
            if word in CONSTANTS:
                return Node("const", tok.line, tok.col, value=word, end_line=tok.line)
            return Node("name", tok.line, tok.col, value=word, end_line=tok.line)
        if tok.kind == "qname":  # `a name`: never a keyword or a constant
            return Node("name", tok.line, tok.col, value=tok.text, end_line=tok.line)
        if tok.kind != "op":
            raise self.fail(tok)
        op = tok.text
        if op in ("-", "+"):
            operand = self.expression(_UNARY_MINUS)
            return Node("unary", tok.line, tok.col, op=op, operand=operand, end_line=self.last_line())
        if op == "!":
            operand = self.expression(_NOT)
            return Node("unary", tok.line, tok.col, op=op, operand=operand, end_line=self.last_line())
        if op == "~":
            operand = self.expression(_TILDE)
            return Node("unary", tok.line, tok.col, op="~", operand=operand, end_line=self.last_line())
        if op == "?":
            operand = self.expression(2)
            return Node("unary", tok.line, tok.col, op="?", operand=operand, end_line=self.last_line())
        if op == "(":
            self.depth.append("(")
            inner = self.expression()
            self.expect(")")
            self.depth.pop()
            return Node("paren", tok.line, tok.col, operand=inner, end_line=self.last_line())
        if op == "{":
            return self.block(tok)
        if op == "\\":  # \(x) x + 1, R 4.1's function
            return self.function(tok)
        raise self.fail(tok)

    def keyword(self, tok: Token) -> Node:
        word = tok.text
        if word == "function":
            return self.function(tok)
        if word in ("break", "next"):
            return Node(word, tok.line, tok.col, end_line=tok.line)
        if word == "if":
            self.expect("(")
            self.depth.append("(")
            cond = self.expression()
            self.expect(")")
            self.depth.pop()
            self.skip_newlines()
            then = self.expression()
            orelse = None
            save = self.i
            if self.depth and self.depth[-1] == "{" or self.depth and self.depth[-1] == "(":
                self.skip_newlines()
            if self.tok.kind == "name" and self.tok.text == "else":
                self.i += 1
                self.skip_newlines()
                orelse = self.expression()
            else:
                self.i = save
            return Node("if", tok.line, tok.col, cond=cond, then=then, orelse=orelse, end_line=self.last_line())
        if word == "for":
            self.expect("(")
            self.depth.append("(")
            var = self.next()
            if var.kind != "name":
                raise self.fail(var, "for takes a name: for (i in 1:10)")
            word_in = self.next()
            if not (word_in.kind == "name" and word_in.text == "in"):
                raise self.fail(word_in, "for (name in values)")
            seq = self.expression()
            self.expect(")")
            self.depth.pop()
            self.skip_newlines()
            body = self.expression()
            return Node("for", tok.line, tok.col, var=var.text, seq=seq, body=body, end_line=self.last_line())
        if word == "while":
            self.expect("(")
            self.depth.append("(")
            cond = self.expression()
            self.expect(")")
            self.depth.pop()
            self.skip_newlines()
            body = self.expression()
            return Node("while", tok.line, tok.col, cond=cond, body=body, end_line=self.last_line())
        if word == "repeat":
            self.skip_newlines()
            body = self.expression()
            return Node("repeat", tok.line, tok.col, body=body, end_line=self.last_line())
        raise self.fail(tok, f"{word!r} out of place")

    def function(self, tok: Token) -> Node:
        self.expect("(")
        self.depth.append("(")
        params: list[Arg] = []
        while not self.at(")"):
            name = self.next()
            if name.kind not in ("name", "qname"):
                raise self.fail(name, "a function's parameters are names")
            default = None
            if self.at("="):
                self.next()
                default = self.expression(3)
            params.append(Arg(name.text, default))
            if not self.at(","):
                break
            self.next()
        self.expect(")")
        self.depth.pop()
        self.skip_newlines()
        body = self.expression(2)
        return Node("function", tok.line, tok.col, params=params, body=body, end_line=self.last_line())

    def block(self, tok: Token) -> Node:
        self.depth.append("{")
        body: list[Node] = []
        while True:
            self.skip_newlines()
            while self.at(";"):
                self.next()
                self.skip_newlines()
            if self.at("}"):
                break
            if self.tok.kind == "end":
                raise RParseError("a { that is not closed", tok.line, tok.col)
            body.append(self.expression())
            nxt = self.tok
            if not (nxt.kind == "newline" or (nxt.kind == "op" and nxt.text in (";", "}"))):
                raise self.fail(nxt)
        self.expect("}")
        self.depth.pop()
        return Node("block", tok.line, tok.col, body=body, end_line=self.last_line())

    def arguments(self, close: str) -> list[Arg]:
        args: list[Arg] = []
        if self.at(close) or (close == "]]" and self.at("]")):
            return args
        while True:
            tok = self.peek()
            if tok.kind == "op" and tok.text in (",", close, "]"):
                args.append(Arg(None, None))  # an empty argument: d[, 1]
            else:
                nxt = self.t[self.i + 1] if self.i + 1 < len(self.t) else None
                if tok.kind in ("name", "qname", "str") and nxt is not None and nxt.kind == "op" and nxt.text == "=":
                    self.i += 2
                    if self.at(",") or self.at(close):
                        args.append(Arg(tok.text, None))
                    else:
                        args.append(Arg(tok.text, self.expression(3)))
                else:
                    args.append(Arg(None, self.expression(3)))
            if not self.at(","):
                break
            self.next()
            if self.at(close) or (close == "]]" and self.at("]")):
                args.append(Arg(None, None))
                break
        return args

    def postfix(self, left: Node) -> Node:
        tok = self.next()
        op = tok.text
        if op == "(":
            self.depth.append("(")
            args = self.arguments(")")
            self.expect(")")
            self.depth.pop()
            return Node("call", left.line, left.col, fn=left, args=args, end_line=self.last_line())
        if op == "[[":
            self.depth.append("[")
            args = self.arguments("]]")
            self.expect("]")
            self.expect("]")
            self.depth.pop()
            return Node("index2", left.line, left.col, obj=left, args=args, end_line=self.last_line())
        if op == "[":
            self.depth.append("[")
            args = self.arguments("]")
            self.expect("]")
            self.depth.pop()
            return Node("index", left.line, left.col, obj=left, args=args, end_line=self.last_line())
        name = self.next()  # $ and @: a name, a string or a call's name
        if name.kind not in ("name", "qname", "str"):
            raise self.fail(name, f"{op} takes a name after it")
        return Node("dollar" if op == "$" else "at", left.line, left.col, obj=left, value=name.text, end_line=name.line)


def _statement_text(lines: tuple[str, ...], comments: dict[int, str], first: int, last: int) -> str:
    out = []
    for n in range(first, last + 1):
        raw = lines[n - 1] if n <= len(lines) else ""
        if n in comments:
            raw = _strip_comment(raw)
        out.append(raw.strip())
    return " ".join(x for x in out if x)


def _strip_comment(raw: str) -> str:
    """The line without its comment: the first # outside a string."""
    quote = None
    i = 0
    while i < len(raw):
        c = raw[i]
        if quote:
            if c == "\\":
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in "'\"`":
            quote = c
        elif c == "#":
            return raw[:i]
        i += 1
    return raw


def parse_r(text: str) -> Program:
    """An R script read into top-level statements, each with its tree or why it does not parse; a statement that does
    not parse ends at the next line that starts at the top level, so every line still gets a row."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = tuple(text.split("\n"))
    try:
        tokens, comments = tokenize(text)
    except RParseError as exc:
        return _tokenize_failed(text, lines, exc)
    p = _Parser(tokens)
    statements: list[RStatement] = []
    while True:
        while p.tok.kind == "newline" or (p.tok.kind == "op" and p.tok.text == ";"):
            p.i += 1
        if p.tok.kind == "end":
            break
        start = p.i
        first = p.tok.line
        try:
            node = p.expression()
            nxt = p.tok
            if not (nxt.kind in ("newline", "end") or (nxt.kind == "op" and nxt.text == ";")):
                raise p.fail(nxt)
            last = max(node.end_line or first, first)
            statements.append(RStatement(_statement_text(lines, comments, first, last), first, last, node))
        except RParseError as exc:
            p.depth = []
            p.i = _recover(tokens, start)
            last = max(tokens[p.i - 1].line if p.i > 0 else first, first)
            if tokens[p.i - 1].kind == "newline":
                last = tokens[p.i - 1].line
            where = f" (line {exc.line}, column {exc.col})" if exc.col else ""
            statements.append(RStatement(_statement_text(lines, comments, first, last), first, last, None, f"{exc}{where}"))
    return Program(text, lines, tuple(statements), comments)


def _recover(tokens: list[Token], start: int) -> int:
    """The token after the statement that starts at ``start`` and does not parse: its brackets followed, it ends at a
    newline at the top level."""
    depth = 0
    i = start
    while i < len(tokens) and tokens[i].kind != "end":
        t = tokens[i]
        if t.kind == "op" and t.text in ("(", "[", "[[", "{"):
            depth += 1
        elif t.kind == "op" and t.text in (")", "]", "}"):
            depth = max(depth - 1, 0)
        elif t.kind == "newline" and depth == 0 and i > start:
            return i + 1
        i += 1
    return i


def _tokenize_failed(text: str, lines: tuple[str, ...], exc: RParseError) -> Program:
    """A script whose tokens do not read (a string that does not end): its lines before the problem read again on
    their own, the rest one statement in error."""
    head = "\n".join(lines[:exc.line - 1])
    before = parse_r(head) if exc.line > 1 else Program("", (), ())
    rest = tuple(n for n in range(exc.line, len(lines) + 1) if lines[n - 1].strip())
    statements = list(before.statements)
    if rest:
        statements.append(RStatement(" ".join(lines[n - 1].strip() for n in rest), exc.line, rest[-1], None,
                                     f"{exc} (line {exc.line}, column {exc.col})"))
    return Program(text, lines, tuple(statements), dict(before.comments))


def show(node: Any) -> str:
    """A tree as one line of text, for tests and for reading: ``(<- y (+ x 1))``, ``(call lm (~ y x) data=d)``."""
    if node is None:
        return "_"
    k = node.kind
    if k in ("num", "name", "const"):
        return str(node.value)
    if k == "str":
        return repr(node.value)
    if k == "ns":
        return f"{node.value}{node.op}{node.name}"
    if k == "binop":
        return f"({node.op} {show(node.left)} {show(node.right)})"
    if k == "unary":
        return f"({node.op} {show(node.operand)})"
    if k == "assign":
        return f"({node.op} {show(node.target)} {show(node.value)})"
    if k in ("call", "index", "index2"):
        head = show(node.fn) if k == "call" else f"{'[' if k == 'index' else '[['} {show(node.obj)}"
        parts = [f"{a.name}={show(a.value)}" if a.name is not None else show(a.value) for a in node.args]
        return f"({'call ' if k == 'call' else ''}{head}{''.join(' ' + p for p in parts)})"
    if k in ("dollar", "at"):
        return f"({'$' if k == 'dollar' else '@'} {show(node.obj)} {node.value})"
    if k == "paren":
        return f"(paren {show(node.operand)})"
    if k == "block":
        return "{" + "; ".join(show(b) for b in node.body) + "}"
    if k == "function":
        params = " ".join(p.name if p.value is None else f"{p.name}={show(p.value)}" for p in node.params)
        return f"(function ({params}) {show(node.body)})"
    if k == "if":
        return f"(if {show(node.cond)} {show(node.then)}{' ' + show(node.orelse) if node.orelse is not None else ''})"
    if k == "for":
        return f"(for {node.var} {show(node.seq)} {show(node.body)})"
    if k == "while":
        return f"(while {show(node.cond)} {show(node.body)})"
    if k == "repeat":
        return f"(repeat {show(node.body)})"
    return k
