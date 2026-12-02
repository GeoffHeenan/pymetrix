"""The R parser against R's grammar (``?Syntax``, *R Language Definition*): each corner the design note lists
(docs/design/r-translator.md, section 2), written as the tree R's parser gives, by hand. The comparison with R's own
``getParseData`` is the validation workflow's (not built yet: no R here)."""

from __future__ import annotations

import pytest

from pymetrix_r import parse_r
from pymetrix_r.parse import RParseError, show, tokenize


def tree(text: str) -> str:
    program = parse_r(text)
    assert len(program.statements) == 1, [s.text for s in program.statements]
    st = program.statements[0]
    assert not st.problem, st.problem
    return show(st.node)


@pytest.mark.parametrize("text, expected", [
    # precedence: -2^2 is -4, -1:2 is (-1):2, ^ to the right, %op% above * and /
    ("-2^2", "(- (^ 2 2))"),
    ("-1:2", "(: (- 1) 2)"),
    ("2^3^2", "(^ 2 (^ 3 2))"),
    ("a * b %in% c", "(* a (%in% b c))"),
    ("a + b * c", "(+ a (* b c))"),
    ("!x == y", "(! (== x y))"),
    ("a & b | c", "(| (& a b) c)"),
    ("x[1]^2", "(^ ([ x 1) 2)"),
    ("d$x[2]", "([ ($ d x) 2)"),
    # assignment: to the right, <<-, = and <- grouping to the right
    ("10 -> w", "(-> w 10)"),
    ("x <- y <- 2", "(<- x (<- y 2))"),
    ("x <<- 1", "(<<- x 1)"),
    ("f(a = 1, b)", "(call f a=1 b)"),
    # formulas: ~ unary and binary, below | so that y ~ x | g groups x | g
    ("y ~ x + log(z) + factor(g)", "(~ y (+ (+ x (call log z)) (call factor g)))"),
    ("~ g", "(~ g)"),
    ("y ~ x | fe", "(~ y (| x fe))"),
    ("y ~ x - 1", "(~ y (- x 1))"),
    # pipes, the placeholder and the lambda (R 4.1, 4.2)
    ("d |> f(x = _)", "(|> d (call f x=_))"),
    ("d %>% filter(a > 1) %>% mutate(b = 2)", "(%>% (%>% d (call filter (> a 1))) (call mutate b=2))"),
    ("\\(x) x + 1", "(function (x) (+ x 1))"),
    # names: backticks, :: and :::, $ and @, [[ ]], empty arguments
    ("`my var` <- 3", "(<- my var 3)"),
    ("fixest::feols(y ~ x, d)", "(call fixest::feols (~ y x) d)"),
    ("stats:::lag(x)", "(call stats:::lag x)"),
    ("m@slot", "(@ m slot)"),
    ('d[["y"]]', "([[ d 'y')"),
    ("d[, 1]", "([ d _ 1)"),
    ("d[d$x > 0, ]", "([ d (> ($ d x) 0) _)"),
    # strings: raw strings (R 4.0), escapes
    ('r"(C:\\path)"', "'C:\\\\path'"),
    ("'a\\'b'", "\"a'b\""),
    # numbers and constants
    ("c(1L, 2.5e3, 0x10, .5, TRUE, NA_real_, Inf)", "(call c 1L 2.5e3 0x10 .5 TRUE NA_real_ Inf)"),
    # control flow, functions and blocks
    ("function(x, k = 2) { x + k }", "(function (x k=2) {(+ x k)})"),
    ("if (a) b else c", "(if a b c)"),
    ("for (i in 1:3) print(i)", "(for i (: 1 3) (call print i))"),
    ("while (x < 3) x <- x + 1", "(while (< x 3) (<- x (+ x 1)))"),
    ("{\n  if (a) b\n  else c\n}", "{(if a b c)}"),
])
def test_trees(text: str, expected: str) -> None:
    assert tree(text) == expected


def test_newlines_end_an_expression_unless_a_bracket_is_open_or_an_operator_ends_the_line() -> None:
    p = parse_r("x <- f(a,\n  b)\ny <- x +\n  1\nz <- 2\n")
    assert [(s.line, s.last_line) for s in p.statements] == [(1, 2), (3, 4), (5, 5)]
    assert show(p.statements[1].node) == "(<- y (+ x 1))"


def test_else_on_the_next_line_is_an_error_at_the_top_level_only() -> None:
    p = parse_r("if (x)\n  y\nelse z\nw <- 1\n")
    assert [bool(s.problem) for s in p.statements] == [False, True, False]
    assert "else" in p.statements[1].problem
    assert show(p.statements[2].node) == "(<- w 1)"


def test_an_error_is_recovered_at_the_next_line() -> None:
    p = parse_r("a <- 1\nb <- (2 +\nc <- 3\n")
    assert p.statements[0].problem == ""
    assert p.statements[-1].problem  # the open bracket runs to the end: one statement in error, covering its lines
    assert p.statements[-1].last_line >= 2


def test_comments_are_kept_by_line_and_not_in_the_statements() -> None:
    p = parse_r("# head\nx <- 1  # one\ny <- '#not a comment'\n")
    assert p.comments == {1: "head", 2: "one"}
    assert [s.text for s in p.statements] == ["x <- 1", "y <- '#not a comment'"]


def test_positions() -> None:
    tokens, _ = tokenize("x <- 1\n  y")
    assert [(t.text, t.line, t.col) for t in tokens if t.kind != "newline"][:4] == [("x", 1, 1), ("<-", 1, 3), ("1", 1, 6), ("y", 2, 3)]


def test_a_string_that_does_not_end_is_an_error_row_with_its_lines() -> None:
    p = parse_r("a <- 1\nb <- 'open\nc <- 2\n")
    assert show(p.statements[0].node) == "(<- a 1)"
    assert p.statements[1].problem and p.statements[1].line == 2


def test_the_parse_is_deterministic() -> None:
    text = "d <- read.csv('x.csv') %>% mutate(y = log(x))\nm <- lm(y ~ x, data = d)\n"
    assert [show(s.node) for s in parse_r(text).statements] == [show(s.node) for s in parse_r(text).statements]


def test_parse_error_is_a_pymetrix_error() -> None:
    from pymetrix.errors import PyMetrixError

    assert issubclass(RParseError, PyMetrixError)
