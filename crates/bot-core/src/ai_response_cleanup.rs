//! Deterministic cleanup for provider-generated assistant responses.

use regex::Regex;
use std::sync::LazyLock;

macro_rules! static_regex {
    ($name:ident, $pattern:literal) => {
        static $name: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new($pattern).ok());
    };
}

static_regex!(GORDO_PREFIX, r"(?i)^\s*gordo\b\s*:\s*");
static_regex!(MARKDOWN_CODE_FENCE, r"(?s)```(?:[^\n`]*)\n?(.*?)```");
static_regex!(MARKDOWN_IMAGE, r"!\[([^\]]*)\]\([^)]*\)");
static_regex!(MARKDOWN_LINK, r"\[([^\]]+)\]\(([^)\s]*)\)");
static_regex!(MARKDOWN_INLINE_CODE, r"`([^`]+)`");
static_regex!(MARKDOWN_HEADER, r"(?m)^\s{0,3}#{2,6}\s+");
static_regex!(MARKDOWN_HRULE, r"(?m)^\s{0,3}(?:-{3,}|\*{3,})\s*$");
static_regex!(MARKDOWN_BLOCKQUOTE, r"(?m)^\s{0,3}>\s?");
static_regex!(MARKDOWN_BULLET, r"(?m)^\s{0,3}[-*]\s+");
// In the emphasis patterns the rest of the span is optional and lazy (`??`), so a
// span of one character ends at its own closing marker. A greedy `?` takes the
// longer match first and runs on to the closing marker of a later span.
static_regex!(
    MARKDOWN_BOLD_STAR,
    r"(^|[^\w])\*\*(\S(?:.*?\S)??)\*\*([^\w]|$)"
);
static_regex!(
    MARKDOWN_BOLD_UNDERSCORE,
    r"(^|[^\w])__(\S(?:.*?\S)??)__([^\w]|$)"
);
static_regex!(
    MARKDOWN_ITALIC_STAR,
    r"(^|[^\w:/])\*([^\s*_](?:.*?[^\s*_])??)\*([^\w]|$)"
);
static_regex!(
    MARKDOWN_ITALIC_UNDERSCORE,
    r"(^|[^\w:/])_([^\s*_](?:.*?[^\s*_])??)_([^\w]|$)"
);

/// Passes over the text for each kind of emphasis marker. One pass is not
/// enough when two spans share the character between them (`*a* *b*`), and
/// each level of a span inside a span of the same kind takes one more pass.
/// Deeper levels keep their markers (for `**`, the passes for `*` strip four
/// more levels first): without a limit, a response written to nest them asks
/// for one pass over the whole text per six characters.
const MAX_EMPHASIS_PASSES: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanupStages {
    pub raw: String,
    pub persona: String,
    pub context: String,
    pub identity: String,
    pub final_text: String,
}

#[must_use]
pub fn cleanup_response(
    response: &str,
    contexts: &[Option<String>],
    user_identity: Option<&str>,
) -> CleanupStages {
    let raw = response.to_owned();
    let persona = remove_gordo_prefix(&raw);
    let context = strip_leading_context(&persona, contexts);
    let identity = strip_user_identity_prefix(&context, user_identity);
    let final_text = strip_markdown_formatting(&clean_duplicate_response(&identity));
    CleanupStages {
        raw,
        persona,
        context,
        identity,
        final_text,
    }
}

#[must_use]
pub fn remove_gordo_prefix(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    text.lines()
        .map(|line| regex_replace_all(&GORDO_PREFIX, line, ""))
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_owned()
}

#[must_use]
pub fn clean_duplicate_response(response: &str) -> String {
    if response.is_empty() {
        return String::new();
    }
    let cleaned = without_repeated_lines(response);
    let mut sentences: Vec<&str> = Vec::new();
    for sentence in cleaned.split(". ") {
        let stripped = sentence.trim();
        if !stripped.is_empty() && sentences.last().copied() != Some(stripped) {
            sentences.push(stripped);
        }
    }
    collapse_double_periods(&sentences.join(". "))
}

/// Trims lines and drops consecutive repeats, keeping single blank lines
/// so paragraphs stay apart.
fn without_repeated_lines(text: &str) -> String {
    let mut lines: Vec<&str> = Vec::new();
    for line in text.split('\n') {
        let stripped = line.trim();
        let repeated = lines.last().copied() == Some(stripped);
        let leading_blank = stripped.is_empty() && lines.is_empty();
        if !repeated && !leading_blank {
            lines.push(stripped);
        }
    }
    while lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

/// Trims lines and keeps at most one blank line between paragraphs.
fn single_blank_lines(text: &str) -> String {
    let mut lines: Vec<&str> = Vec::new();
    for line in text.lines().map(str::trim) {
        if !line.is_empty() || lines.last().is_some_and(|last| !last.is_empty()) {
            lines.push(line);
        }
    }
    lines.join("\n").trim().to_owned()
}

/// Turns an accidental ".." into "." but leaves an ellipsis ("...") alone.
fn collapse_double_periods(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(character) = chars.next() {
        if character != '.' {
            result.push(character);
            continue;
        }
        let mut run = 1;
        while chars.next_if_eq(&'.').is_some() {
            run += 1;
        }
        let kept = if run == 2 { 1 } else { run };
        result.extend(std::iter::repeat_n('.', kept));
    }
    result
}

#[must_use]
pub fn strip_leading_context(response: &str, contexts: &[Option<String>]) -> String {
    let normalized = contexts
        .iter()
        .filter_map(|context| context.as_deref().map(str::trim))
        .filter(|context| !context.is_empty())
        .collect::<Vec<_>>();
    if normalized.is_empty() {
        return response.to_owned();
    }
    let mut trimmed = response.to_owned();
    for _ in 0..normalized.len() {
        let mut changed = false;
        for context in &normalized {
            if starts_with_case_insensitive(&trimmed, context) {
                trimmed = trimmed[context.len()..]
                    .trim_start_matches([' ', '\t', ':', '-', '\n'])
                    .to_owned();
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
    trimmed
}

#[must_use]
pub fn strip_user_identity_prefix(response: &str, user_identity: Option<&str>) -> String {
    let Some(identity) = user_identity
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return response.to_owned();
    };
    if response.is_empty() {
        return String::new();
    }
    let leading_trimmed = response.trim_start();
    if !starts_with_case_insensitive(leading_trimmed, identity) {
        return response.to_owned();
    }
    let after_identity = &leading_trimmed[identity.len()..];
    let after_space = after_identity.trim_start();
    let Some(after_colon) = after_space.strip_prefix(':') else {
        return response.to_owned();
    };
    after_colon.trim_start().to_owned()
}

#[must_use]
pub fn strip_markdown_formatting(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut cleaned = regex_replace_all(&MARKDOWN_CODE_FENCE, text, "$1");
    cleaned = regex_replace_all(&MARKDOWN_IMAGE, &cleaned, "$1");
    // Keep link targets: a cited source is useless without its URL.
    cleaned = regex_replace_all(&MARKDOWN_LINK, &cleaned, "$1 ($2)");
    cleaned = regex_replace_all(&MARKDOWN_INLINE_CODE, &cleaned, "$1");
    cleaned = regex_replace_all(&MARKDOWN_HEADER, &cleaned, "");
    cleaned = regex_replace_all(&MARKDOWN_HRULE, &cleaned, "");
    cleaned = regex_replace_all(&MARKDOWN_BLOCKQUOTE, &cleaned, "");
    cleaned = regex_replace_all(&MARKDOWN_BULLET, &cleaned, "");
    cleaned = replace_until_stable(&MARKDOWN_BOLD_STAR, &cleaned, "$1$2$3");
    cleaned = replace_until_stable(&MARKDOWN_BOLD_UNDERSCORE, &cleaned, "$1$2$3");
    cleaned = replace_until_stable(&MARKDOWN_ITALIC_STAR, &cleaned, "$1$2$3");
    cleaned = replace_until_stable(&MARKDOWN_ITALIC_UNDERSCORE, &cleaned, "$1$2$3");
    single_blank_lines(&cleaned)
}

fn regex_replace_all(pattern: &Option<Regex>, text: &str, replacement: &str) -> String {
    pattern
        .as_ref()
        .map_or(std::borrow::Cow::Borrowed(text), |pattern| {
            pattern.replace_all(text, replacement)
        })
        .into_owned()
}

/// Strips one kind of emphasis marker, in at most `MAX_EMPHASIS_PASSES` passes.
fn replace_until_stable(pattern: &Option<Regex>, text: &str, replacement: &str) -> String {
    let mut current = text.to_owned();
    for _ in 0..MAX_EMPHASIS_PASSES {
        let next = regex_replace_all(pattern, &current, replacement);
        if next == current {
            break;
        }
        current = next;
    }
    current
}

fn starts_with_case_insensitive(value: &str, prefix: &str) -> bool {
    value
        .get(..prefix.len())
        .is_some_and(|candidate| candidate.to_lowercase() == prefix.to_lowercase())
}

#[cfg(test)]
mod tests {
    use super::{
        CleanupStages, clean_duplicate_response, cleanup_response, collapse_double_periods,
        remove_gordo_prefix, strip_leading_context, strip_markdown_formatting,
        strip_user_identity_prefix,
    };

    #[test]
    fn removes_persona_prefixes_duplicates_context_and_identity() {
        assert_eq!(
            remove_gordo_prefix("Gordo: hola\n  gordo : mundo"),
            "hola\nmundo"
        );
        assert_eq!(
            clean_duplicate_response(" hola \nhola\nmundo. mundo. final.."),
            "hola\nmundo. mundo. final."
        );
        assert_eq!(
            strip_leading_context(
                "Contexto uno: contexto dos - respuesta",
                &[
                    Some("contexto uno".to_owned()),
                    Some("contexto dos".to_owned())
                ],
            ),
            "respuesta"
        );
        assert_eq!(
            strip_user_identity_prefix("  @User : respuesta", Some("@user")),
            "respuesta"
        );
        assert_eq!(
            strip_user_identity_prefix("@user sin dos puntos", Some("@user")),
            "@user sin dos puntos"
        );
    }

    #[test]
    fn cleanup_keeps_ellipses_and_paragraphs() {
        assert_eq!(
            collapse_double_periods("ok.. y bueno... o...."),
            "ok. y bueno... o...."
        );
        assert_eq!(
            clean_duplicate_response("\n\nprimero.\n\n\n\nsegundo\nsegundo\n\n"),
            "primero.\n\nsegundo"
        );
        assert_eq!(
            strip_markdown_formatting("uno\n\n\n  dos  \n\n"),
            "uno\n\ndos"
        );
    }

    #[test]
    fn strips_supported_markdown_without_changing_url_underscores() {
        let input = concat!(
            "## Header\n",
            "> **bold** and *italic* and __strong__ and _soft_\n",
            "- `code` [link](https://example.com) ![cat](cat.png)\n",
            "---\n",
            "https://example.com/my_path_value\n",
            "```rust\nlet x = 1;\n```"
        );
        assert_eq!(
            strip_markdown_formatting(input),
            concat!(
                "Header\n",
                "bold and italic and strong and soft\n",
                "code link (https://example.com) cat\n",
                "\n",
                "https://example.com/my_path_value\n",
                "let x = 1;"
            )
        );
    }

    #[test]
    fn emphasis_spans_that_share_a_separator_are_all_stripped() {
        // The first pass takes the space after a span, so the next span waits for a second pass.
        assert_eq!(
            strip_markdown_formatting("*a* *b* *c* *d*, _e_ _f_ _g_"),
            "a b c d, e f g"
        );
        assert_eq!(
            strip_markdown_formatting("**a** **b** **c**, __d__ __e__ __f__"),
            "a b c, d e f"
        );
        assert_eq!(strip_markdown_formatting("***both***"), "both");
    }

    #[test]
    fn a_span_of_one_character_ends_at_its_own_marker() {
        assert_eq!(
            strip_markdown_formatting("**A** o **B**, __C__ o __D__"),
            "A o B, C o D"
        );
        assert_eq!(
            strip_markdown_formatting("*x* + *y* = 5, _i_ y _j_"),
            "x + y = 5, i y j"
        );
        // Longer spans on one line were already kept apart.
        assert_eq!(
            strip_markdown_formatting("**uno** y **dos**, *tres* y *cuatro*"),
            "uno y dos, tres y cuatro"
        );
    }

    #[test]
    fn nested_emphasis_is_stripped_down_to_the_pass_limit() {
        // Each pass strips one level: `depth` opening markers, then as many closing ones.
        let nested = |open: &str, close: &str, depth: usize| {
            format!("{}x{}", open.repeat(depth), close.repeat(depth))
        };
        // The passes for `*` also strip what is left of `**`, two passes for
        // each level, so its markers stay from the thirteenth level on.
        assert_eq!(
            strip_markdown_formatting(&nested("**a ", " a**", 12)),
            nested("a ", " a", 12)
        );
        assert_eq!(
            strip_markdown_formatting(&nested("**a ", " a**", 13)),
            format!("{}**a x{} a**", "a ".repeat(12), " a".repeat(12))
        );
        for (open, close) in [("*a ", " a*"), ("_a ", " a_"), ("__a ", " a__")] {
            assert_eq!(
                strip_markdown_formatting(&nested(open, close, 8)),
                nested("a ", " a", 8),
                "{open}"
            );
            // The ninth level keeps its markers: the innermost opening one and the last closing one.
            assert_eq!(
                strip_markdown_formatting(&nested(open, close, 9)),
                format!("{}{open}x{}{close}", "a ".repeat(8), " a".repeat(8)),
                "{open}"
            );
        }
    }

    #[test]
    fn returns_all_cleanup_stages() {
        assert_eq!(
            cleanup_response(
                "Gordo: CONTEXT: @User: **answer**\nanswer",
                &[Some("context".to_owned())],
                Some("@user"),
            ),
            CleanupStages {
                raw: "Gordo: CONTEXT: @User: **answer**\nanswer".to_owned(),
                persona: "CONTEXT: @User: **answer**\nanswer".to_owned(),
                context: "@User: **answer**\nanswer".to_owned(),
                identity: "**answer**\nanswer".to_owned(),
                final_text: "answer\nanswer".to_owned(),
            }
        );
    }

    #[test]
    fn empty_and_missing_inputs_are_identities() {
        assert_eq!(remove_gordo_prefix(""), "");
        assert_eq!(clean_duplicate_response(""), "");
        assert_eq!(strip_markdown_formatting(""), "");
        assert_eq!(strip_leading_context("answer", &[]), "answer");
        assert_eq!(strip_user_identity_prefix("answer", None), "answer");
    }

    #[test]
    fn context_and_identity_stripping_stop_at_the_first_non_match() {
        assert_eq!(
            strip_leading_context("hola", &[None, Some("  ".to_owned())]),
            "hola"
        );
        assert_eq!(
            strip_leading_context(
                "Contexto: resto contexto",
                &[Some("contexto".to_owned()), Some("otro".to_owned())]
            ),
            "resto contexto"
        );
        assert_eq!(strip_user_identity_prefix("", Some("Ana")), "");
        assert_eq!(
            strip_user_identity_prefix("Beto: hola", Some("Ana")),
            "Beto: hola"
        );
    }

    #[test]
    fn repeated_and_empty_sentences_are_dropped_and_empty_contexts_are_ignored() {
        assert_eq!(
            super::clean_duplicate_response("Hola. Hola. Chau"),
            "Hola. Chau"
        );
        assert_eq!(
            super::clean_duplicate_response("Hola. . Chau"),
            "Hola. Chau"
        );
        assert_eq!(super::strip_leading_context("hola", &[]), "hola");
        assert_eq!(
            super::strip_leading_context("", &[Some("ctx".to_owned())]),
            ""
        );
    }
}
