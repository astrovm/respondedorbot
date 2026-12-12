//! Safe arithmetic evaluator shared by the AI `calculate` tool.

use num_bigint::BigInt;
use num_integer::Integer;

use crate::locale::Locale;

const MAX_SYNTAX_NODES: usize = 200;
const MAX_INTEGER_EXPONENT: u32 = 100_000;
/// About 301,000 decimal digits: room for `999 ** 100000`, and small enough to
/// build and print quickly.
const MAX_INTEGER_BITS: u64 = 1_000_000;
/// 2^52: every finite float at or above this is a whole number.
const WHOLE_FLOAT_FROM: f64 = 4_503_599_627_370_496.0;

#[derive(Debug, Clone, PartialEq)]
enum Number {
    Integer(BigInt),
    Float(f64),
}

impl Number {
    fn as_float(&self) -> Result<f64, CalculationError> {
        match self {
            Self::Integer(value) => value
                .to_string()
                .parse::<f64>()
                .map_err(|_| CalculationError::Invalid),
            Self::Float(value) => Ok(*value),
        }
    }

    fn is_zero(&self) -> bool {
        match self {
            Self::Integer(value) => value == &BigInt::from(0),
            Self::Float(value) => *value == 0.0,
        }
    }

    fn render(self) -> String {
        match self {
            Self::Integer(value) => value.to_string(),
            Self::Float(value) => {
                // Floats from 2^52 up are whole numbers already, and scaling a huge
                // one by 1e8 would overflow to infinity. Infinity and NaN pass through
                // both branches unchanged and print as `inf`, `-inf` and `NaN`.
                let rounded = if value.abs() >= WHOLE_FLOAT_FROM {
                    value
                } else {
                    (value * 100_000_000.0).round() / 100_000_000.0
                };
                if rounded == 0.0 {
                    "0".to_owned()
                } else if rounded.fract() == 0.0 {
                    format!("{rounded:.0}")
                } else {
                    rounded.to_string()
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operator {
    Add,
    Subtract,
    Multiply,
    Divide,
    FloorDivide,
    Modulo,
    Power,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Number(String),
    Operator(Operator),
    LeftParen,
    RightParen,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CalculationError {
    Invalid,
    TooLong,
    Forbidden,
    ZeroDivision,
}

#[must_use]
pub fn calculate_expression(expression: &str, locale: Locale) -> String {
    if expression.is_empty() {
        return localized(
            locale,
            "no se proporciono una expresion",
            "no expression was provided",
        );
    }
    match tokenize(expression).and_then(|tokens| Parser::new(&tokens).parse()) {
        Ok(value) => value.render(),
        Err(CalculationError::Invalid) => match locale {
            Locale::Es => format!("expresión inválida: {expression}"),
            Locale::En => format!("invalid expression: {expression}"),
        },
        Err(CalculationError::TooLong) => localized(
            locale,
            "expresión demasiado larga",
            "expression is too long",
        ),
        Err(CalculationError::Forbidden) => match locale {
            Locale::Es => format!("expresión no permitida: {expression}"),
            Locale::En => format!("expression is not allowed: {expression}"),
        },
        Err(CalculationError::ZeroDivision) => localized(
            locale,
            "no se puede dividir por cero",
            "cannot divide by zero",
        ),
    }
}

fn localized(locale: Locale, spanish: &str, english: &str) -> String {
    match locale {
        Locale::Es => spanish.to_owned(),
        Locale::En => english.to_owned(),
    }
}

fn tokenize(expression: &str) -> Result<Vec<Token>, CalculationError> {
    let chars = expression.chars().collect::<Vec<_>>();
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        match chars[index] {
            value if value.is_whitespace() => index += 1,
            value if value.is_ascii_digit() || value == '.' => {
                // The loop takes the first character too: it is a digit or '.'.
                let start = index;
                while index < chars.len()
                    && (chars[index].is_ascii_digit()
                        || matches!(chars[index], '.' | 'e' | 'E')
                        || (matches!(chars[index], '+' | '-')
                            && matches!(chars.get(index.wrapping_sub(1)), Some('e' | 'E'))))
                {
                    index += 1;
                }
                tokens.push(Token::Number(chars[start..index].iter().collect()));
            }
            '+' => {
                tokens.push(Token::Operator(Operator::Add));
                index += 1;
            }
            '-' => {
                tokens.push(Token::Operator(Operator::Subtract));
                index += 1;
            }
            '*' if chars.get(index + 1) == Some(&'*') => {
                tokens.push(Token::Operator(Operator::Power));
                index += 2;
            }
            '*' => {
                tokens.push(Token::Operator(Operator::Multiply));
                index += 1;
            }
            '/' if chars.get(index + 1) == Some(&'/') => {
                tokens.push(Token::Operator(Operator::FloorDivide));
                index += 2;
            }
            '/' => {
                tokens.push(Token::Operator(Operator::Divide));
                index += 1;
            }
            '%' => {
                tokens.push(Token::Operator(Operator::Modulo));
                index += 1;
            }
            '(' => {
                tokens.push(Token::LeftParen);
                index += 1;
            }
            ')' => {
                tokens.push(Token::RightParen);
                index += 1;
            }
            _ => return Err(CalculationError::Forbidden),
        }
        if tokens.len() > MAX_SYNTAX_NODES {
            return Err(CalculationError::TooLong);
        }
    }
    Ok(tokens)
}

/// Every unary operator and primary consumes a token, so recursion is bounded
/// by the tokenizer's `MAX_SYNTAX_NODES` limit.
struct Parser<'a> {
    tokens: &'a [Token],
    index: usize,
}

impl<'a> Parser<'a> {
    const fn new(tokens: &'a [Token]) -> Self {
        Self { tokens, index: 0 }
    }

    fn parse(mut self) -> Result<Number, CalculationError> {
        let value = self.parse_additive()?;
        if self.index != self.tokens.len() {
            return Err(CalculationError::Invalid);
        }
        Ok(value)
    }

    fn parse_additive(&mut self) -> Result<Number, CalculationError> {
        let mut value = self.parse_multiplicative()?;
        while let Some(operator @ (Operator::Add | Operator::Subtract)) = self.operator() {
            self.index += 1;
            value = apply(operator, value, self.parse_multiplicative()?)?;
        }
        Ok(value)
    }

    fn parse_multiplicative(&mut self) -> Result<Number, CalculationError> {
        let mut value = self.parse_unary()?;
        while let Some(
            operator @ (Operator::Multiply
            | Operator::Divide
            | Operator::FloorDivide
            | Operator::Modulo),
        ) = self.operator()
        {
            self.index += 1;
            value = apply(operator, value, self.parse_unary()?)?;
        }
        Ok(value)
    }

    fn parse_unary(&mut self) -> Result<Number, CalculationError> {
        match self.operator() {
            Some(Operator::Add) => {
                self.index += 1;
                self.parse_unary()
            }
            Some(Operator::Subtract) => {
                self.index += 1;
                negate(self.parse_unary()?)
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Number, CalculationError> {
        let value = self.parse_primary()?;
        if self.operator() == Some(Operator::Power) {
            self.index += 1;
            return apply(Operator::Power, value, self.parse_unary()?);
        }
        Ok(value)
    }

    fn parse_primary(&mut self) -> Result<Number, CalculationError> {
        match self.tokens.get(self.index) {
            Some(Token::Number(raw)) => {
                self.index += 1;
                parse_number(raw)
            }
            Some(Token::LeftParen) => {
                self.index += 1;
                let value = self.parse_additive()?;
                if self.tokens.get(self.index) != Some(&Token::RightParen) {
                    return Err(CalculationError::Invalid);
                }
                self.index += 1;
                Ok(value)
            }
            _ => Err(CalculationError::Invalid),
        }
    }

    fn operator(&self) -> Option<Operator> {
        match self.tokens.get(self.index) {
            Some(Token::Operator(operator)) => Some(*operator),
            _ => None,
        }
    }
}

/// Rejects integers too large to build or print safely.
fn bounded(value: BigInt) -> Result<Number, CalculationError> {
    if value.bits() > MAX_INTEGER_BITS {
        return Err(CalculationError::TooLong);
    }
    Ok(Number::Integer(value))
}

fn parse_number(raw: &str) -> Result<Number, CalculationError> {
    if raw.chars().any(|value| matches!(value, '.' | 'e' | 'E')) {
        raw.parse::<f64>()
            .map(Number::Float)
            .map_err(|_| CalculationError::Invalid)
    } else {
        // Each decimal digit adds over three bits, so this skips parsing
        // literals that could never fit.
        if raw.len() as u64 > MAX_INTEGER_BITS / 3 {
            return Err(CalculationError::TooLong);
        }
        raw.parse::<BigInt>()
            .map_err(|_| CalculationError::Invalid)
            .and_then(bounded)
    }
}

fn negate(value: Number) -> Result<Number, CalculationError> {
    Ok(match value {
        Number::Integer(value) => Number::Integer(-value),
        Number::Float(value) => Number::Float(-value),
    })
}

fn apply(operator: Operator, left: Number, right: Number) -> Result<Number, CalculationError> {
    match operator {
        Operator::Add => integer_or_float(left, right, |a, b| a + b, |a, b| a + b),
        Operator::Subtract => integer_or_float(left, right, |a, b| a - b, |a, b| a - b),
        Operator::Multiply => integer_or_float(left, right, |a, b| a * b, |a, b| a * b),
        Operator::Divide => divide(left, right),
        Operator::FloorDivide => floor_divide(left, right),
        Operator::Modulo => modulo(left, right),
        Operator::Power => power(left, right),
    }
}

fn integer_or_float(
    left: Number,
    right: Number,
    integer: impl FnOnce(BigInt, BigInt) -> BigInt,
    float: impl FnOnce(f64, f64) -> f64,
) -> Result<Number, CalculationError> {
    match (left, right) {
        (Number::Integer(left), Number::Integer(right)) => bounded(integer(left, right)),
        (left, right) => Ok(Number::Float(float(left.as_float()?, right.as_float()?))),
    }
}

fn divide(left: Number, right: Number) -> Result<Number, CalculationError> {
    if right.is_zero() {
        return Err(CalculationError::ZeroDivision);
    }
    Ok(Number::Float(left.as_float()? / right.as_float()?))
}

fn floor_divide(left: Number, right: Number) -> Result<Number, CalculationError> {
    if right.is_zero() {
        return Err(CalculationError::ZeroDivision);
    }
    match (left, right) {
        // Python's `//` rounds toward negative infinity, like `div_floor`.
        (Number::Integer(left), Number::Integer(right)) => {
            Ok(Number::Integer(left.div_floor(&right)))
        }
        (left, right) => Ok(Number::Float(
            (left.as_float()? / right.as_float()?).floor(),
        )),
    }
}

fn modulo(left: Number, right: Number) -> Result<Number, CalculationError> {
    if right.is_zero() {
        return Err(CalculationError::ZeroDivision);
    }
    match (left, right) {
        // Python's `%` takes the sign of the divisor, like `mod_floor`.
        (Number::Integer(left), Number::Integer(right)) => {
            Ok(Number::Integer(left.mod_floor(&right)))
        }
        (left, right) => {
            let left = left.as_float()?;
            let right = right.as_float()?;
            Ok(Number::Float(left - (left / right).floor() * right))
        }
    }
}

fn power(left: Number, right: Number) -> Result<Number, CalculationError> {
    if let (Number::Integer(left), Number::Integer(right)) = (&left, &right)
        && right >= &BigInt::from(0)
    {
        let exponent = right
            .to_string()
            .parse::<u32>()
            .map_err(|_| CalculationError::TooLong)?;
        // The result has at most `bits * exponent` bits, so check before building it.
        if exponent > MAX_INTEGER_EXPONENT
            || left.bits().saturating_mul(u64::from(exponent)) > MAX_INTEGER_BITS
        {
            return Err(CalculationError::TooLong);
        }
        return bounded(left.pow(exponent));
    }
    Ok(Number::Float(left.as_float()?.powf(right.as_float()?)))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// How long an input written to exhaust the calculator may take. The real
    /// answer takes well under a second, and a number of billions of bits
    /// takes hours.
    const HOSTILE_INPUT_DEADLINE: std::time::Duration = std::time::Duration::from_secs(30);

    /// The answer, or `None` when it did not arrive before the deadline. The
    /// calculation runs on its own thread, which ends with the test program.
    fn calculate_before_deadline(expression: &str) -> Option<String> {
        let (answer, received) = std::sync::mpsc::channel();
        let expression = expression.to_owned();
        std::thread::spawn(move || answer.send(calculate_expression(&expression, Locale::En)));
        received.recv_timeout(HOSTILE_INPUT_DEADLINE).ok()
    }

    #[test]
    fn evaluates_precedence_parentheses_powers_and_exact_large_integers() {
        assert_eq!(calculate_expression("2 + 3 * 4", Locale::En), "14");
        assert_eq!(calculate_expression("(2 + 3) * 4", Locale::En), "20");
        assert_eq!(calculate_expression("2 ** 10", Locale::En), "1024");
        // Without spaces, the two-character operators start after index 1.
        assert_eq!(calculate_expression("2**3", Locale::En), "8");
        assert_eq!(calculate_expression("100//3", Locale::En), "33");
        assert_eq!(calculate_expression("2 ** -2", Locale::En), "0.25");
        assert_eq!(
            calculate_expression("100000000000000000000 + 1", Locale::En),
            "100000000000000000001"
        );
    }

    #[test]
    fn matches_python_division_floor_modulo_and_float_rounding() {
        assert_eq!(calculate_expression("5 / 2", Locale::En), "2.5");
        assert_eq!(calculate_expression("-5 // 2", Locale::En), "-3");
        assert_eq!(calculate_expression("5 // -2", Locale::En), "-3");
        assert_eq!(calculate_expression("-5 % 2", Locale::En), "1");
        assert_eq!(calculate_expression("5 % -2", Locale::En), "-1");
        assert_eq!(calculate_expression("1 / 3", Locale::En), "0.33333333");
        assert_eq!(calculate_expression("4 // 2", Locale::En), "2");
        assert_eq!(calculate_expression("5 % 2", Locale::En), "1");
        assert_eq!(calculate_expression("4.0 // 1.5", Locale::En), "2");
        assert_eq!(calculate_expression("5.5 % 2", Locale::En), "1.5");
        assert_eq!(calculate_expression("1.5 + 2.25", Locale::En), "3.75");
        assert_eq!(calculate_expression("3.5 - 1.25", Locale::En), "2.25");
        assert_eq!(calculate_expression("1.5 * 2", Locale::En), "3");
        assert_eq!(calculate_expression("1e3 / 4", Locale::En), "250");
        assert_eq!(calculate_expression("+2", Locale::En), "2");
        assert_eq!(calculate_expression("-1.5", Locale::En), "-1.5");
        assert_eq!(calculate_expression("0.0 / 2", Locale::En), "0");
    }

    #[test]
    fn localizes_missing_invalid_forbidden_zero_and_bounded_inputs() {
        assert_eq!(
            calculate_expression("", Locale::En),
            "no expression was provided"
        );
        assert_eq!(
            calculate_expression("1 +", Locale::Es),
            "expresión inválida: 1 +"
        );
        assert_eq!(
            calculate_expression("open('/tmp/x')", Locale::En),
            "expression is not allowed: open('/tmp/x')"
        );
        assert_eq!(
            calculate_expression("1 / 0", Locale::Es),
            "no se puede dividir por cero"
        );
        assert_eq!(
            calculate_expression("1.0 / 0.0", Locale::En),
            "cannot divide by zero"
        );
        assert_eq!(
            calculate_expression("1 // 0", Locale::En),
            "cannot divide by zero"
        );
        assert_eq!(
            calculate_expression("1 % 0", Locale::En),
            "cannot divide by zero"
        );
        assert_eq!(
            calculate_expression("(1 + 2", Locale::En),
            "invalid expression: (1 + 2"
        );
        assert_eq!(
            calculate_expression("1 2", Locale::En),
            "invalid expression: 1 2"
        );
        assert_eq!(
            calculate_expression(".", Locale::En),
            "invalid expression: ."
        );
        assert_eq!(
            calculate_expression("open('/tmp/x')", Locale::Es),
            "expresión no permitida: open('/tmp/x')"
        );
        assert_eq!(
            calculate_expression(&"1+".repeat(201), Locale::En),
            "expression is too long"
        );
        // Exactly MAX_SYNTAX_NODES tokens: "-(", 98 times "1+", then "1)".
        let longest = format!("-({}1)", "1+".repeat(98));
        assert_eq!(calculate_expression(&longest, Locale::En), "-99");
        assert_eq!(
            calculate_expression(&format!("-{longest}"), Locale::En),
            "expression is too long"
        );
        for expression in ["2 ** 100001", "2 ** 4294967296"] {
            assert_eq!(
                calculate_expression(expression, Locale::En),
                "expression is too long",
                "{expression}"
            );
        }
    }

    #[test]
    fn huge_integer_results_are_rejected_before_they_are_built() {
        // Found by fuzzing: only the exponent was capped, so a power of a power
        // asked for billions of digits and exhausted memory.
        // The first one would have 31.7 billion bits. Its answer must come from
        // the size check and not from the number: a test that waited for the
        // number would never end, so it fails after a deadline instead.
        for expression in [
            "(9 ** 99999) ** 99999",
            "17689273422521900000100000000000000000000000010**90367",
            "(2 ** 99999) * (2 ** 99999) * (2 ** 99999) * (2 ** 99999) * (2 ** 99999) * (2 ** 99999) * (2 ** 99999) * (2 ** 99999) * (2 ** 99999) * (2 ** 99999) * (2 ** 99999)",
            &format!("{} + 1", "9".repeat(400_000)),
        ] {
            // `None` means that no answer came: the deadline passed.
            let start = expression.chars().take(60).collect::<String>();
            assert_eq!(
                calculate_before_deadline(expression).as_deref(),
                Some("expression is too long"),
                "{start}"
            );
        }
        // The largest results still fit.
        assert_eq!(
            calculate_expression("2 ** 100000", Locale::En).len(),
            30_103
        );
        assert_eq!(
            calculate_expression("999 ** 100000", Locale::En).len(),
            299_957
        );
    }

    #[test]
    fn integer_limits_sit_exactly_on_their_bounds() {
        // 2 ** 999999 has exactly the maximum number of bits; one more is too many.
        let nine_powers = "(2 ** 100000) * ".repeat(9);
        assert_eq!(
            calculate_expression(&format!("{nine_powers}(2 ** 99999)"), Locale::En).len(),
            301_030
        );
        assert_eq!(
            calculate_expression(&format!("{nine_powers}(2 ** 100000)"), Locale::En),
            "expression is too long"
        );
        // Literal length is checked before parsing, even when the value is tiny.
        assert_eq!(calculate_expression(&"0".repeat(333_333), Locale::En), "0");
        assert_eq!(
            calculate_expression(&"0".repeat(333_334), Locale::En),
            "expression is too long"
        );
        // The power precheck is conservative: it rejects some results that
        // would fit, instead of building a huge number to find out.
        assert_eq!(
            calculate_expression("1024 ** 95000", Locale::En),
            "expression is too long"
        );
    }

    #[test]
    fn integer_subtraction_and_overflowing_floats_render_exactly() {
        assert_eq!(calculate_expression("10 - 3", Locale::En), "7");
        assert_eq!(calculate_expression("1e308 * 10", Locale::En), "inf");
        assert_eq!(calculate_expression("0 - 1e308 * 10", Locale::En), "-inf");
        assert_eq!(
            calculate_expression("1e308 * 10 - 1e308 * 10", Locale::En),
            "NaN"
        );
    }

    #[test]
    fn finite_floats_near_the_top_of_the_range_are_not_rendered_as_infinity() {
        for (expression, value) in [
            ("2e300", 2e300_f64),
            ("-2e300", -2e300),
            ("1e308", 1e308),
            ("1.7e308", 1.7e308),
            ("0 - 1.7e308", -1.7e308),
            ("1e300 * 3", 3e300),
            ("4503599627370496.0", 4_503_599_627_370_496.0),
        ] {
            assert_eq!(
                calculate_expression(expression, Locale::En),
                format!("{value:.0}"),
                "{expression}"
            );
        }
        assert_eq!(calculate_expression("2e-300", Locale::En), "0");
        assert_eq!(
            calculate_expression("4503599627370495.5", Locale::En),
            "4503599627370495.5"
        );
    }

    proptest! {
        #[test]
        fn integer_arithmetic_is_exact(a in any::<i64>(), b in any::<i64>()) {
            let (wide_a, wide_b) = (i128::from(a), i128::from(b));
            for (operator, expected) in [
                ("+", wide_a + wide_b),
                ("-", wide_a - wide_b),
                ("*", wide_a * wide_b),
            ] {
                prop_assert_eq!(
                    calculate_expression(&format!("({a}) {operator} ({b})"), Locale::En),
                    expected.to_string()
                );
            }
        }

        #[test]
        fn addition_and_multiplication_commute(a in -1_000_000_i64..1_000_000, b in -1_000_000_i64..1_000_000) {
            prop_assert_eq!(
                calculate_expression(&format!("{a}+({b})"), Locale::Es),
                calculate_expression(&format!("{b}+({a})"), Locale::Es)
            );
            prop_assert_eq!(
                calculate_expression(&format!("{a}*({b})"), Locale::Es),
                calculate_expression(&format!("{b}*({a})"), Locale::Es)
            );
        }
    }

    #[test]
    fn exact_negative_division_and_float_powers() {
        assert_eq!(calculate_expression("-6 // 3", Locale::En), "-2");
        assert_eq!(calculate_expression("-7 // 3", Locale::En), "-3");
        assert_eq!(calculate_expression("-6 % 3", Locale::En), "0");
        assert_eq!(calculate_expression("-7 % 3", Locale::En), "2");
        assert_eq!(calculate_expression("2.5 ** 2", Locale::En), "6.25");
    }

    #[test]
    fn floor_division_with_matching_signs_truncates() {
        assert_eq!(calculate_expression("7 // 2", Locale::En), "3");
        assert_eq!(calculate_expression("-7 // -2", Locale::En), "3");
    }
}
