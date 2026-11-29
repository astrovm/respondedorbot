//! Calendar dates as day counts from 1970-01-01, in the proleptic Gregorian calendar.
//!
//! Howard Hinnant's `days_from_civil` and `civil_from_days`: plain integer math that gives an
//! answer for every input, so dates from clocks and parsers need no error path.

/// Days from 1970-01-01 to `year`-`month`-`day`, with `month` in 1..=12. Callers check that
/// the day exists in the month; an out-of-range day counts on from the start of the month.
#[must_use]
pub fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    // The year starts in March, so February's leap day is the last day of the year.
    let year = year - i64::from(month <= 2);
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let month_from_march = month + if month > 2 { -3 } else { 9 };
    let day_of_year = (153 * month_from_march + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// The `(year, month, day)` of a day count from [`days_from_civil`].
#[must_use]
pub fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_from_march = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = month_from_march + if month_from_march < 10 { 3 } else { -9 };
    (year + i64::from(month <= 2), month, day)
}

#[cfg(test)]
mod tests {
    use chrono::{Datelike, NaiveDate};

    use super::{civil_from_days, days_from_civil};

    /// chrono counts 0001-01-01 as day 1, so 1970-01-01 is its day 719 163.
    const UNIX_EPOCH_FROM_CE: i64 = 719_163;

    #[test]
    fn every_day_from_year_minus_500_to_4980_matches_chrono() -> Result<(), String> {
        for days in -900_000..1_100_000 {
            let date = i32::try_from(days + UNIX_EPOCH_FROM_CE)
                .ok()
                .and_then(NaiveDate::from_num_days_from_ce_opt)
                .ok_or(format!("day {days} is outside chrono's range"))?;
            let civil = (
                i64::from(date.year()),
                i64::from(date.month()),
                i64::from(date.day()),
            );
            assert_eq!(civil_from_days(days), civil, "{date}");
            assert_eq!(days_from_civil(civil.0, civil.1, civil.2), days, "{date}");
        }
        Ok(())
    }

    #[test]
    fn counts_back_before_year_zero() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(0, 3, 1), -719_468);
        // January of year 0 is counted as part of year -1.
        assert_eq!(days_from_civil(0, 1, 1), -719_528);
    }
}
