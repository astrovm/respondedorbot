//! Decides when a run of failed worker cycles is worth an admin report.

/// Failed cycles in a row before the admin hears about it.
const REPORT_THRESHOLD: usize = 3;

/// Counts the failed cycles of one worker. A short failure stays in the
/// container log. A lasting one is reported at the third cycle and then each
/// time the count doubles, so an outage of hours sends a few messages instead
/// of one per cycle.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct FailureStreak(usize);

impl FailureStreak {
    pub(crate) const fn new() -> Self {
        Self(0)
    }

    /// Records one cycle and what failed in it. A clean cycle ends the run.
    /// `cycles` names them, like "refresh cycles". Returns the error to
    /// report, or logs it when it is not due.
    pub(crate) fn record(&mut self, cycles: &str, failures: &[String]) -> Result<(), String> {
        if failures.is_empty() {
            self.0 = 0;
            return Ok(());
        }
        self.0 = self.0.saturating_add(1);
        let message = format!(
            "{} consecutive {cycles} failed: {}",
            self.0,
            failures.join("; ")
        );
        if self.0.is_multiple_of(REPORT_THRESHOLD) && (self.0 / REPORT_THRESHOLD).is_power_of_two()
        {
            Err(message)
        } else {
            eprintln!("{message}");
            Ok(())
        }
    }
}

/// Joins the reports that are due in one cycle of a worker that keeps several
/// streaks, so a long failure in one does not delay a new one in another.
pub(crate) fn join_reports(
    reports: impl IntoIterator<Item = Result<(), String>>,
) -> Result<(), String> {
    let due = reports
        .into_iter()
        .filter_map(Result::err)
        .collect::<Vec<_>>();
    if due.is_empty() {
        Ok(())
    } else {
        Err(due.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::{FailureStreak, join_reports};

    #[test]
    fn a_run_of_failures_is_reported_at_the_third_and_at_each_doubling() {
        let mut streak = FailureStreak::new();
        let mut reported = Vec::new();
        let failures = ["outage".to_owned(), "refused".to_owned()];
        for _ in 0..50 {
            reported.extend(streak.record("synthetic cycles", &failures).err());
        }
        assert_eq!(
            reported,
            [3, 6, 12, 24, 48].map(|count| format!(
                "{count} consecutive synthetic cycles failed: outage; refused"
            ))
        );
        assert_eq!(streak.record("synthetic cycles", &[]), Ok(()));
        assert_eq!(streak, FailureStreak::default());
        assert_eq!(streak.record("synthetic cycles", &failures), Ok(()));
    }

    #[test]
    fn reports_due_in_the_same_cycle_are_joined() {
        let due = |text: &str| Err(text.to_owned());
        assert_eq!(join_reports([Ok(()), Ok(())]), Ok(()));
        assert_eq!(join_reports([Ok(()), due("one")]), due("one"));
        assert_eq!(join_reports([due("one"), due("two")]), due("one; two"));
    }
}
