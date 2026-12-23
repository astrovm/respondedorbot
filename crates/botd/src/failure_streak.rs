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

    /// Ends the run after a clean cycle.
    pub(crate) const fn reset(&mut self) {
        self.0 = 0;
    }

    /// Records a failed cycle. `cycles` names them, like "refresh cycles".
    /// Returns the error to report, or logs it when it is not due.
    pub(crate) fn fail(&mut self, cycles: &str, error: &str) -> Result<(), String> {
        self.0 = self.0.saturating_add(1);
        let message = format!("{} consecutive {cycles} failed: {error}", self.0);
        if self.0.is_multiple_of(REPORT_THRESHOLD) && (self.0 / REPORT_THRESHOLD).is_power_of_two()
        {
            Err(message)
        } else {
            eprintln!("{message}");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::FailureStreak;

    #[test]
    fn a_run_of_failures_is_reported_at_the_third_and_at_each_doubling() {
        let mut streak = FailureStreak::new();
        let mut reported = Vec::new();
        for _ in 0..50 {
            reported.extend(streak.fail("synthetic cycles", "outage").err());
        }
        assert_eq!(
            reported,
            [3, 6, 12, 24, 48]
                .map(|count| format!("{count} consecutive synthetic cycles failed: outage"))
        );
        streak.reset();
        assert_eq!(streak, FailureStreak::default());
        assert_eq!(streak.fail("synthetic cycles", "outage"), Ok(()));
    }
}
