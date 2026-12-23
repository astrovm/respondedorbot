//! Decides when a run of failed worker cycles is worth an admin report.

use std::collections::BTreeMap;

/// Failed cycles in a row before the admin hears about it.
const REPORT_THRESHOLD: usize = 3;
/// A failure that goes on is reported again once its age has doubled, but not
/// sooner or later than this after the last report.
const SHORTEST_REMINDER_SECONDS: i64 = 15 * 60;
const LONGEST_REMINDER_SECONDS: i64 = 86_400;

#[derive(Debug, PartialEq, Eq)]
struct Streak {
    cycles: usize,
    started_at: i64,
    reported_at: Option<i64>,
}

/// What failed in a cycle, and how. Each source is counted on its own, so a
/// long failure does not delay the report of a new one. A source that depends
/// on another starts with its name, like "charge-1" and "charge-1 credit".
pub(crate) type Failure = (String, String);

/// Counts the failed cycles in a row of each thing one worker depends on. A
/// short failure stays in the container log. One that lasts is reported at
/// the third cycle and then less and less often, down to once a day.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct FailureStreaks(BTreeMap<String, Streak>);

impl FailureStreaks {
    pub(crate) const fn new() -> Self {
        Self(BTreeMap::new())
    }

    /// Records a cycle that checked every source, so those that did not fail
    /// start over. Sources that depend on a failed one were not checked and
    /// stay as they were. `cycles` names the cycles, like "refresh cycles".
    /// Returns the failures to report and logs the others.
    pub(crate) fn record(
        &mut self,
        cycles: &str,
        now: i64,
        failures: &[Failure],
    ) -> Result<(), String> {
        self.0.retain(|source, _| {
            failures.iter().any(|(failed, _)| {
                source
                    .strip_prefix(failed.as_str())
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with(' '))
            })
        });
        let due = failures
            .iter()
            .filter_map(|(source, error)| self.fail(cycles, now, source, error).err())
            .collect::<Vec<_>>();
        if due.is_empty() {
            Ok(())
        } else {
            Err(due.join("; "))
        }
    }

    /// Records one failure that kept the cycle from checking the other
    /// sources, which stay as they were.
    pub(crate) fn fail(
        &mut self,
        cycles: &str,
        now: i64,
        source: &str,
        error: &str,
    ) -> Result<(), String> {
        let streak = self.0.entry(source.to_owned()).or_insert(Streak {
            cycles: 0,
            started_at: now,
            reported_at: None,
        });
        streak.cycles = streak.cycles.saturating_add(1);
        let message = format!(
            "{} consecutive {cycles} failed: {source}: {error}",
            streak.cycles
        );
        let due = streak.cycles >= REPORT_THRESHOLD
            && streak.reported_at.is_none_or(|reported_at| {
                now - reported_at
                    >= (reported_at - streak.started_at)
                        .clamp(SHORTEST_REMINDER_SECONDS, LONGEST_REMINDER_SECONDS)
            });
        if due {
            streak.reported_at = Some(now);
            Err(message)
        } else {
            eprintln!("{message}");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Failure, FailureStreaks};

    fn failure(source: &str) -> Failure {
        (source.to_owned(), "outage".to_owned())
    }

    /// The seconds after the first failure at which a failure that never ends
    /// is reported.
    fn reports(cycle_seconds: i64, cycles: i64) -> Vec<i64> {
        let mut streaks = FailureStreaks::new();
        (0..cycles)
            .map(|cycle| 1_700_000_000 + cycle * cycle_seconds)
            .filter(|now| streaks.record("cycles", *now, &[failure("a")]).is_err())
            .map(|now| now - 1_700_000_000)
            .collect()
    }

    #[test]
    fn a_lasting_failure_is_reported_when_its_age_doubles_and_then_daily() {
        const HOUR: i64 = 3_600;
        assert_eq!(
            reports(HOUR / 2, 24 * 2 * 4),
            [1, 2, 4, 8, 16, 32, 56, 80].map(|hours| hours * HOUR)
        );
        // A worker that runs every 5 seconds starts at 15 minutes apart.
        assert_eq!(
            reports(5, 12 * 60 * 2),
            [10, 910, 1_820, 3_640].map(i64::from)
        );
    }

    #[test]
    fn each_source_has_its_own_streak() {
        let mut streaks = FailureStreaks::new();
        let both = [failure("a"), failure("b")];
        assert_eq!(streaks.record("cycles", 0, &both), Ok(()));
        assert_eq!(streaks.record("cycles", 1, &both), Ok(()));
        // `b` works again, so it starts over.
        assert_eq!(
            streaks.record("cycles", 2, &both[..1]),
            Err("3 consecutive cycles failed: a: outage".to_owned())
        );
        assert_eq!(streaks.record("cycles", 3, &both), Ok(()));
        assert_eq!(streaks.record("cycles", 4, &both), Ok(()));
        assert_eq!(
            streaks.record("cycles", 5, &both),
            Err("3 consecutive cycles failed: b: outage".to_owned())
        );
        // Failures due in the same cycle share one report.
        assert_eq!(
            streaks.record("cycles", 90_000, &both),
            Err(
                "7 consecutive cycles failed: a: outage; 4 consecutive cycles failed: b: outage"
                    .to_owned()
            )
        );
        assert_eq!(streaks.record("cycles", 90_001, &[]), Ok(()));
        assert_eq!(streaks, FailureStreaks::default());
    }

    #[test]
    fn a_failure_keeps_the_streaks_that_depend_on_it() {
        for (blocking, third) in [
            (
                "a",
                Err("3 consecutive cycles failed: a credit: outage".to_owned()),
            ),
            // Another source with a similar name does not count.
            ("a c", Ok(())),
            ("a creditor", Ok(())),
            ("credit", Ok(())),
        ] {
            let mut streaks = FailureStreaks::new();
            let credit = [failure("a credit")];
            assert_eq!(streaks.record("cycles", 0, &credit), Ok(()));
            assert_eq!(streaks.record("cycles", 1, &[failure(blocking)]), Ok(()));
            assert_eq!(streaks.record("cycles", 2, &credit), Ok(()));
            assert_eq!(streaks.record("cycles", 3, &credit), third, "{blocking}");
        }
    }

    #[test]
    fn a_failure_that_stops_the_cycle_keeps_the_other_streaks() {
        let mut streaks = FailureStreaks::new();
        assert_eq!(streaks.record("cycles", 0, &[failure("a")]), Ok(()));
        assert_eq!(streaks.fail("cycles", 1, "list", "stalled"), Ok(()));
        assert_eq!(streaks.record("cycles", 2, &[failure("a")]), Ok(()));
        assert_eq!(
            streaks.record("cycles", 3, &[failure("a")]),
            Err("3 consecutive cycles failed: a: outage".to_owned())
        );
    }
}
