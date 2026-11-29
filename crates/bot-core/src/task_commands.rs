//! Scheduled-task list rendering and run and deletion authorization.

use chrono::{FixedOffset, TimeZone, Utc, Weekday};

use crate::locale::Locale;
use crate::menu_ui::{back, button, close, localized};
use crate::scheduled_tasks::{ScheduledTask, TaskId, TaskSchedule};
use crate::telegram_actions::InlineKeyboardMarkup;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TaskListView {
    pub text: String,
    pub keyboard: Option<InlineKeyboardMarkup>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TaskCallbackParse {
    Delete(TaskId),
    Run(TaskId),
    View(TaskId),
    Confirm(TaskId),
    Page(usize),
    Close,
    Guard,
}

#[must_use]
pub fn parse_task_callback(data: &str) -> TaskCallbackParse {
    if data == "task:close" {
        return TaskCallbackParse::Close;
    }
    let mut parts = data.splitn(3, ':');
    let (Some("task"), Some(action), Some(value)) = (parts.next(), parts.next(), parts.next())
    else {
        return TaskCallbackParse::Guard;
    };
    if action == "page" {
        return value
            .parse()
            .map_or(TaskCallbackParse::Guard, TaskCallbackParse::Page);
    }
    let Ok(id) = TaskId::new(value) else {
        return TaskCallbackParse::Guard;
    };
    match action {
        "del" => TaskCallbackParse::Delete(id),
        "run" => TaskCallbackParse::Run(id),
        "view" => TaskCallbackParse::View(id),
        "ask" => TaskCallbackParse::Confirm(id),
        _ => TaskCallbackParse::Guard,
    }
}

#[must_use]
pub fn can_delete_task(
    is_group: bool,
    request_user_id: Option<i64>,
    owner_user_id: Option<i64>,
    is_group_admin: bool,
) -> bool {
    if !is_group {
        return true;
    }
    request_user_id.is_some() && request_user_id == owner_user_id || is_group_admin
}

/// A run asked for by hand spends the creator's credits, so in a group only
/// the creator may ask for one.
#[must_use]
pub fn can_run_task(
    is_group: bool,
    request_user_id: Option<i64>,
    owner_user_id: Option<i64>,
) -> bool {
    !is_group || request_user_id.is_some() && request_user_id == owner_user_id
}

fn interval_text(seconds: i64, locale: Locale) -> String {
    let (value, singular_es, plural_es, singular_en, plural_en) = if seconds >= 86_400 {
        (seconds / 86_400, "día", "días", "day", "days")
    } else if seconds >= 3_600 {
        (seconds / 3_600, "hora", "horas", "hour", "hours")
    } else {
        (seconds / 60, "minuto", "minutos", "minute", "minutes")
    };
    let unit = match (locale, value == 1) {
        (Locale::Es, true) => singular_es,
        (Locale::Es, false) => plural_es,
        (Locale::En, true) => singular_en,
        (Locale::En, false) => plural_en,
    };
    match (locale, value == 1) {
        (Locale::Es, true) => format!("cada {unit}"),
        (Locale::En, true) => format!("every {unit}"),
        (Locale::Es, false) => format!("cada {value} {unit}"),
        (Locale::En, false) => format!("every {value} {unit}"),
    }
}

fn weekday_text(value: Weekday, locale: Locale) -> &'static str {
    match (value, locale) {
        (Weekday::Mon, Locale::Es) => "lun",
        (Weekday::Tue, Locale::Es) => "mar",
        (Weekday::Wed, Locale::Es) => "mié",
        (Weekday::Thu, Locale::Es) => "jue",
        (Weekday::Fri, Locale::Es) => "vie",
        (Weekday::Sat, Locale::Es) => "sáb",
        (Weekday::Sun, Locale::Es) => "dom",
        (Weekday::Mon, Locale::En) => "mon",
        (Weekday::Tue, Locale::En) => "tue",
        (Weekday::Wed, Locale::En) => "wed",
        (Weekday::Thu, Locale::En) => "thu",
        (Weekday::Fri, Locale::En) => "fri",
        (Weekday::Sat, Locale::En) => "sat",
        (Weekday::Sun, Locale::En) => "sun",
    }
}

fn frequency(schedule: &TaskSchedule, locale: Locale) -> Option<String> {
    match schedule {
        TaskSchedule::Once => None,
        TaskSchedule::IntervalSeconds { seconds } => Some(interval_text(*seconds, locale)),
        TaskSchedule::IntervalDays { days } => Some(if *days == 1 {
            localized(locale, "todos los días", "every day").to_owned()
        } else {
            match locale {
                Locale::Es => format!("cada {days} días"),
                Locale::En => format!("every {days} days"),
            }
        }),
        TaskSchedule::Cron {
            hour,
            minute,
            weekdays,
            day,
        } => {
            let time = format!("{hour:02}:{minute:02}");
            if !weekdays.is_empty() {
                let weekdays = weekdays
                    .iter()
                    .map(|value| weekday_text(*value, locale))
                    .collect::<Vec<_>>()
                    .join(", ");
                Some(match locale {
                    Locale::Es => format!("los {weekdays} a las {time}"),
                    Locale::En => format!("on {weekdays} at {time}"),
                })
            } else if let Some(day) = day {
                Some(match locale {
                    Locale::Es => format!("el día {day} de cada mes a las {time}"),
                    Locale::En => format!("on day {day} of every month at {time}"),
                })
            } else {
                Some(match locale {
                    Locale::Es => format!("todos los días a las {time}"),
                    Locale::En => format!("every day at {time}"),
                })
            }
        }
    }
}

fn local_time(timestamp: Option<i64>, timezone_offset: i32, locale: Locale) -> String {
    let unknown = || localized(locale, "sin fecha", "no date").to_owned();
    let Some(timestamp) = timestamp else {
        return unknown();
    };
    let Some(offset) = timezone_offset
        .checked_mul(3_600)
        .and_then(FixedOffset::east_opt)
    else {
        return unknown();
    };
    Utc.timestamp_opt(timestamp, 0)
        .single()
        .map_or_else(unknown, |value| {
            value
                .with_timezone(&offset)
                .format("%d/%m %H:%M")
                .to_string()
        })
}

fn no_mention(value: &str) -> String {
    value.replace('@', "@\u{200b}")
}

#[must_use]
pub fn format_task_summary(task: &ScheduledTask, locale: Locale) -> String {
    let text = no_mention(&task.text);
    let owner = if task.user_name.is_empty() {
        String::new()
    } else {
        format!(" ({})", no_mention(&task.user_name))
    };
    let next = local_time(task.scheduled_run_at(), task.timezone_offset, locale);
    if let Some(frequency) = frequency(&task.schedule, locale) {
        let next = match locale {
            Locale::Es => format!("próx: {next}"),
            Locale::En => format!("next: {next}"),
        };
        format!("[{}] {text}{owner} - {frequency}, {next}", task.id.as_str())
    } else {
        format!("[{}] {text}{owner} - {next}", task.id.as_str())
    }
}

#[must_use]
pub fn render_task_list(tasks: &[ScheduledTask], locale: Locale) -> TaskListView {
    render_task_page(tasks, locale, 0)
}

#[must_use]
pub fn render_task_page(tasks: &[ScheduledTask], locale: Locale, page: usize) -> TaskListView {
    let pages = tasks.len().div_ceil(5).max(1);
    let page = page.min(pages - 1);
    let labels = tasks
        .iter()
        .map(|task| {
            let text = no_mention(&task.text)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            let name = if text.chars().count() > 28 {
                format!("{}…", text.chars().take(27).collect::<String>())
            } else {
                text
            };
            let recurring = if matches!(task.schedule, TaskSchedule::Once) {
                ""
            } else {
                "🔁 "
            };
            format!(
                "{recurring}{} | {name}",
                local_time(task.scheduled_run_at(), task.timezone_offset, locale)
            )
        })
        .collect::<Vec<_>>();
    let mut rows = tasks
        .iter()
        .enumerate()
        .skip(page * 5)
        .take(5)
        .map(|(index, task)| {
            let label = &labels[index];
            let label = if labels.iter().filter(|other| *other == label).count() > 1 {
                format!("{}. {label}", index + 1)
            } else {
                label.clone()
            };
            vec![button(label, format!("task:view:{}", task.id.as_str()))]
        })
        .collect::<Vec<_>>();
    if pages > 1 {
        let mut navigation = Vec::new();
        if page > 0 {
            navigation.push(button("‹", format!("task:page:{}", page - 1)));
        }
        navigation.push(button(
            format!("{} / {pages}", page + 1),
            format!("task:page:{page}"),
        ));
        if page + 1 < pages {
            navigation.push(button("›", format!("task:page:{}", page + 1)));
        }
        rows.push(navigation);
    }
    rows.push(vec![close(locale, "task:close")]);
    TaskListView {
        text: if tasks.is_empty() {
            localized(
                locale,
                "No hay tareas en este chat\n\nPara crear una, decime qué y cuándo:\n/tarea mañana a las 9 recordame pagar el alquiler",
                "There are no tasks in this chat\n\nTo create one, tell me what and when:\n/task tomorrow at 9 remind me to pay rent",
            )
            .to_owned()
        } else {
            match locale {
                Locale::Es => format!(
                    "Tareas ({})\n\nTocá una para verla, ejecutarla ahora o cancelarla.",
                    tasks.len()
                ),
                Locale::En => format!(
                    "Tasks ({})\n\nTap one to see it, run it now or cancel it.",
                    tasks.len()
                ),
            }
        },
        keyboard: Some(InlineKeyboardMarkup {
            inline_keyboard: rows,
        }),
    }
}

#[must_use]
pub fn render_task_detail(task: &ScheduledTask, locale: Locale, confirm: bool) -> TaskListView {
    let mut lines = vec![no_mention(&task.text), String::new()];
    if let Some(frequency) = frequency(&task.schedule, locale) {
        lines.push(match locale {
            Locale::Es => format!("Se repite {frequency}"),
            Locale::En => format!("Repeats {frequency}"),
        });
    }
    let next = local_time(task.scheduled_run_at(), task.timezone_offset, locale);
    lines.push(match locale {
        Locale::Es => format!("Próxima: {next}"),
        Locale::En => format!("Next: {next}"),
    });
    if !task.user_name.is_empty() {
        lines.push(match locale {
            Locale::Es => format!("Creada por {}", no_mention(&task.user_name)),
            Locale::En => format!("Created by {}", no_mention(&task.user_name)),
        });
    }
    let card = lines.join("\n");
    let text = if confirm {
        format!(
            "{}\n\n{card}",
            localized(
                locale,
                "¿Seguro que querés cancelar esta tarea?",
                "Are you sure you want to cancel this task?"
            )
        )
    } else {
        card
    };
    let action = if confirm { "del" } else { "ask" };
    let label = localized(
        locale,
        if confirm {
            "Sí, cancelar tarea"
        } else {
            "Cancelar tarea"
        },
        if confirm {
            "Yes, cancel task"
        } else {
            "Cancel task"
        },
    );
    let mut rows = Vec::new();
    if !confirm {
        rows.push(vec![button(
            localized(locale, "▶️ Ejecutar ahora", "▶️ Run now"),
            format!("task:run:{}", task.id.as_str()),
        )]);
    }
    rows.push(vec![button(
        label,
        format!("task:{action}:{}", task.id.as_str()),
    )]);
    rows.push(vec![
        back(
            locale,
            if confirm {
                format!("task:view:{}", task.id.as_str())
            } else {
                "task:page:0".to_owned()
            },
        ),
        close(locale, "task:close"),
    ]);
    TaskListView {
        text,
        keyboard: Some(InlineKeyboardMarkup {
            inline_keyboard: rows,
        }),
    }
}

#[must_use]
pub fn task_not_found(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => "Esa tarea ya no existe",
        Locale::En => "That task no longer exists",
    }
}

#[must_use]
pub fn task_load_failed(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => "No pude leer las tareas. Probá de nuevo",
        Locale::En => "I could not load the tasks. Try again",
    }
}

#[must_use]
pub fn task_delete_failed(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => "No pude cancelar la tarea. Probá de nuevo",
        Locale::En => "I could not cancel the task. Try again",
    }
}

#[must_use]
pub fn task_delete_forbidden(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => "Solo quien la creó o un admin puede cancelar esta tarea",
        Locale::En => "Only the creator or an admin can cancel this task",
    }
}

#[must_use]
pub fn task_run_forbidden(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => "Solo quien creó esta tarea puede ejecutarla, porque usa sus créditos",
        Locale::En => "Only the creator can run this task, because it uses their credits",
    }
}

#[must_use]
pub fn task_run_failed(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => "No pude ejecutar la tarea. Probá de nuevo",
        Locale::En => "I could not run the task. Try again",
    }
}

#[must_use]
pub fn task_run_started(locale: Locale) -> &'static str {
    match locale {
        Locale::Es => "La ejecuto ahora. Su horario no cambia",
        Locale::En => "Running it now. Its schedule does not change",
    }
}

#[must_use]
pub fn task_deleted(task_id: &TaskId, locale: Locale) -> String {
    match locale {
        Locale::Es => format!("Tarea {} cancelada", task_id.as_str()),
        Locale::En => format!("Task {} canceled", task_id.as_str()),
    }
}

#[cfg(test)]
mod tests {
    use chrono::Weekday;

    use super::{
        TaskCallbackParse, can_delete_task, can_run_task, format_task_summary, parse_task_callback,
        render_task_detail, render_task_list, task_delete_failed, task_delete_forbidden,
        task_deleted, task_load_failed, task_not_found, task_run_failed, task_run_forbidden,
        task_run_started,
    };
    use crate::locale::Locale;
    use crate::scheduled_tasks::{ScheduledTask, TaskId, TaskSchedule, TaskStateError};

    const NEXT: i64 = 1_777_523_400;

    fn task(
        id: &str,
        schedule: TaskSchedule,
        next_run_at: i64,
    ) -> Result<ScheduledTask, TaskStateError> {
        Ok(ScheduledTask {
            id: TaskId::new(id)?,
            chat_id: "-100123".to_owned(),
            text: "avisar a @user".to_owned(),
            user_name: "@owner".to_owned(),
            user_id: Some(42),
            schedule,
            timezone_offset: -3,
            locale: "es".to_owned(),
            schedule_anchor_at: None,
            next_run_at: Some(next_run_at),
            last_execution_id: None,
            resume_at: None,
        })
    }

    fn one_shot_tasks(prefix: &str, count: usize) -> Result<Vec<ScheduledTask>, TaskStateError> {
        (0..count)
            .map(|i| task(&format!("{prefix}{i:04}"), TaskSchedule::Once, NEXT))
            .collect()
    }

    #[test]
    fn renders_one_shot_and_recurring_summaries_without_mentions() -> Result<(), TaskStateError> {
        let one_shot = task("once0001", TaskSchedule::Once, NEXT)?;
        assert_eq!(
            format_task_summary(&one_shot, Locale::Es),
            "[once0001] avisar a @\u{200b}user (@\u{200b}owner) - 30/04 01:30"
        );
        let interval_schedule = TaskSchedule::IntervalSeconds { seconds: 3_600 };
        let interval = task("repeat01", interval_schedule, NEXT)?;
        assert_eq!(
            format_task_summary(&interval, Locale::En),
            "[repeat01] avisar a @\u{200b}user (@\u{200b}owner) - every hour, next: 30/04 01:30"
        );
        Ok(())
    }

    #[test]
    fn renders_daily_weekly_monthly_and_day_intervals() -> Result<(), TaskStateError> {
        let weekly_schedule = TaskSchedule::Cron {
            hour: 9,
            minute: 5,
            weekdays: vec![Weekday::Mon, Weekday::Wed],
            day: None,
        };

        let weekly = task("weekly01", weekly_schedule, NEXT)?;
        assert!(format_task_summary(&weekly, Locale::Es).contains("los lun, mié a las 09:05"));
        let monthly_schedule = TaskSchedule::Cron {
            hour: 7,
            minute: 0,
            weekdays: Vec::new(),
            day: Some(12),
        };

        let monthly = task("monthly1", monthly_schedule, NEXT)?;
        assert!(
            format_task_summary(&monthly, Locale::En).contains("on day 12 of every month at 07:00")
        );
        let daily_schedule = TaskSchedule::Cron {
            hour: 20,
            minute: 30,
            weekdays: Vec::new(),
            day: None,
        };

        let daily = task("daily001", daily_schedule, NEXT)?;
        assert!(format_task_summary(&daily, Locale::Es).contains("todos los días a las 20:30"));
        let days = task("days0001", TaskSchedule::IntervalDays { days: 2 }, NEXT)?;
        assert!(format_task_summary(&days, Locale::En).contains("every 2 days"));
        Ok(())
    }

    #[test]
    fn task_labels_distinguish_times_and_truncated_duplicates() -> Result<(), TaskStateError> {
        let mut first = task("task0001", TaskSchedule::Once, NEXT)?;
        first.text = "A long reminder with the same opening and first ending".into();
        let mut second = first.clone();
        second.id = TaskId::new("task0002")?;
        second.next_run_at = first.next_run_at.map(|time| time + 3600);
        let mut third = first.clone();
        third.id = TaskId::new("task0003")?;
        third.text = "A long reminder with the same opening and second ending".into();
        let view = super::render_task_page(&[first, second, third], Locale::En, 0);
        let rows = view.keyboard.map_or(Vec::new(), |k| k.inline_keyboard);
        assert!(rows[0][0].text.contains("30/04 01:30"));
        assert!(rows[1][0].text.contains("30/04 02:30"));
        assert!(rows[0][0].text.ends_with('…'));
        assert_ne!(rows[0][0].text, rows[2][0].text);
        assert_eq!(
            rows[2][0].callback_data.as_deref(),
            Some("task:view:task0003")
        );
        Ok(())
    }

    #[test]
    fn a_28_character_task_keeps_its_whole_text_on_one_page() -> Result<(), TaskStateError> {
        let mut only = task("task0001", TaskSchedule::Once, NEXT)?;
        only.text = "x".repeat(28);
        let view = super::render_task_page(&[only], Locale::En, 0);
        let rows = view.keyboard.map_or(Vec::new(), |k| k.inline_keyboard);
        assert!(
            rows[0][0].text.ends_with(&"x".repeat(28)),
            "{}",
            rows[0][0].text
        );
        // One task row and the close row: no page buttons.
        assert_eq!(rows.len(), 2);
        Ok(())
    }

    #[test]
    fn task_pages_keep_ids_in_callbacks_and_require_explicit_cancel() -> Result<(), TaskStateError>
    {
        let tasks = one_shot_tasks("task", 7)?;
        let page = super::render_task_page(&tasks, Locale::En, 1);
        let rows = page.keyboard.map_or(Vec::new(), |k| k.inline_keyboard);
        assert_eq!(
            rows[0][0].callback_data.as_deref(),
            Some("task:view:task0005")
        );
        assert_eq!(rows.len(), 4);
        for (data, expected) in [
            ("task:view:task0005", 0),
            ("task:ask:task0005", 1),
            ("task:del:task0005", 2),
        ] {
            let parsed = parse_task_callback(data);
            assert!(matches!(
                (expected, parsed),
                (0, TaskCallbackParse::View(_))
                    | (1, TaskCallbackParse::Confirm(_))
                    | (2, TaskCallbackParse::Delete(_))
            ));
        }
        for locale in [Locale::Es, Locale::En] {
            for confirm in [false, true] {
                let detail = super::render_task_detail(&tasks[5], locale, confirm);
                assert!(!detail.text.contains("task0005"));
                assert!(detail.keyboard.is_some());
            }
        }
        assert_eq!(
            parse_task_callback("task:bogus:task0005"),
            TaskCallbackParse::Guard
        );
        assert_eq!(
            parse_task_callback("task:page:invalid"),
            TaskCallbackParse::Guard
        );
        assert_eq!(parse_task_callback("task:close"), TaskCallbackParse::Close);
        Ok(())
    }

    #[test]
    fn the_detail_offers_a_manual_run_and_keeps_showing_the_schedule() -> Result<(), TaskStateError>
    {
        let mut item = task(
            "hourly01",
            TaskSchedule::IntervalSeconds { seconds: 3_600 },
            NEXT,
        )?;
        let callbacks = |view: super::TaskListView| {
            view.keyboard
                .map_or(Vec::new(), |keyboard| keyboard.inline_keyboard)
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|button| (button.text, button.callback_data.unwrap_or_default()))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let detail = callbacks(render_task_detail(&item, Locale::Es, false));
        assert_eq!(
            detail[0],
            [(
                "▶️ Ejecutar ahora".to_owned(),
                "task:run:hourly01".to_owned()
            )]
        );
        assert_eq!(detail[1][0].1, "task:ask:hourly01");
        let english = callbacks(render_task_detail(&item, Locale::En, false));
        assert_eq!(english[0][0].0, "▶️ Run now");
        let confirm = callbacks(render_task_detail(&item, Locale::Es, true));
        assert_eq!(confirm[0][0].1, "task:del:hourly01");
        assert!(
            confirm
                .iter()
                .flatten()
                .all(|(_, data)| !data.starts_with("task:run:"))
        );

        // While a manual run waits, the views still show the scheduled run.
        let shown = render_task_detail(&item, Locale::Es, false).text;
        let summary = format_task_summary(&item, Locale::Es);
        let label = callbacks(render_task_list(std::slice::from_ref(&item), Locale::Es));
        item.resume_at = item.next_run_at;
        item.next_run_at = Some(NEXT - 1_200);
        assert_eq!(render_task_detail(&item, Locale::Es, false).text, shown);
        assert_eq!(format_task_summary(&item, Locale::Es), summary);
        assert_eq!(
            callbacks(render_task_list(std::slice::from_ref(&item), Locale::Es)),
            label
        );

        assert_eq!(
            parse_task_callback("task:run:hourly01"),
            TaskCallbackParse::Run(TaskId::new("hourly01")?)
        );
        assert!(can_run_task(false, None, Some(42)));
        assert!(can_run_task(true, Some(42), Some(42)));
        assert!(!can_run_task(true, Some(7), Some(42)));
        assert!(!can_run_task(true, None, None));
        assert_eq!(
            task_run_forbidden(Locale::Es),
            "Solo quien creó esta tarea puede ejecutarla, porque usa sus créditos"
        );
        assert_eq!(
            task_run_forbidden(Locale::En),
            "Only the creator can run this task, because it uses their credits"
        );
        assert_eq!(
            task_run_failed(Locale::Es),
            "No pude ejecutar la tarea. Probá de nuevo"
        );
        assert_eq!(
            task_run_failed(Locale::En),
            "I could not run the task. Try again"
        );
        assert_eq!(
            task_run_started(Locale::Es),
            "La ejecuto ahora. Su horario no cambia"
        );
        assert_eq!(
            task_run_started(Locale::En),
            "Running it now. Its schedule does not change"
        );
        Ok(())
    }

    #[test]
    fn renders_list_keyboard_and_empty_state() -> Result<(), TaskStateError> {
        let item = task("once0001", TaskSchedule::Once, NEXT)?;
        let list = render_task_list(&[item], Locale::Es);
        assert!(list.text.starts_with("Tareas (1)"));
        assert!(!list.text.contains("once0001"));
        let keyboard = list
            .keyboard
            .map_or(Vec::new(), |value| value.inline_keyboard);
        assert_eq!(keyboard[0][0].text, "30/04 01:30 | avisar a @\u{200b}user");
        assert_eq!(
            keyboard[0][0].callback_data.as_deref(),
            Some("task:view:once0001")
        );
        assert!(
            render_task_list(&[], Locale::En)
                .text
                .starts_with("There are no tasks")
        );
        Ok(())
    }

    #[test]
    fn parses_legacy_callback_shape_and_authorizes_owner_or_admin() {
        assert!(matches!(
            parse_task_callback("task:del:once0001"),
            TaskCallbackParse::Delete(_)
        ));
        assert_eq!(parse_task_callback("task:del"), TaskCallbackParse::Guard);
        assert_eq!(
            parse_task_callback("task:del:bad:id"),
            TaskCallbackParse::Guard
        );
        assert!(can_delete_task(true, Some(42), Some(42), false));
        assert!(can_delete_task(true, Some(7), Some(42), true));
        assert!(!can_delete_task(true, Some(7), Some(42), false));
        assert!(can_delete_task(false, None, Some(42), false));
        // An unknown requester never matches a task without an owner.
        assert!(!can_delete_task(true, None, None, false));
        assert!(can_delete_task(true, None, None, true));
    }

    #[test]
    fn localizes_callback_answers() {
        let id = TaskId::new("once0001");
        assert_eq!(task_not_found(Locale::Es), "Esa tarea ya no existe");
        assert_eq!(
            task_delete_forbidden(Locale::En),
            "Only the creator or an admin can cancel this task"
        );
        assert_eq!(
            task_load_failed(Locale::Es),
            "No pude leer las tareas. Probá de nuevo"
        );
        assert_eq!(
            task_delete_failed(Locale::En),
            "I could not cancel the task. Try again"
        );
        assert_eq!(
            id.as_ref().map(|id| task_deleted(id, Locale::En)),
            Ok("Task once0001 canceled".to_owned())
        );
    }

    #[test]
    fn covers_all_localized_frequency_and_unknown_time_shapes() -> Result<(), TaskStateError> {
        assert_eq!(
            parse_task_callback("other:del:once0001"),
            TaskCallbackParse::Guard
        );

        let minute_schedule = TaskSchedule::IntervalSeconds { seconds: 300 };

        let minute = task("minute01", minute_schedule, NEXT)?;
        assert!(format_task_summary(&minute, Locale::Es).contains("cada 5 minutos"));
        let day_schedule = TaskSchedule::IntervalSeconds { seconds: 86_400 };
        let day = task("day00001", day_schedule, NEXT)?;
        assert!(format_task_summary(&day, Locale::En).contains("every day"));
        let days_schedule = TaskSchedule::IntervalSeconds { seconds: 172_800 };
        let days = task("days0002", days_schedule, NEXT)?;
        assert!(format_task_summary(&days, Locale::Es).contains("cada 2 días"));
        let interval_days = task("days0003", TaskSchedule::IntervalDays { days: 1 }, NEXT)?;
        assert!(format_task_summary(&interval_days, Locale::Es).contains("todos los días"));

        let all_weekdays = vec![
            Weekday::Mon,
            Weekday::Tue,
            Weekday::Wed,
            Weekday::Thu,
            Weekday::Fri,
            Weekday::Sat,
            Weekday::Sun,
        ];
        let weekly_schedule = TaskSchedule::Cron {
            hour: 8,
            minute: 0,
            weekdays: all_weekdays,
            day: None,
        };

        let weekly = task("weekly02", weekly_schedule, NEXT)?;
        assert!(
            format_task_summary(&weekly, Locale::Es).contains("lun, mar, mié, jue, vie, sáb, dom")
        );
        assert!(
            format_task_summary(&weekly, Locale::En).contains("mon, tue, wed, thu, fri, sat, sun")
        );

        let mut unknown = task("unknown1", TaskSchedule::Once, NEXT)?;
        unknown.user_name.clear();
        unknown.next_run_at = None;
        assert_eq!(
            format_task_summary(&unknown, Locale::En),
            "[unknown1] avisar a @\u{200b}user - no date"
        );
        unknown.next_run_at = Some(i64::MAX);
        unknown.timezone_offset = i32::MAX;
        assert!(format_task_summary(&unknown, Locale::Es).ends_with(" - sin fecha"));

        assert!(
            render_task_list(&[], Locale::Es)
                .text
                .starts_with("No hay tareas")
        );
        let english = render_task_list(&[weekly], Locale::En);
        assert_eq!(
            english
                .keyboard
                .and_then(|keyboard| keyboard.inline_keyboard.into_iter().next())
                .and_then(|row| row.into_iter().next())
                .map(|button| button.text),
            Some("🔁 30/04 01:30 | avisar a @\u{200b}user".to_owned())
        );
        assert_eq!(task_not_found(Locale::En), "That task no longer exists");
        assert_eq!(
            task_delete_forbidden(Locale::Es),
            "Solo quien la creó o un admin puede cancelar esta tarea"
        );
        let id = TaskId::new("once0001")?;
        assert_eq!(task_deleted(&id, Locale::Es), "Tarea once0001 cancelada");
        Ok(())
    }

    #[test]
    fn localizes_singular_and_plural_intervals_in_both_languages() -> Result<(), TaskStateError> {
        for (seconds, locale, expected) in [
            (3_600, Locale::Es, "cada hora"),
            (60, Locale::Es, "cada minuto"),
            (300, Locale::En, "every 5 minutes"),
            (7_200, Locale::En, "every 2 hours"),
        ] {
            let summary = format_task_summary(
                &task("interval", TaskSchedule::IntervalSeconds { seconds }, NEXT)?,
                locale,
            );
            assert!(summary.contains(&format!(" - {expected}, ")), "{summary}");
        }
        let every_three_days = task("days0009", TaskSchedule::IntervalDays { days: 3 }, NEXT)?;
        assert!(format_task_summary(&every_three_days, Locale::Es).contains("cada 3 días, próx:"));
        let monthly = TaskSchedule::Cron {
            hour: 7,
            minute: 0,
            weekdays: Vec::new(),
            day: Some(12),
        };
        assert!(
            format_task_summary(&task("monthly2", monthly, NEXT)?, Locale::Es)
                .contains("el día 12 de cada mes a las 07:00")
        );
        let daily = TaskSchedule::Cron {
            hour: 20,
            minute: 30,
            weekdays: Vec::new(),
            day: None,
        };
        assert!(
            format_task_summary(&task("daily002", daily, NEXT)?, Locale::En)
                .contains("every day at 20:30")
        );
        Ok(())
    }

    #[test]
    fn last_page_links_back_only() -> Result<(), TaskStateError> {
        let tasks = one_shot_tasks("last", 7)?;
        let rows = super::render_task_page(&tasks, Locale::En, 1)
            .keyboard
            .map_or(Vec::new(), |keyboard| keyboard.inline_keyboard);
        let navigation = rows[2]
            .iter()
            .map(|button| (button.text.as_str(), button.callback_data.as_deref()))
            .collect::<Vec<_>>();
        assert_eq!(
            navigation,
            vec![("‹", Some("task:page:0")), ("2 / 2", Some("task:page:1"))]
        );
        Ok(())
    }

    #[test]
    fn first_page_links_forward_and_details_describe_recurrence() -> Result<(), TaskStateError> {
        let tasks = one_shot_tasks("page", 6)?;
        let rows = render_task_list(&tasks, Locale::Es)
            .keyboard
            .map_or(Vec::new(), |keyboard| keyboard.inline_keyboard);
        let navigation = rows[5]
            .iter()
            .map(|button| (button.text.as_str(), button.callback_data.as_deref()))
            .collect::<Vec<_>>();
        assert_eq!(
            navigation,
            vec![("1 / 2", Some("task:page:0")), ("›", Some("task:page:1"))]
        );

        let mut recurring = task("repeat02", TaskSchedule::IntervalDays { days: 1 }, NEXT)?;
        recurring.user_name.clear();
        let detail = super::render_task_detail(&recurring, Locale::En, false);
        assert_eq!(
            detail.text,
            "avisar a @\u{200b}user\n\nRepeats every day\nNext: 30/04 01:30"
        );
        let detail = super::render_task_detail(&recurring, Locale::Es, true);
        assert_eq!(
            detail.text,
            "¿Seguro que querés cancelar esta tarea?\n\navisar a @\u{200b}user\n\nSe repite todos los días\nPróxima: 30/04 01:30"
        );
        assert_eq!(
            task_load_failed(Locale::En),
            "I could not load the tasks. Try again"
        );
        assert_eq!(
            task_delete_failed(Locale::Es),
            "No pude cancelar la tarea. Probá de nuevo"
        );
        Ok(())
    }
}
