---
name: verify-respondedorbot
description: Verify Respondedorbot commands, settings, poll results, scheduled tasks and billed Telegram replies using synthetic chats and isolated services.
---

# Verify Respondedorbot

Start from a clean checkout. Record `git rev-parse HEAD` and `git status --short`.
Keep real tokens, databases, service sockets, `.env` and personal workspace
files out of the test environment. Never start a second poller or send a
test message to a live chat.

For the first four journeys use an isolated Rust container with the toolchain
and components in `rust-toolchain.toml`. Run `cargo fetch --locked` from the
repository root to populate an empty cache. Then disconnect external networking.
These `bot-core` tests use in-memory data and fixed times. Run the sections
that cover the change.

## Address the bot

```sh
cargo test --locked --offline -p bot-core --lib command_parsing::tests
```

Check `every_catalog_command_answers_to_a_bang_too` and
`bangs_that_start_no_command_stay_text`. Known commands with `!` must
normalize to their slash forms. `!hola che` and `!!gm` must stay ordinary
text. Parsing a delivered message cannot establish which group messages
Telegram forwards.

## Change the chat language

```sh
cargo test --locked --offline -p bot-core --lib language_command::tests
cargo test --locked --offline -p bot-core --test config_flows
```

In `settings_buttons_follow_the_language_just_chosen`, private `/idioma ES`
switches the buttons to **‹ Volver** and **Cerrar**. `/language en` switches
them back to English. A group request requires authorization. Expect both
`config_flows` cases to run. Group settings have 12 rows and private settings
have seven, plus the AI model row when the bot has a Venice key. The planner
must reject a malformed `cfg:broken` tap with `Guard`.

## Read a poll after a vote changes

```sh
cargo test --locked --offline -p bot-core --lib polls::tests
```

Check `renders_voters_for_public_polls` for two votes in total, one from Ana
and one from Beto. In `renders_telegram_counts_for_anonymous_closed_polls`
the anonymous poll shows one vote and a closed status. A voter name on that
poll or a count that includes a withdrawn vote is a failure.

## Run a recurring task early

```sh
cargo test --locked --offline -p bot-core --lib scheduled_tasks::tests
```

In `a_manual_run_goes_back_to_the_schedule_it_came_before`, running the
hourly task at timestamp 8,000 must preserve its next run at 10,000. Check
`computes_daily_weekly_and_monthly_cron_in_fixed_timezone` for the daily
20:30 run at UTC−3 becoming 23:30 UTC. These tests verify schedule decisions.
Delivery and restart behavior need the service tests in `docs/TESTING.md`.

## Follow a Telegram conversation through billing and shutdown

From the checkout root on a Podman host, run the focused integration test.
The first build downloads the test image dependencies. The script starts its
own PostgreSQL and Redis. The test runs the real binary with temporary rules
and local Telegram, OpenRouter, Venice and OpenNode stand-ins.

```sh
scripts/check-container.sh test -p botd --test telegram_end_to_end
```

Look for `real_binary_answers_commands_buttons_and_ai_chat_then_shuts_down_cleanly ... ok`
with one pass. Check for PostgreSQL's `server started` and `server stopped`
messages. Confirm that the script starts Redis and exports
`TEST_DATABASE_URL`, `TEST_REDIS_HOST` and `TEST_REDIS_PORT`. A direct Cargo
run can return success without exercising the bot when the database URL or
Redis port is missing.

The assertions in `crates/botd/tests/telegram_end_to_end.rs` cover the
`/help` keyboard, an edited `/ask hola` reply, and one poll despite a failed
send and retry. The funded group drops from 4,507 to 4,506 internal units
while the member keeps 230. A chat that picks the uncensored model in
`/config` pays 102 units for each of its sixteen Venice calls, 1 unit for
its default `Auto` OpenRouter Seedream 5.5 picture, 200 for each of its four
Venice private pictures (one `Auto`-selected Anime WAI, two Chroma and one
Lustify v8) and 800 for its `qwen-edit-uncensored` photo edit, with no chat
replies reaching OpenRouter. Back on the standard model, picking FLUX 3.1
sends its picture to OpenRouter with that model. Only the top-up offer is
public. The synthetic Lightning payment notice goes to the payer privately.
SIGINT must stop the bot cleanly.

## Evidence and cleanup

Record the commands, named results, pass, fail and ignored counts, and
service startup and shutdown for integration runs. Missing names, skipped
services, timeouts or duplicate deliveries leave the journey unverified.
Keep credentials and chat bodies out of reports. Check that the disposable
container exited and `git status --short` is unchanged. The tests establish
fixture behavior only. Live delivery, provider availability and real payments
remain untested.
