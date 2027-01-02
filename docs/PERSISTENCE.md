# Persistence and Runtime Contracts

## Scope

The application reads and writes these documented, versioned formats.

## PostgreSQL

### `credit_accounts`

Primary key: `(scope_type, scope_id)`.

| Column | Contract |
| --- | --- |
| `scope_type` | `user` or `chat` |
| `scope_id` | Telegram identifier stored as `BIGINT` |
| `balance` | Signed integer credit units; 100 units equal one displayed credit |
| `updated_at` | Updated when the balance changes |

Balance-changing operations lock the relevant rows with `FOR UPDATE`. Rust must
preserve lock ordering when user and chat accounts participate in one operation.

### `onboarding_grants`

`user_id` is the primary key, making onboarding grants idempotent. `credits` is
stored in hundredths-of-credit units. Existing hourly/daily abuse limits and
denied-overflow ledger behavior must remain intact.

### `star_payments`

`telegram_payment_charge_id` is the primary key and is the payment idempotency
boundary. Records also contain user, pack, XTR amount, awarded credit units,
payload, and creation time. A duplicate Telegram payment must not award credits
twice.

### `lightning_charges`

`charge_id` is the OpenNode charge id and the primary key. Records also contain
user, chat, invoice message, pack, USD cents, awarded credit units, locale,
status (`unpaid`, `paid` or `expired`), expiry, creation and settlement time.
Settling moves any row that isn't `paid` yet (an expired invoice paid late
still counts) to `paid` and writes a `topup` ledger entry in
the same transaction, so a charge seen as paid twice awards credits once.

### `credit_ledger`

The append-oriented ledger stores event type, actor/user/chat identifiers,
signed integer amount, JSON metadata, and creation time.

Known event types that must remain readable include:

- `onboarding_grant`
- `onboarding_denied_overflow`
- `ai_charge`
- `ai_reserve`
- `ai_refund`
- `ai_settlement_charge`
- `ai_settlement_debt`
- `ai_settlement_result`
- `ai_provider_usage`
- `ai_reconciliation_correction`
- `memory_compaction_settlement`
- `transfer_user_to_chat`
- `transfer_user_to_user`
- `admin_command`
- `topup` (Stars and Lightning; Lightning ones carry `source: lightning`)

Important metadata identifiers include `operation_id`, `settlement_id`,
`segment_id`, `usage_tag`, provider generation/request identifiers,
`credit_scale`, reserved units, actual units, and tool/provider usage details.

Current uniqueness contracts include:

- One AI settlement result per `(user_id, settlement_id)` when the identifier is
  present.
- One provider usage row per `(operation_id, segment_id)`.
- Idempotent reservation/refund lookup through event type and metadata keys.
- Special compaction settlement/refund repair behavior.

`/groupcharges` reads this table: per member, it nets the AI reserve, refund,
settlement and compaction rows whose `source` is `chat`, grouped by
`operation_id` and placed in the window of the operation's first reserve.
Operations without a reserve row, such as a refund whose reserve ledger
cleanup already deleted, don't count. It reads one day more than asked, which
is enough since operations last seconds, through the
`idx_credit_ledger_chat_created` index on (`chat_id`, `created_at`). It relies
on every group-paid row carrying `source: chat` and its `operation_id`. The
bot reads `AI_LEDGER_RETENTION_DAYS` too, so `/groupcharges` never asks for
more days than the ledger keeps.

Rust must preserve transaction boundaries, advisory locks used by schema
migrations, retry classification, and integer scaling. It must not use floating
point for balances or mutations.

### `credit_schema_migrations`

Migration `name` is the primary key. Existing scale migrations and repair
migrations must remain recognized. New migrations must be transactional,
idempotent, safe under concurrent startup, and reversible at the application
compatibility level.

### `chat_configs`

Primary key: textual `chat_id`. `config` is JSONB.

Recognized settings and defaults:

| Key | Default | Validation contract |
| --- | --- | --- |
| `language` | `auto` | `auto`, `es`, or `en` |
| `link_mode` | `reply` | Existing supported link modes |
| `ai_command_followups` | `true` | Boolean |
| `ignore_link_fix_followups` | `true` | Boolean |
| `timezone_offset` | `-3` | Integer from -12 through 14 |
| `ai_random_replies` | `true` | Boolean; group setting |
| `creditless_user_hourly_limit` | `5` | Existing bounded integer choices |
| `group_pays_first` | `false` | Boolean; group setting. `true` charges the group before the member's own credits until their hourly limit |
| `ai_model` | `standard` | `standard` or `uncensored`. The model for chat replies, `/resumen`, scheduled tasks, pictures, photo edits, `/describe` and the summaries of old messages. `uncensored` needs `VENICE_API_KEY`; without it the chat uses `standard` and keeps its choice |
| `image_model` | `seedream` | `seedream`, `flux`, `nano_banana`, or `gpt_image`. The OpenRouter image model used for creating and editing pictures in standard mode |
| `uncensored_image_model` | `auto` | `auto` (the chat picks per request among the low-cost models: `seedream`, `chroma`, `lustify`, `anime`; defaults to `seedream` when omitted and falls back to the chat's standard model when `VENICE_API_KEY` is unset), `seedream`, `flux`, `nano_banana`, `gpt_image` (OpenRouter, filtered), or `chroma`, `lustify`, `anime` (Venice private uncensored, pairing with `qwen-edit-uncensored` for photo edits) |
| `ignore_media_replies` | `false` | Boolean; group setting. `true` ignores replies to the bot that carry only a sticker, GIF, photo, video, video message, file, story or paid media, with no text; voice messages and audio still get answers |

Unknown stored fields must not cause existing recognized settings to be lost
during a read-modify-write operation.

### `chat_bans`

Primary key: (`chat_id`, `user_id`), both `BIGINT`. Also stores
`display_name` (the name shown in `/ignored`), `banned_by`, and `created_at`.

- A row means that member gets no replies in that group. Their messages still
  go into chat history.
- Group admins are never treated as banned, even with a row.
- Banning twice keeps the first row. Unbanning deletes it.
- If the lookup fails, the message is handled as if the member were not banned.

### `chat_user_limits`

Primary key: (`chat_id`, `user_id`), both `BIGINT`. Also stores
`hourly_limit` (`BIGINT`, never negative), `display_name` (the name shown in
`/limited`), `set_by`, and `updated_at`.

- A row replaces the group's `creditless_user_hourly_limit` for that member,
  so it only caps AI messages the group pays for. `0` means the member can
  only use their own credits. The chat config is never changed.
- The hourly counter is the same Redis `creditless_cap` key; only the limit
  it is compared to changes.
- A group admin's row counts only when it's above the group's limit, so it can raise an admin's limit but never lower it. `/limit` refuses a lower one for an admin.
- When a member runs out of their own limit, the reply says an admin set it,
  so it is not read as the group's limit for everyone.
- Setting again replaces the row and moves it to the end of `/limited`.
  `/limit off` deletes it.
- If the lookup fails, the group's limit applies.

`/ignore`, `/unignore` and `/limit` can name a member instead of replying. A member
picked from Telegram's mention list arrives as a `text_mention` entity with
their user id, so it needs no lookup and works for members without a username.
A typed `@username` can't be looked up by bots, so it is matched, ignoring
case, against the chat's known members in Redis (`chat_members:{chat_id}`),
preferring whoever used it most recently. A mistyped `@` matches nobody rather
than falling back to the replied member. If Redis can't be read, the admin is
asked to try again. Bots are refused by the `is_bot` flag stored with each
member; entries saved before it existed count as bots only when they are
Telegram's stand-ins for anonymous admins and channels. Both tables still
store the user id.

## Redis database 0

Unless explicitly noted, application Redis state is in the configured default
database and values are decoded as UTF-8 strings.

### Conversation state

| Key pattern | Type and value | Lifetime |
| --- | --- | --- |
| `chat_history:{chat_id}` | List of JSON message records, newest first | 30 days |
| `chat_message_order:{chat_id}` | Sorted set of message IDs by per-chat sequence | 30 days |
| `chat_message_sequence:{chat_id}` | Integer sequence counter | 30 days |
| `chatmsg:{chat_id}:{message_id}` | RediSearch hash with chat, role, user, reply, mention, text, and timestamp fields | 30 days |
| `chat_summary:{chat_id}` | Summary text | 30 days |
| `chat_user_summary:{chat_id}` | User-specific summary text | 30 days |
| `chat_compacted_until:{chat_id}` | Compaction marker | 30 days |
| `chat_user_compacted_until:{chat_id}` | User compaction marker | 30 days |
| `bot_message_meta:{chat_id}:{message_id}` | Version 1 JSON metadata for bot replies | 3 days |
| `chat_members:{chat_id}` | Hash of user ID to version 1 JSON member data (`first_name`, `username`, `last_seen`, and `is_bot: true` only for bots) | 30 days |

The RediSearch index name is `idx:chat_messages`, with prefix `chatmsg:`. Its
schema includes TAG fields for chat/role/user/reply/mention, TEXT fields for
username/text, and a sortable numeric timestamp. Redis 8 or newer (its Query Engine
provides `FT.CREATE` / `FT.SEARCH`) remains a deployment requirement until
intentionally changed.

Message save is atomic through a Lua script. It deduplicates, assigns a
sequence, trims history and the sorted index, writes the search hash, and sets
TTLs. The application must preserve the atomic outcome.

### Memory compaction

| Key | Type and value |
| --- | --- |
| `memory:compaction:jobs` | Hash from chat ID to JSON `CompactionJob` |
| `memory:compaction:dead_jobs` | Hash of failed job records |
| `memory:compaction:lock:{chat_id}` | Lease token with one-hour TTL |

`CompactionJob` includes messages, prior summary, expected and target markers,
billing reservation, user/message identifiers, locale, attempts, retry time,
and optional result/usage information. A job is coupled to a billing reservation;
enqueue failure, final failure, and successful completion must settle correctly.

### Telegram update queue

| Key | Type and value |
| --- | --- |
| `telegram:updates:pending` | Hash from update ID to a versioned JSON update record |
| `telegram:updates:dead` | Hash of updates quarantined after repeated failures |

The polling runtime writes each decoded update to the pending hash before it
advances the Telegram offset. Parallel workers mark successful updates as
completed, persist retry counts, and atomically move terminal failures to the
dead hash. A completed record is deleted only after a successful Telegram poll
confirms its offset. Pending and completed records are recovered before polling
starts after a process restart. Redis must use `noeviction` or a `volatile-*`
maxmemory policy so the non-expiring pending hash cannot be evicted after
Telegram acknowledges it. The production Redis service enables AOF with
`appendfsync always`; an accepted update must reach durable storage before the
bot advances its polling offset.

### Scheduled tasks

| Key pattern | Type and value | Lifetime |
| --- | --- | --- |
| `task:data:{task_id}` | JSON task record | 10 years |
| `task:chat:{chat_id}` | Sorted set of task IDs scored by run date | 10 years |
| `task:chat:{chat_id}:indexed` | Index-complete marker | 10 years |

Canonical task fields currently are:

- `id`
- `chat_id`
- `text`
- `user_name`
- `user_id`
- `interval_seconds`
- `run_date` as an ISO timestamp or null
- `trigger_config`
- `timezone_offset`
- `locale`

Trigger variants are delay seconds, interval seconds, interval days, and cron
with hour/minute plus optional weekday list or day of month. Intervals up to 7
days are stored as interval seconds and longer ones, up to 90 days, as whole
interval days.

The authoritative version 1 schema includes next-run state, schedule anchors,
and execution idempotency. The claim protocol is defined in
[ADR 0001](decisions/0001-canonical-scheduled-tasks.md).

### Caches and callback state

Known compatibility key families include:

- `request_cache:{sha256}`
- `request_cache_history:{hour}:{sha256}`
- `giphy_pool:{category}`
- `giphy_pool_stale:{category}`
- `market:dolar:formatted:{hours_ago}`
- `market:stock_screener:mega_cap`
- `context:hacker_news:best`
- `bcra_mayorista:{date}`
- `token_signal:{signal_id}` and `token_signal:*` enrichment caches
- `chat_admin:{chat_id}:{user_id}`
- `creditless_cap:{chat_id}:{user_id}`
- `poll:{poll_id}`, `poll_votes:{poll_id}`, and `chat_polls:{chat_id}` for
  polls the bot sent, kept for 30 days

Generic JSON cache records and stale-cache records preserve their established
timestamp/value shapes and TTL semantics.

## Files and environment

The application requires nonempty `workspace/SOUL.md` and `workspace/RULES.md`
as its only personality and response-rule configuration. The deployed workspace mount is read-only and must remain so.

Configuration includes:

- `TELEGRAM_TOKEN`, `TELEGRAM_USERNAME`
- `BOT_TRIGGER_WORDS`, `BOT_INSTANCE_NAME`
- `TELEGRAM_LONG_POLL_SECONDS`
- `REDIS_HOST`, `REDIS_PORT`, `REDIS_PASSWORD`
- `REDIS_MAXMEMORY`, `REDIS_MAXMEMORY_POLICY`
- `DATABASE_URL`
- `OPENROUTER_API_KEY`
- `VENICE_API_KEY`, `VENICE_BASE_URL` (optional; the key turns on the uncensored model)
- `FIRECRAWL_API_KEY`
- `SUPADATA_API_KEY`, `APIFY_API_KEY`
- `COINMARKETCAP_KEY`
- `OPENNODE_API_KEY`, `OPENNODE_API_URL`
- `GIPHY_API_KEY`
- `ADMIN_CHAT_ID`, `FRIENDLY_INSTANCE_NAME`
- `AI_RECONCILIATION_INTERVAL_SECONDS`, `AI_RECONCILIATION_RETRY_SECONDS`
- `AI_RECONCILIATION_SAFETY_CREDIT_UNITS`, `AI_RECONCILIATION_STALE_SECONDS`
- `AI_LEDGER_RETENTION_DAYS`

Configuration must distinguish required, optional, and feature-gating
variables and must redact secret values from errors and logs.

## External ownership and rollback

The native process is the only Telegram poller, scheduler, and billing writer.
Rollback stops the current container before starting one immutable, previously
verified image. Redis and PostgreSQL stay outside the application image and are
never duplicated or rewound as part of an application rollback.
