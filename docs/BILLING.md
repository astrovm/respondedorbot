# Billing Ownership

## Ownership

Rust is the sole billing reader and writer. PostgreSQL remains the system of record for accounts, Stars payments, onboarding grants, ledger entries, AI operations, provider usage segments, settlements, refunds, debts, transfers, and audit history.

## Transaction invariants

- Credit values use integer credit units and checked conversions at storage boundaries.
- Account rows are locked in deterministic order for multi-account mutations.
- A reservation records its payer and operation identity before provider work.
- Provider usage segments use stable identifiers and idempotent insertion.
- Settlement is exact-once. It charges actual incurred usage, refunds unused reservation, and records debt when required.
- Failed delivery still settles incurred provider usage; a call with no usage refunds its hold.
- The uncensored model runs on Venice, which reports each call's cost in the reply (the USD and DIEM parts added up and cut to 12 decimals, one DIEM being US$1). A reply without a cost is charged its tokens at the published price in `provider_pricing.rs`. Venice has no way to look up a call later, so a call that ends before reporting any usage is free instead of waiting for reconciliation.
- Each chat picks one image model per mode in `/config` (standard via OpenRouter: Seedream 5.5, FLUX 3.1, Nano Banana 3 or GPT Image 2.6; uncensored defaults to `Auto` — letting the chat pick per request among the low-cost models Seedream 5.5, Chroma, Lustify v8, or Anime WAI, plus Seedream or Qwen Edit Unrestricted for photo edits, never auto-picking FLUX, Nano Banana, or GPT Image — and also offers any of those OpenRouter or Venice models as a fixed choice). Credit holds, routing, and settlement always follow the resolved model for that call. OpenRouter calls settle at the cost OpenRouter reports. Venice doesn't report what a picture cost, so verified, decodable Venice pictures and photo edits are charged the published price in `provider_pricing.rs`: US$0.01 (2 credits) for Chroma / Lustify v8 / Anime WAI, and US$0.04 (8 credits) for Qwen Edit Unrestricted. Update them when Venice changes them. A reply without decodable image bytes or flagged with `x-venice-is-content-violation: true` is dropped and free.
- A queued memory summary names the model its hold was sized for, in `reservation.model`, and the worker calls that one. Without `VENICE_API_KEY` it uses the standard model.
- Successful uncached YouTube transcripts cost 0.60 displayed credits for either Supadata or Apify; cached transcripts and unsuccessful retrievals cost nothing.
- Telegram Stars payment payloads and provider charge identifiers are replay protected.
- Onboarding grants, administrator credits, transfers, and maintenance writes are transactional.
- `/transfer` and `/printcredits` carry an operation id from their Telegram message, so a retried update applies them once. A `/transfer` that replies to a person moves personal credits to that person instead of the group.
- Reconciliation reads durable operation and segment state and cannot duplicate completed settlement.

## Adding personal credits

- `/topup` opens the full amount and payment-method menu. `/topup 50` starts at 50 credits.
- Group and supergroup menus, their controls, Lightning invoices, and payment notices are ephemeral and visible only to the requester. Private chats retain the same controls and typed amount replies.
- Non-admin bots can reply within Telegram's 15-second window to an ephemeral command (using its incoming ephemeral ID) or a button press (using its callback query ID). The **Add credits** button on `/start` and in `/help` → **Credits** provides an eligible trigger even on a public message.
- An ordinary public `/topup` command has no eligible reply target: sending its personal menu requires the bot to be a group administrator. Where Telegram refuses that menu, the bot replies in public with one line and an **Add credits** button that keeps the amount asked for. Only the person who taps it sees the menu. The public reply never shows amounts paid, balances or invoices, and a hidden `/topup` never gets one. Late replies and asynchronous group payment notices also require administrator rights, and ephemeral delivery is never guaranteed. If Telegram rejects opening the menu or sending a Lightning invoice, the person who tapped sees an alert to try again, as long as Telegram still takes an answer to that tap. The admin chat hears about it too, unless the tap was only too old. No other rejected send falls back to a public message; credited payments remain credited if their notice fails. A payment notice the group refuses goes to the payer's private chat.
- Telegram Stars checkout uses `createInvoiceLink` and a native checkout URL button. The menu is drawn with the requester's link already on the Stars button, so one tap opens checkout; links are reused for an hour per user, amount and language. If no link can be made, the button falls back to creating one when tapped. It never publishes an invoice to the group or redirects the buyer to a private chat.
- New Stars payloads bind the amount and intended buyer. Checkout and settlement reject another payer or a changed amount. Exact legacy pack-only payloads credit the actual payer; malformed user bindings are rejected.
- Exported-invoice bot-origin receipts identify the buyer through the positive private chat id, never through the bot sender id or the payload alone. Charge-id ledger writes remain idempotent.
- Plain `/start` greets with **Qué querés, gordo** or **What do you want, gordo** and offers only **Cargar créditos** and **Ayuda**, or **Add credits** and **Help**. **Ayuda** opens the `/help` menu in place.

## Scheduled tasks

- A task run is paid like an AI message from the member who created it. Private chats use personal credits only.
- In a group, the chat setting "Tareas con créditos del grupo" (`group_pays_tasks`, default on) decides whether the group's credits can pay. When on, the run follows `group_pays_first`, counts toward the member's hourly allowance (`creditless_user_hourly_limit`, or their `/limit` override), and goes member then group, or group then member.
- A task whose creator is ignored with `/ignore` in that group is skipped on every run, so nothing is charged or posted; it runs again once they're unignored. Admins are never treated as ignored, and a failed lookup lets the task run, as for messages.
- The setting is read each time a task runs, so turning it off also changes existing tasks. A run already reserved still settles against the payer that held it.
- The chat's AI model is read once per run, so the credit hold, the tools and every retry use the same one. If the read fails, the run is retried later without charging; it never switches to another provider.
- `task_set` checks credits when the task is created with the same rules: personal plus group credits when on, personal only when off. The message says which case applies.

## Compatibility

Schema creation and upgrades are additive and idempotent. Existing account scopes, ledger metadata, timestamps, usage tags, and payment identifiers remain readable. Rollbacks use an immutable previously verified container image and never permit two billing writers at once.

To stop using the uncensored model, unset `VENICE_API_KEY` and restart; chats keep their choice and nothing needs migrating. Before going back to an image that doesn't know this model, unset the key first and let open operations settle: the older reconciler would charge the whole hold for a Venice call that has no reported cost.

## Verification

Rust unit, property, failure-path, and PostgreSQL integration tests cover account creation, payer selection, insufficient credit, concurrent mutations, duplicate payments and segments, reserve/settle/refund/debt paths, interrupted operations, reconciliation, history, and retention. Synthetic test identities use reserved ranges and are removed before each integration run.
